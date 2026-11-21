"""A task queue that survives a shared NFS home and dying workers.

Why not one scheduler job per task
----------------------------------
Because the GPU is released between jobs, and on a contended cluster that gap
is exactly when somebody else's pending job starts.  So the unit of scheduling
is a *worker* that holds a GPU for a long allocation and pulls tasks from here
without exiting between them (see ``worker.py``).

Why mkdir
---------
``mkdir`` is atomic on NFS, ``flock``/``O_EXCL`` are not.  Claiming is
``mkdir claims/<task>``; the winner writes its identity inside and keeps a
heartbeat file fresh.  A worker that dies (preemption, node reboot, OOM killer,
walltime) leaves a stale claim, which is stolen by ``rename`` first -- only one
stealer can win a rename -- and then re-created.  "rmdir then mkdir" would let
two stealers both succeed.

Layout::

    queue/tasks/<name>.json     task spec
    queue/claims/<name>/        claim: owner.json + heartbeat (+ progress.json)
    queue/done/<name>.json      completion record
    queue/failed/<name>.json    failure record with attempt count
    queue/CONTROL.json          live operator controls (control.py)

Task spec fields (all optional except what the worker needs to run it)::

    command        list (exec'd) or string (bash -c); {placeholders} expanded
                   with the site vars plus {name}
    env            extra environment, values expanded the same way
    workdir        cwd for the command
    priority       lower runs first (default 100)
    est_seconds    expected runtime, used to fit the worker's remaining walltime
    depends_on     task names that must be done first; a name starting with
                   "__hold" is a *hold* that no worker can satisfy
    requires       paths that must exist (and have no ``.partial`` sibling)
    max_attempts   per-task override of the site default
    progress_files extra files whose mtime counts as progress (stall detection)
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .util import HOST, atomic_write_json, read_json, stamp, sweep_dead_locks

HOLD_PREFIX = "__hold"
_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.@+=,-]*$")


def check_name(name: str) -> str:
    if not _NAME.match(name) or ".dead." in name or name.endswith(".json"):
        raise ValueError(f"invalid task name {name!r}")
    return name


def hold_tag(tag: str) -> str:
    tag = tag.strip("_")
    return f"{HOLD_PREFIX}_{tag}__"


def is_hold(dep: str) -> bool:
    return dep.startswith(HOLD_PREFIX)


class TaskQueue:
    def __init__(self, root: Path, *, heartbeat_ttl: float = 900.0, max_attempts: int = 3,
                 est_seconds_cap: Optional[float] = None, create: bool = True) -> None:
        self.root = Path(root)
        self.heartbeat_ttl = float(heartbeat_ttl)
        self.max_attempts = int(max_attempts)
        self.est_seconds_cap = float(est_seconds_cap) if est_seconds_cap else None
        if create:
            for sub in ("tasks", "claims", "done", "failed"):
                (self.root / sub).mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- write
    def add(self, name: str, spec: dict, *, overwrite: bool = False) -> bool:
        check_name(name)
        path = self.root / "tasks" / f"{name}.json"
        if path.exists() and not overwrite:
            return False
        atomic_write_json(path, {**spec, "name": name})
        return True

    def update_spec(self, name: str, fn: Callable[[dict], dict]) -> dict:
        spec = self.spec(name)
        if spec is None:
            raise KeyError(name)
        new = fn(dict(spec))
        atomic_write_json(self.root / "tasks" / f"{name}.json", new)
        return new

    # ---------------------------------------------------------------- read
    def spec(self, name: str) -> Optional[dict]:
        """``None`` for a missing or malformed spec: one bad file must not take
        a worker (and its card) down."""

        data = read_json(self.root / "tasks" / f"{name}.json")
        if not isinstance(data, dict):
            return None
        data.setdefault("name", name)
        return data

    def all_tasks(self) -> List[str]:
        try:
            return sorted(p.stem for p in (self.root / "tasks").glob("*.json")
                          if not p.name.startswith("."))
        except OSError:
            return []

    def is_done(self, name: str) -> bool:
        return (self.root / "done" / f"{name}.json").exists()

    def done_record(self, name: str) -> Optional[dict]:
        return read_json(self.root / "done" / f"{name}.json")

    def attempts(self, name: str) -> int:
        """Read from disk on every call, so removing ``failed/<task>.json``
        (``requeue``) takes effect on a running fleet at once -- a constant in
        a long-running worker would not."""

        rec = read_json(self.root / "failed" / f"{name}.json")
        try:
            return int((rec or {}).get("attempts", 0))
        except (TypeError, ValueError):
            return 0

    def max_attempts_for(self, spec: Optional[dict]) -> int:
        try:
            return int((spec or {}).get("max_attempts") or self.max_attempts)
        except (TypeError, ValueError):
            return self.max_attempts

    def is_parked(self, name: str, spec: Optional[dict] = None) -> bool:
        return self.attempts(name) >= self.max_attempts_for(spec if spec is not None else self.spec(name))

    def claim_dir(self, name: str) -> Path:
        return self.root / "claims" / name

    def claim_state(self, name: str) -> Optional[dict]:
        return read_json(self.claim_dir(name) / "owner.json")

    def heartbeat_age(self, name: str) -> Optional[float]:
        for f in (self.claim_dir(name) / "heartbeat", self.claim_dir(name)):
            try:
                return max(0.0, time.time() - f.stat().st_mtime)
            except OSError:
                continue
        return None

    def _stale(self, name: str) -> bool:
        age = self.heartbeat_age(name)
        return age is not None and age > self.heartbeat_ttl

    def claimed(self) -> List[str]:
        try:
            return sorted(p.name for p in (self.root / "claims").iterdir()
                          if p.is_dir() and ".dead." not in p.name)
        except OSError:
            return []

    # ---------------------------------------------------------------- claim
    def try_claim(self, name: str, worker: str, *, ignore_holds: bool = False) -> bool:
        """Win the claim directory, then re-check completion.

        The re-check is not redundant: between ``next_runnable``'s filter and
        this mkdir another worker can finish the task and release its claim, and
        the mkdir then succeeds on a finished task.  A 32-worker x 40-task
        concurrency test claimed 96 times before this check existed.
        """

        claim = self.claim_dir(name)
        try:
            claim.mkdir()
        except FileExistsError:
            if not self._stale(name):
                return False
            try:
                claim.rename(claim.with_name(f"{name}.dead.{int(time.time())}.{os.getpid()}"))
            except OSError:
                return False
            try:
                claim.mkdir()
            except FileExistsError:
                return False
        except OSError:
            return False
        spec = self.spec(name)
        if spec is None or self.is_done(name) or self.is_parked(name, spec) \
                or not self.deps_satisfied(spec, ignore_holds=ignore_holds):
            self.release(name)
            return False
        self.beat(name, worker, phase="claimed")
        return True

    def beat(self, name: str, worker: str, phase: str = "running", **extra) -> None:
        claim = self.claim_dir(name)
        try:
            atomic_write_json(claim / "owner.json", {
                "worker": worker, "host": HOST, "pid": os.getpid(), "phase": phase,
                "job": os.environ.get("SLURM_JOB_ID") or os.environ.get("GPUFARM_JOB_ID"),
                "gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "since": time.time(), **extra})
            (claim / "heartbeat").touch()
        except OSError:
            pass  # a transient NFS hiccup must not kill a training run

    def release(self, name: str) -> None:
        claim = self.claim_dir(name)
        try:
            children = list(claim.glob("*"))
        except OSError:
            children = []
        for child in children:
            try:
                child.unlink()
            except OSError:
                pass
        try:
            claim.rmdir()
        except OSError:
            pass

    # ---------------------------------------------------------------- finish
    def complete(self, name: str, record: dict) -> None:
        atomic_write_json(self.root / "done" / f"{name}.json",
                          {**record, "task": name, "at": time.time(), "at_utc": stamp()})
        self.release(name)

    def fail(self, name: str, record: dict) -> int:
        attempts = self.attempts(name) + 1
        atomic_write_json(self.root / "failed" / f"{name}.json",
                          {**record, "task": name, "attempts": attempts,
                           "at": time.time(), "at_utc": stamp()})
        self.release(name)
        return attempts

    def requeue(self, name: str, archive: Optional[Path] = None) -> Optional[Path]:
        """Clear a failure record so the task is eligible again (archived, not
        deleted).  Deliberately manual: ``max_attempts`` exists to stop a broken
        task from cycling, so this is for after the cause is understood."""

        src = self.root / "failed" / f"{name}.json"
        if not src.exists():
            return None
        archive = Path(archive or (self.root / "failed-archive"))
        archive.mkdir(parents=True, exist_ok=True)
        dst = archive / f"{name}.{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
        os.replace(src, dst)
        return dst

    def reset_done(self, name: str, archive: Optional[Path] = None) -> Optional[Path]:
        src = self.root / "done" / f"{name}.json"
        if not src.exists():
            return None
        archive = Path(archive or (self.root / "done-archive"))
        archive.mkdir(parents=True, exist_ok=True)
        dst = archive / f"{name}.{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
        os.replace(src, dst)
        return dst

    # ---------------------------------------------------------------- holds
    def hold(self, name: str, tag: str) -> bool:
        h = hold_tag(tag)

        def fn(spec: dict) -> dict:
            deps = list(spec.get("depends_on") or [])
            if h not in deps:
                deps.append(h)
            spec["depends_on"] = deps
            return spec

        before = (self.spec(name) or {}).get("depends_on") or []
        self.update_spec(name, fn)
        return h not in before

    def unhold(self, name: str, tag: Optional[str] = None) -> List[str]:
        removed: List[str] = []

        def fn(spec: dict) -> dict:
            keep = []
            for d in spec.get("depends_on") or []:
                if is_hold(d) and (tag is None or d == hold_tag(tag)):
                    removed.append(d)
                else:
                    keep.append(d)
            spec["depends_on"] = keep
            return spec

        self.update_spec(name, fn)
        return removed

    def holds(self, spec: Optional[dict]) -> List[str]:
        return [d for d in (spec or {}).get("depends_on") or [] if is_hold(d)]

    def deps_satisfied(self, spec: dict, *, ignore_holds: bool = False) -> bool:
        for d in spec.get("depends_on") or []:
            if is_hold(d):
                if not ignore_holds:
                    return False
                continue
            if not self.is_done(d):
                return False
        return True

    # ---------------------------------------------------------------- pick
    def estimate(self, spec: dict) -> float:
        try:
            est = float(spec.get("est_seconds") or 0)
        except (TypeError, ValueError):
            est = 0.0
        if self.est_seconds_cap:
            est = min(est, self.est_seconds_cap)
        return est

    def runnable(self, ready: Callable[[dict], bool]) -> List[Tuple[str, dict]]:
        """Unclaimed tasks a worker could take right now."""

        claimed = set(self.claimed())
        out = []
        for name in self.all_tasks():
            if name in claimed and not self._stale(name):
                continue
            if self.is_done(name):
                continue
            spec = self.spec(name)
            if spec is None or self.is_parked(name, spec) or not self.deps_satisfied(spec):
                continue
            try:
                if not ready(spec):
                    continue
            except Exception:  # noqa: BLE001 - a broken readiness probe means "not ready"
                continue
            out.append((name, spec))
        return out

    def next_runnable(self, worker: str, *, ready: Callable[[dict], bool],
                      budget_seconds: Optional[float] = None,
                      overbudget_fallback: bool = True) -> Optional[Tuple[str, dict]]:
        """Claim the highest-priority task this worker can finish.

        ``budget_seconds`` is the worker's REMAINING walltime; a task estimated
        above it is skipped, because starting it guarantees a kill part-way.
        But when NOTHING fits, the shortest over-budget task is taken anyway:
        holding the card idle is strictly worse than starting a task that
        resumes from its checkpoint in the next worker generation.  (Without
        this, uncalibrated estimates once made every remaining task "too long"
        and a whole fleet sat on idle cards with work queued.)
        """

        candidates, overbudget = [], []
        for name, spec in self.runnable(ready):
            est = self.estimate(spec)
            try:
                prio = float(spec.get("priority", 100))
            except (TypeError, ValueError):
                prio = 100.0
            row = (prio, -est, name, spec)
            if budget_seconds is not None and est and est > budget_seconds:
                overbudget.append(row)
            else:
                candidates.append(row)
        # lowest priority number first; among equals the LONGEST that still
        # fits, so short tasks stay available to fill the tail
        candidates.sort(key=lambda c: (c[0], c[1]))
        for _, _, name, spec in candidates:
            if self.try_claim(name, worker):
                return name, self.spec(name) or spec
        if overbudget_fallback:
            overbudget.sort(key=lambda c: (c[0], -c[1]))
            for _, _, name, spec in overbudget:
                if self.try_claim(name, worker):
                    return name, self.spec(name) or spec
        return None

    # ---------------------------------------------------------------- status
    def summary(self, ready: Optional[Callable[[dict], bool]] = None) -> Dict[str, object]:
        tasks = self.all_tasks()
        claimed = set(self.claimed())
        done = failed = held = waiting = 0
        for name in tasks:
            if self.is_done(name):
                done += 1
                continue
            if name in claimed:
                continue
            spec = self.spec(name)
            if spec is None:
                failed += 1
            elif self.is_parked(name, spec):
                failed += 1
            elif self.holds(spec):
                held += 1
            elif not self.deps_satisfied(spec):
                waiting += 1
        running = len([c for c in claimed if c in set(tasks)])
        res = {"total": len(tasks), "done": done, "running": running, "failed": failed,
               "held": held, "waiting_deps": waiting,
               "pending": len(tasks) - done - running - failed - held - waiting}
        if ready is not None:
            res["claimable"] = len(self.runnable(ready))
        return res

    def sweep(self) -> None:
        sweep_dead_locks(self.root / "claims")


def default_ready(spec: dict, expand: Callable[[str], str]) -> bool:
    """A task is ready when every ``requires`` path exists and no rsync is still
    writing it (a ``<path>.partial`` sibling), and a directory that declares a
    manifest has it.  Directory existence alone would let a worker start on a
    half-transferred dataset: rsync writes files in arbitrary order."""

    for raw in spec.get("requires") or []:
        manifest = None
        if isinstance(raw, dict):
            manifest = raw.get("manifest")
            raw = raw.get("path")
        p = Path(os.path.expanduser(expand(str(raw))))
        if not p.exists() or Path(f"{p}.partial").exists():
            return False
        if manifest and not (p / manifest).exists():
            return False
    return True


def dump(spec: dict) -> str:
    return json.dumps(spec, indent=1, ensure_ascii=False)
