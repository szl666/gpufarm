"""Keepalive: registered jobs that come back by themselves when they are killed.

For long jobs that are NOT farm tasks (one training run per job, a multi-GPU
task, anything with its own checkpoint), on clusters where jobs vanish --
an administrator cancelling them, a walltime, a node reboot.  Each job is one
JSON file in ``<root>/jobs/`` and one idempotent :func:`tick` decides, per job:

    done marker exists              -> nothing to do
    a job with that name is queued  -> nothing to do (never two writers)
    migrated to another site        -> nothing to do here
    checkpoint missing              -> REFUSE unless "fresh" (a resume-only run
                                       must not silently restart from zero), and
                                       always refuse once a checkpoint has been
                                       seen and then vanished
    fingerprint differs             -> REFUSE (the run's recorded arguments are
                                       not the ones this spec would launch)
    N resubmissions, no new checkpoint -> REFUSE (crash loop)
    missing for < debounce ticks    -> wait (on NFS a finished job can leave the
                                       queue before its done marker is visible)
    otherwise                       -> resubmit with a FINITE time limit

The table used to be a hard-coded array inside the resubmit script, and a job
submitted by hand and never added to it was simply never brought back.  Here
the only way to launch a kept-alive job is to register it (``gpufarm job add
... --submit``), so a manual launch cannot fall outside the safety net.

A tick takes ``locks/keepalive.tick``, so a manual tick and the daemon's tick
can never run at once (that once submitted every row twice: both passes read
the same queue snapshot).  Duplicates that exist anyway are cancelled, keeping
the oldest.

Job spec::

    {
      "name": "fold-3",
      "command": ["bash", "{code}/train.sh", "--fold", "3"],   # or a string
      "env": {"SEED": "123"}, "workdir": "{runs}/arm",
      "gpus": 1, "time": "14:00:00", "extra": ["--constraint=a100"],
      "done_when": ["{runs}/arm/fold-3/test_predictions.json"],
      "resume_from": "{runs}/arm/fold-3/last-state.pt",
      "fresh": false,
      "fingerprint": {"file": "{runs}/arm/ARGS.txt", "line": 1, "expect": "ARGS: ..."},
      "migrate": {"sync": ["{runs}/arm/fold-3", "{runs}/arm/ARGS.txt"],
                  "verify": ["{data}/graphs.npz"]},
      "enabled": true, "note": "why this job exists"
    }
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .backends import NoCapacity, SubmitError
from .queue import check_name
from .util import (MkdirLock, as_list, atomic_write_json, log, mtime, read_json, stamp)


class Registry:
    def __init__(self, site) -> None:
        self.site = site
        self.dir = site.jobs_dir
        self.state_dir = self.dir / ".state"

    # ---------------------------------------------------------------- specs
    def names(self) -> List[str]:
        if not self.dir.is_dir():
            return []
        return sorted(p.stem for p in self.dir.glob("*.json") if not p.name.startswith("."))

    def get(self, name: str) -> Optional[Dict[str, Any]]:
        d = read_json(self.dir / f"{name}.json")
        if isinstance(d, dict):
            d.setdefault("name", name)
            return d
        return None

    def put(self, spec: Dict[str, Any], *, replace: bool = False) -> bool:
        name = check_name(spec["name"])
        p = self.dir / f"{name}.json"
        if p.exists() and not replace:
            return False
        validate(spec)
        atomic_write_json(p, spec)
        return True

    def remove(self, name: str) -> bool:
        p = self.dir / f"{name}.json"
        if not p.exists():
            return False
        arch = self.dir / ".removed"
        arch.mkdir(parents=True, exist_ok=True)
        os.replace(p, arch / f"{name}.{int(time.time())}.json")
        return True

    # ---------------------------------------------------------------- state
    def state(self, name: str) -> Dict[str, Any]:
        return read_json(self.state_dir / f"{name}.json", {}) or {}

    def save_state(self, name: str, st: Dict[str, Any]) -> None:
        atomic_write_json(self.state_dir / f"{name}.json", st)

    def reset(self, name: str) -> None:
        st = self.state(name)
        for k in ("submits", "no_progress", "checkpoint_seen", "miss_ticks", "refused",
                  "migrated_to", "ckpt_at_last_submit"):
            st.pop(k, None)
        st["last_message"] = f"reset {stamp()}"
        self.save_state(name, st)


def validate(spec: Dict[str, Any]) -> None:
    if not spec.get("command"):
        raise ValueError(f"job {spec.get('name')}: 'command' is required")
    if not as_list(spec.get("done_when")):
        raise ValueError(f"job {spec.get('name')}: 'done_when' is required -- without a done "
                         f"marker a finished job would be resubmitted forever")
    if int(spec.get("gpus", 1)) < 0:
        raise ValueError("gpus must be >= 0")


# --------------------------------------------------------------------- checks
def jv(spec: Dict[str, Any]) -> Dict[str, str]:
    """Placeholder values a job adds to its site's vars: {name} plus its own
    ``vars`` (e.g. arm/fold), so one spec reads like a row of the old table."""

    return {"name": spec["name"], **{k: str(v) for k, v in (spec.get("vars") or {}).items()}}


def _fingerprint(site, spec: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """(have, want) or (None, None) when the spec has no fingerprint."""

    fp = spec.get("fingerprint")
    if not fp:
        return None, None
    path = site.path(fp["file"], **jv(spec))
    want = fp.get("expect")
    if fp.get("sha256"):
        import hashlib

        want = fp["sha256"]
        try:
            have = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            have = ""
        return have, want
    try:
        lines = path.read_text().splitlines()
        n = int(fp.get("line", 1))
        have = lines[n - 1] if len(lines) >= n else ""
    except OSError:
        have = ""
    return have, site.expand(want, **jv(spec)) if isinstance(want, str) else want


def is_done(site, spec: Dict[str, Any]) -> bool:
    return any(site.path(p, **jv(spec)).exists() for p in as_list(spec.get("done_when")))


def checkpoint_mtime(site, spec: Dict[str, Any]) -> Optional[float]:
    rf = spec.get("resume_from")
    if not rf:
        return None
    return mtime(site.path(rf, **jv(spec)))


def submit(site, spec: Dict[str, Any], be=None) -> str:
    be = be or site.backend()
    name = spec["name"]
    v = jv(spec)
    cmd = site.expand_cmd(spec["command"], **v)
    env = site.expand_env(spec.get("env"), **v)
    env["GPUFARM_KEEPALIVE_JOB"] = name
    wd = spec.get("workdir")
    return be.submit(name=name, command=cmd, gpus=int(spec.get("gpus", 1)), time=spec.get("time"),
                     env=env, workdir=str(site.path(wd, **v)) if wd else None,
                     log=site.logs_dir / "jobs" / f"{name}.%j.out", extra=as_list(spec.get("extra")))


def _job_key(j: Dict[str, Any]):
    jid = str(j["id"]).split("_")[0]
    return (0, int(jid)) if jid.isdigit() else (1, str(j["id"]))


# --------------------------------------------------------------------- tick
def tick(site, *, dry_run: bool = False, only: Optional[List[str]] = None,
         no_debounce: bool = False, be=None, lock: bool = True) -> Dict[str, Any]:
    ka = site["keepalive"]
    reg = Registry(site)
    be = be or site.backend()
    tl = MkdirLock(site.locks_dir / "keepalive.tick", stale_after=600)
    if lock and not tl.acquire():
        own = tl.owner() or {}
        log(f"[keepalive {site.name}] another tick is running ({own.get('host')}:{own.get('pid')}); "
            f"skipping this one")
        return {"skipped": True}
    try:
        return _tick(site, reg, be, ka, dry_run=dry_run, only=only, no_debounce=no_debounce)
    finally:
        if lock:
            tl.release()


def _tick(site, reg: Registry, be, ka: Dict[str, Any], *, dry_run: bool,
          only: Optional[List[str]], no_debounce: bool) -> Dict[str, Any]:
    names = reg.names()
    if only:
        names = [n for n in names if n in set(only)]
    mine = be.list_mine()
    by_name: Dict[str, List[Dict[str, Any]]] = {}
    for j in mine:
        by_name.setdefault(j["name"], []).append(j)
    out: Dict[str, Any] = {"site": site.name, "at": stamp(), "jobs": {}, "submitted": [],
                           "refused": [], "cancelled_duplicates": []}
    registered = set(reg.names())

    # ---- duplicates first: two jobs with one name write one run directory
    if ka.get("dedup", True):
        for name, js in by_name.items():
            if name not in registered or len(js) < 2:
                continue
            js = sorted(js, key=_job_key)
            for extra in js[1:]:
                msg = f"duplicate of {js[0]['id']} ({extra['state']})"
                if dry_run:
                    log(f"[keepalive {site.name}] {name}: would cancel {extra['id']}: {msg}")
                    continue
                if be.cancel(extra["id"]):
                    log(f"[keepalive {site.name}] {name}: cancelled {extra['id']}: {msg}")
                    out["cancelled_duplicates"].append(extra["id"])
            by_name[name] = js[:1]

    now = time.time()
    for name in names:
        spec = reg.get(name)
        if spec is None:
            continue
        st = reg.state(name)
        msg = ""
        res = "ok"

        def finish(m: str, r: str = "ok") -> None:
            st["last_message"] = m
            st["last_result"] = r
            st["last_tick"] = stamp(now)
            if not dry_run:
                reg.save_state(name, st)
            out["jobs"][name] = {"result": r, "message": m}
            log(f"[keepalive {site.name}] {name}: {m}")

        if not spec.get("enabled", True):
            finish("disabled", "disabled")
            continue
        if st.get("migrated_to"):
            finish(f"migrated to {st['migrated_to']}, not resubmitting here", "migrated")
            continue
        if is_done(site, spec):
            st["miss_ticks"] = 0
            st["done"] = True
            finish("done", "done")
            continue
        q = by_name.get(name) or []
        if q:
            j = q[0]
            st["miss_ticks"] = 0
            st["job_id"] = j["id"]
            st["queue_state"] = j["state"]
            st["seen_queued_at"] = now
            ck = checkpoint_mtime(site, spec)
            if ck is not None:
                st["checkpoint_seen"] = True
            finish(f"queued {j['id']} {j['state']}" + (f" ({j['reason']})" if j.get("reason") else ""),
                   "queued")
            continue

        ck = checkpoint_mtime(site, spec)
        if ck is not None:
            st["checkpoint_seen"] = True
        if spec.get("resume_from") and ck is None:
            if st.get("checkpoint_seen"):
                out["refused"].append(name)
                finish("REFUSED: the checkpoint was seen before and is gone now -- not restarting "
                       "from zero; restore it or 'gpufarm job reset' after checking", "refused")
                continue
            if not spec.get("fresh"):
                out["refused"].append(name)
                finish("REFUSED: no checkpoint and the job is not 'fresh' (it would restart from "
                       "zero); mark it fresh if that is intended", "refused")
                continue
        have, want = _fingerprint(site, spec)
        if want is not None:
            if have == "" and spec.get("fresh") and ck is None:
                pass  # first launch: the run has not written its fingerprint yet
            elif have != want:
                out["refused"].append(name)
                finish(f"REFUSED: fingerprint drift\n    have: {have}\n    want: {want}", "refused")
                continue
        subs = [t for t in st.get("submits", []) if now - t < 86400]
        if len(subs) >= int(ka.get("max_submits_per_day", 24)):
            out["refused"].append(name)
            finish(f"REFUSED: {len(subs)} submissions in 24 h -- crash loop? "
                   f"(gpufarm job reset {name} after fixing)", "refused")
            continue
        if subs and st.get("ckpt_at_last_submit", "unset") == ck:
            np_ = int(st.get("no_progress", 0))
        else:
            np_ = 0
        if np_ >= int(ka.get("no_progress_limit", 3)):
            out["refused"].append(name)
            finish(f"REFUSED: {np_} resubmissions in a row without the checkpoint moving -- "
                   f"crash loop? (gpufarm job reset {name} after fixing)", "refused")
            continue
        miss = int(st.get("miss_ticks", 0)) + 1
        st["miss_ticks"] = miss
        if not no_debounce and miss <= int(ka.get("debounce_ticks", 1)):
            finish(f"missing (not done, not queued); waiting {int(ka.get('debounce_ticks', 1))} "
                   f"tick(s) before resubmitting", "missing")
            continue
        if dry_run:
            finish(f"would resubmit (checkpoint {'present' if ck else 'none'})", "would-submit")
            continue
        try:
            jid = submit(site, spec, be)
        except NoCapacity as e:
            finish(f"missing; waiting for capacity ({e})", "waiting")
            continue
        except (SubmitError, Exception) as e:  # noqa: BLE001
            finish(f"SUBMIT FAILED: {e}", "error")
            continue
        st["submits"] = subs + [now]
        st["no_progress"] = np_ + 1 if (subs and st.get("ckpt_at_last_submit", "unset") == ck) else 0
        st["ckpt_at_last_submit"] = ck
        st["miss_ticks"] = 0
        st["job_id"] = jid
        out["submitted"].append({"name": name, "id": jid})
        finish(f"RESUBMITTED -> {jid} (checkpoint {'from ' + stamp(ck) if ck else 'none, fresh start'})",
               "submitted")
    try:
        atomic_write_json(site.logs_dir / "keepalive.status.json", out)
    except OSError:
        pass
    _prune(site.sub("scripts"), 30 * 86400)
    return out


def _prune(d: Path, older_than: float) -> None:
    """Generated batch scripts: one per submission, kept a month for forensics."""

    try:
        for f in d.iterdir():
            m = mtime(f)
            if f.is_file() and m is not None and time.time() - m > older_than:
                f.unlink()
    except OSError:
        pass


def listing(site, be=None) -> List[Dict[str, Any]]:
    """Registry + live queue view (what the workstation watchdog reads)."""

    reg = Registry(site)
    be = be or site.backend()
    try:
        mine = be.list_mine()
    except Exception:  # noqa: BLE001
        mine = []
    by_name: Dict[str, List[Dict[str, Any]]] = {}
    for j in mine:
        by_name.setdefault(j["name"], []).append(j)
    rows = []
    for name in reg.names():
        spec = reg.get(name) or {}
        st = reg.state(name)
        ck = checkpoint_mtime(site, spec)
        rows.append({
            "name": name, "enabled": spec.get("enabled", True), "gpus": spec.get("gpus", 1),
            "done": is_done(site, spec) if spec else False,
            "queue": sorted(by_name.get(name, []), key=_job_key),
            "migrated_to": st.get("migrated_to"),
            "checkpoint_age_s": (time.time() - ck) if ck else None,
            "last_message": st.get("last_message"), "last_result": st.get("last_result"),
            "migratable": bool((spec.get("migrate") or {}).get("sync")),
            "spec": spec,
        })
    return rows


def cancel(site, name: str, *, migrated_to: Optional[str] = None, disable: bool = False,
           be=None) -> List[str]:
    """Cancel every queued copy of a registered job.  ``migrated_to`` marks it
    so this site's keepalive does not bring it back (two hosts training the
    same run would each write half of it)."""

    reg = Registry(site)
    be = be or site.backend()
    st = reg.state(name)
    if migrated_to:
        st["migrated_to"] = migrated_to
        st["migrated_at"] = stamp()
    spec = reg.get(name)
    if disable and spec is not None:
        spec["enabled"] = False
        reg.put(spec, replace=True)
    reg.save_state(name, st)  # before cancelling: the daemon must not resubmit in between
    gone = []
    for j in be.list_mine():
        if j["name"] == name and be.cancel(j["id"]):
            gone.append(j["id"])
    return gone
