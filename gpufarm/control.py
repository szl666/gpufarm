"""Live control over a running fleet -- no restart, no lost work.

The claim loop and every worker re-read ``queue/CONTROL.json`` on each pass, so
the size and behaviour of the fleet change while jobs run.

    target_gpus     cards the fleet should hold (workers + our other GPU jobs
                    when fleet.count_other_jobs is on)
    standby         successor workers kept PENDING behind the running ones, so a
                    card freed at a walltime edge goes to our own next job
    idle_policy     "hold" | "match-work" (overrides the site default)
    paused          workers keep their cards but claim nothing new
    drain_workers   these worker ids finish the current task, then exit
    preempt_tasks   these tasks stop and are released back to the queue
                    (resume from their checkpoint elsewhere); no attempt burned
    max_per_round   submissions per claim pass

Writing goes through the SITE's queue directory, which is absolute.  The
original tool took ``--queue`` with a relative default; called from the wrong
directory it created a brand-new CONTROL.json full of defaults, wrote
``paused: true`` into it and reported success -- the real fleet was never
paused.  So :func:`write` refuses a directory that is not an existing queue,
and the CLI re-reads the file after writing and prints what is actually there.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

from .util import atomic_write_json, read_json

DEFAULTS: Dict[str, Any] = {
    "target_gpus": 0,
    "standby": 0,
    "idle_policy": None,
    "paused": False,
    "drain_workers": [],
    "preempt_tasks": [],
    "max_per_round": None,
    "note": "",
    "updated_at": None,
}


class NotAQueue(RuntimeError):
    pass


def path_for(queue_dir: Path) -> Path:
    return Path(queue_dir) / "CONTROL.json"


def exists(queue_dir: Path) -> bool:
    return path_for(queue_dir).exists()


def read(queue_dir: Path) -> Dict[str, Any]:
    """Never raises: a half-written or malformed control file must not take the
    fleet down; fall back to defaults."""

    data = read_json(path_for(queue_dir), {})
    merged = dict(DEFAULTS)
    if isinstance(data, dict):
        merged.update({k: v for k, v in data.items() if k in DEFAULTS})
    for k in ("drain_workers", "preempt_tasks"):
        if not isinstance(merged.get(k), list):
            merged[k] = []
    return merged


def write(queue_dir: Path, data: Dict[str, Any], *, create: bool = False) -> Dict[str, Any]:
    queue_dir = Path(queue_dir)
    if not queue_dir.is_absolute():
        raise NotAQueue(f"refusing relative queue path {queue_dir}")
    if not (queue_dir / "tasks").is_dir() and not create:
        raise NotAQueue(f"{queue_dir} is not a queue (no tasks/ directory); "
                        f"run 'gpufarm init' on this site first")
    clean = {k: data.get(k, DEFAULTS[k]) for k in DEFAULTS}
    clean["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(path_for(queue_dir), clean)
    return read(queue_dir)


def update(queue_dir: Path, **changes: Any) -> Dict[str, Any]:
    state = read(queue_dir)
    state.update(changes)
    return write(queue_dir, state)


def clear_preempt(queue_dir: Path, task: str) -> None:
    state = read(queue_dir)
    if task in state["preempt_tasks"]:
        state["preempt_tasks"] = [t for t in state["preempt_tasks"] if t != task]
        write(queue_dir, state)


def clear_drain(queue_dir: Path, worker: str) -> None:
    state = read(queue_dir)
    if worker in state["drain_workers"]:
        state["drain_workers"] = [w for w in state["drain_workers"] if w != worker]
        write(queue_dir, state)


def effective(site_fleet: Dict[str, Any], ctl: Dict[str, Any], key: str) -> Optional[Any]:
    """Control-file value when set, else the site default."""

    v = ctl.get(key)
    return site_fleet.get(key) if v is None else v
