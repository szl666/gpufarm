"""Auto-claim: keep the fleet at its GPU target, with successors queued.

The failure this prevents: a worker's allocation ends, and the card sits free
for however long it takes a human to notice and resubmit.  On a cluster where
others have jobs pending, "however long" is zero -- their job starts at once
and the card is gone for hours.  So each pass keeps:

1. enough workers RUNNING to hold ``target_gpus`` cards, and
2. ``standby`` workers PENDING behind them, so a freed card is handed by the
   scheduler from one of our jobs to another instead of back to the pool.

Every rule below was a bug once:

* count GPUs, not jobs -- a 4-GPU job is one job; counting jobs reported
  "24/24" while 28 cards were held;
* our other GPU jobs (multi-GPU tasks, one-off jobs) count against the target
  when ``count_other_jobs`` is on, so the fleet shrinks while they run and
  grows back when they end, with no manual step;
* a HELD job (scontrol hold) reserves nothing and is not counted;
* pending workers count toward the gap -- a pass that ignored its own pending
  submissions over-submitted every time it ran twice before the first batch
  started;
* under ``idle_policy: match-work`` the fleet never grows past the work that
  exists: with every remaining task held, a loop that only looked at the
  target once put 21 workers on the queue to sit on cards with nothing to do;
* the pending gate counts only single-allocation workers, so pending 1-GPU
  workers cannot starve a pending multi-GPU request by backfilling ahead of it;
* submissions per pass and per process are capped; nothing is ever cancelled
  and no other user's job is ever touched.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import control
from .backends import NoCapacity, SubmitError
from .jobs import jv
from .queue import default_ready
from .util import log, parse_duration


def plan(*, jobs: List[Dict[str, Any]], prefix: str, target: int, standby: int, gpw: int,
         count_other: bool, policy: str, claimable: int, claimed: int,
         free_gpus: Optional[int], local: bool) -> Dict[str, Any]:
    """Pure function: how many workers to submit this pass, and why."""

    w_run = [j for j in jobs if j["name"].startswith(prefix) and j["state"] in ("R", "CG")]
    w_pend = [j for j in jobs if j["name"].startswith(prefix) and j["state"] == "PD" and not j["held"]]
    others = [j for j in jobs if not j["name"].startswith(prefix) and not j.get("held")
              and j["state"] in ("R", "PD", "CG") and j["gpus"] > 0]
    other_gpus = sum(j["gpus"] for j in others) if count_other else 0
    run_gpus = sum(max(j["gpus"], 1) for j in w_run)
    room = max(0, target - other_gpus - run_gpus)
    fill = room // max(gpw, 1)
    why = []
    if policy == "match-work":
        # idle running workers will pick up what is claimable first
        busy = min(len(w_run), claimed)
        idle_running = len(w_run) - busy
        work_left = max(0, claimable - idle_running)
        if fill > work_left:
            why.append(f"match-work: only {claimable} claimable task(s), {idle_running} idle worker(s)")
        fill = min(fill, work_left)
    sb = 0 if local else standby
    if policy == "match-work" and free_gpus:
        # successors only matter when the cluster is full; with free cards a
        # "standby" would start immediately and sit idle
        sb = 0
    if not w_run and not claimable and not claimed:
        sb = 0
    want_pending = fill + sb
    new = max(0, want_pending - len(w_pend)) if not local else fill
    return {"workers_running": len(w_run), "workers_pending": len(w_pend),
            "worker_gpus": run_gpus, "other_gpus": other_gpus, "room_gpus": room,
            "fill": fill, "standby": sb, "submit": new, "notes": why}


def worker_command(site, extra: Optional[List[str]] = None) -> List[str]:
    return site.self_argv() + ["worker"] + list(extra or [])


def tick(site, *, dry_run: bool = False, submitted_so_far: int = 0) -> Dict[str, Any]:
    fleet = site["fleet"]
    q = site.queue()
    ctl = control.read(site.queue_dir)
    be = site.backend()
    local = be.kind == "local"
    target = int(ctl.get("target_gpus") or 0)
    standby = int(ctl.get("standby") or 0)
    policy = control.effective(fleet, ctl, "idle_policy") or "hold"
    gpw = int(fleet["gpus_per_worker"])
    prefix = str(fleet["worker_prefix"])
    jobs = be.list_mine()
    ready = (lambda s: default_ready(s, lambda t: site.expand(t, **jv(s))))
    claimable = len(q.runnable(ready))
    claimed = len(q.claimed())
    free = None
    if policy == "match-work" or local:
        try:
            free = be.free_gpus()
        except Exception:  # noqa: BLE001
            free = None
    p = plan(jobs=jobs, prefix=prefix, target=target, standby=standby, gpw=gpw,
             count_other=bool(fleet["count_other_jobs"]), policy=policy, claimable=claimable,
             claimed=claimed, free_gpus=free, local=local)
    cap_round = int(control.effective(fleet, ctl, "max_per_round") or 8)
    n = min(p["submit"], cap_round, max(0, int(fleet["max_total"]) - submitted_so_far))
    if ctl["paused"]:
        n = 0
        p["notes"].append("paused")
    log(f"[claim {site.name}] target {target} GPU · workers {p['workers_running']} running "
        f"({p['worker_gpus']} GPU) + {p['workers_pending']} pending · other jobs {p['other_gpus']} GPU · "
        f"claimable {claimable} · policy {policy} -> submit {n}"
        + (f" ({'; '.join(p['notes'])})" if p["notes"] else ""))
    ids: List[str] = []
    walltime = fleet["walltime"]
    extra_args: List[str] = []
    if policy == "match-work":
        extra_args += ["--idle-exit-minutes", str(fleet["idle_exit_minutes"])]
    if local and parse_duration(walltime) is not None:
        extra_args += ["--walltime", str(walltime)]
    for i in range(n):
        import time as _t

        name = f"{prefix}{int(_t.time())}-{i}"
        cmd = worker_command(site, extra_args)
        if dry_run:
            log(f"  dry-run: would submit {name}: {' '.join(cmd)}")
            continue
        try:
            jid = be.submit(name=name, command=cmd, gpus=gpw, time=walltime,
                            log=site.logs_dir / "workers" / f"{name}.%j.out")
        except NoCapacity as e:
            log(f"  no capacity: {e}")
            break
        except SubmitError as e:
            log(f"  submit failed: {e}")
            break
        ids.append(jid)
        log(f"  submitted {name} -> {jid}")
    return {**p, "submitted": ids, "target": target, "claimable": claimable, "policy": policy}
