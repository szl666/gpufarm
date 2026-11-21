"""Long-running loops (keepalive, claim) that outlive the ssh session.

Liveness is a lock directory with a heartbeat (``locks/<kind>.daemon``), never
a ``pgrep``/``pkill`` pattern: ``ssh host 'pkill -f keepalive'`` matches the
remote shell running that very command and kills it before anything else
happens, and on a zsh login shell a pattern like ``keepaliv[e]`` is a failed
glob.  So:

* ``check``  reads the lock: alive = heartbeat younger than 3 intervals (and,
  on the same host, the pid alive);
* ``stop``   drops a stop file the loop polls every second, and signals the
  recorded pid if it is on this host;
* ``start``  is a no-op when a live instance exists.

Two launch modes (``daemons.mode`` in the site config):

* ``detach`` -- ``setsid`` with stdin from /dev/null, output to a log; enough
  on most login nodes and every bare box;
* ``in-job`` -- some login nodes reap everything an ssh session leaves behind
  within seconds.  There the loop runs inside one of our own running jobs via
  ``srun --overlap``, choosing a single-GPU job with the most time left (a
  multi-GPU job is the first thing that gets cancelled, and the loop dies with
  its host job).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import traceback
from typing import Any, Callable, Dict, Optional

from .util import HOST, MkdirLock, log, parse_duration, pid_alive, stamp

KINDS = ("keepalive", "claim")
_stop = threading.Event()


def _interval(site, kind: str) -> float:
    sec = site["keepalive"] if kind == "keepalive" else site["fleet"]
    return float(parse_duration(sec.get("interval")) or 300)


def lock_for(site, kind: str) -> MkdirLock:
    return MkdirLock(site.locks_dir / f"{kind}.daemon", stale_after=3 * _interval(site, kind) + 120)


def check(site, kind: str) -> Dict[str, Any]:
    lk = lock_for(site, kind)
    own = lk.owner()
    age = lk.age()
    if own is None:
        return {"kind": kind, "site": site.name, "alive": False, "reason": "no lock"}
    alive = age is not None and age < lk.stale_after
    if alive and own.get("host") == HOST and isinstance(own.get("pid"), int):
        alive = pid_alive(own["pid"])
    return {"kind": kind, "site": site.name, "alive": bool(alive), "host": own.get("host"),
            "pid": own.get("pid"), "age_s": age, "since": own.get("since"),
            "ticks": own.get("ticks"), "last_tick_utc": own.get("last_tick_utc"),
            "host_job": own.get("host_job")}


def run_loop(site, kind: str, tick: Callable[[], Any], *, ticks: int = 0) -> int:
    interval = _interval(site, kind)
    lk = lock_for(site, kind)
    if not lk.acquire():
        own = lk.owner() or {}
        log(f"[{kind} {site.name}] already running as {own.get('host')}:{own.get('pid')}")
        return 0
    stopfile = site.locks_dir / f"{kind}.stop"
    try:
        stopfile.unlink()
    except OSError:
        pass

    def on_term(signum, frame):  # noqa: ARG001
        _stop.set()

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    try:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    except (AttributeError, ValueError):
        pass
    host_job = os.environ.get("SLURM_JOB_ID")
    log(f"[{kind} {site.name}] loop start pid={os.getpid()} host={HOST} interval={interval:.0f}s"
        + (f" inside job {host_job}" if host_job else ""))
    n = 0
    try:
        while not _stop.is_set():
            try:
                tick()
            except Exception:  # noqa: BLE001 - a bad tick must not end the loop
                log(f"[{kind} {site.name}] tick failed:\n{traceback.format_exc()}")
            n += 1
            lk.touch(kind=kind, interval=interval, ticks=n, last_tick_utc=stamp(), host_job=host_job)
            if ticks and n >= ticks:
                break
            end = time.time() + interval
            while time.time() < end and not _stop.is_set():
                if stopfile.exists():
                    log(f"[{kind} {site.name}] stop file found, exiting")
                    _stop.set()
                    break
                own = lk.owner() or {}
                if own.get("token") not in (None, lk.token):
                    log(f"[{kind} {site.name}] lock taken over by {own.get('host')}:{own.get('pid')}, exiting")
                    lk.held = False
                    return 0
                time.sleep(1)
                if int(time.time()) % 60 == 0:
                    lk.touch(kind=kind, interval=interval, ticks=n, last_tick_utc=stamp(),
                             host_job=host_job)
    finally:
        try:
            stopfile.unlink()
        except OSError:
            pass
        lk.release()
        log(f"[{kind} {site.name}] loop end after {n} tick(s)")
    return 0


def start(site, kind: str, *, mode: Optional[str] = None) -> Dict[str, Any]:
    st = check(site, kind)
    if st["alive"]:
        log(f"[{kind} {site.name}] already alive ({st.get('host')}:{st.get('pid')}, "
            f"heartbeat {st.get('age_s', 0):.0f}s ago)")
        return st
    mode = mode or site["daemons"].get("mode", "detach")
    argv = site.self_argv() + ["daemon", "run", kind]
    logf = site.logs_dir / f"{kind}.daemon.log"
    logf.parent.mkdir(parents=True, exist_ok=True)
    if mode == "in-job" and site.scheduler == "slurm":
        be = site.backend()
        host = be.host_job(site["fleet"]["worker_prefix"])
        if host is None:
            log(f"[{kind} {site.name}] in-job mode but no running single-GPU job to host it; "
                f"falling back to detach on {HOST}")
        else:
            argv = ["srun", "--overlap", f"--jobid={host['id']}", "-n1", "-N1"] + argv
            log(f"[{kind} {site.name}] hosting inside job {host['id']} ({host['name']}, node "
                f"{host['node']})")
    with open(logf, "ab") as fh:
        subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                         start_new_session=True, close_fds=True)
    for _ in range(30):
        time.sleep(1)
        st = check(site, kind)
        if st["alive"]:
            log(f"[{kind} {site.name}] started ({st.get('host')}:{st.get('pid')}), log {logf}")
            return st
    log(f"[{kind} {site.name}] did not come up within 30 s; see {logf}")
    return st


def stop(site, kind: str, *, wait: float = 20.0) -> Dict[str, Any]:
    st = check(site, kind)
    stopfile = site.locks_dir / f"{kind}.stop"
    stopfile.parent.mkdir(parents=True, exist_ok=True)
    stopfile.write_text(stamp())
    own = lock_for(site, kind).owner() or {}
    if own.get("host") == HOST and isinstance(own.get("pid"), int) and pid_alive(own["pid"]):
        try:
            os.kill(own["pid"], signal.SIGTERM)
        except OSError:
            pass
    end = time.time() + wait
    while time.time() < end:
        if not lock_for(site, kind).path.exists():
            break
        time.sleep(1)
    st = check(site, kind)
    if st["alive"]:
        log(f"[{kind} {site.name}] still alive on {st.get('host')}; it will exit at its next poll "
            f"of {stopfile}")
    return st


def dumps(d: Dict[str, Any]) -> str:
    return json.dumps(d, ensure_ascii=False)
