"""Process-group handling and the orphan sweep.

Why process groups: a worker runs ``bash runner.sh task`` and the real work is
a grandchild.  ``terminate()`` on the shell does not reach it -- bash does not
forward SIGTERM to a foreground child -- so the trainer is re-parented to init
and keeps running.  A leaked trainer keeps writing the same run directory as
the task's next owner (two writers on one checkpoint), holds its GPU memory so
the retry dies with an OOM before touching any data, and burns attempts.  So
every child starts in its own session (``start_new_session=True``) and is
stopped with ``killpg``.

The orphan sweep finds what still escaped: our processes with parent pid 1
whose command line matches the workload patterns, excluding gpufarm's own
daemons and jobs launched detached by the local backend (those are ppid 1 by
design).  A process with SIGKILL already pending that still does not die is
stuck in the driver (a faulted card): nothing but a node reset frees it, so the
right move is to send the task's output somewhere else, not to keep killing.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def kill_group(proc: subprocess.Popen, grace: float) -> None:
    """SIGTERM the child's whole group, wait ``grace``, SIGKILL what is left,
    then SIGKILL the group once more unconditionally (a descendant that ignored
    SIGTERM and outlived its parent is exactly the orphan to prevent)."""

    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        proc.terminate()
    try:
        proc.wait(timeout=max(grace, 1))
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _boot_time() -> float:
    try:
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("btime"):
                return float(line.split()[1])
    except OSError:
        pass
    return time.time()


def scan(patterns: Sequence[str], *, exclude_sessions: Iterable[int] = ()) -> List[Dict[str, Any]]:
    """Our ppid-1 processes whose command line matches any pattern."""

    rx = [re.compile(p) for p in patterns]
    uid = os.getuid()
    me = os.getpid()
    my_sid = os.getsid(0)
    skip_sid = set(exclude_sessions) | {my_sid}
    boot = _boot_time()
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        pid = int(d.name)
        if pid == me:
            continue
        try:
            if d.stat().st_uid != uid:
                continue
            stat = (d / "stat").read_text()
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            status = (d / "status").read_text()
        except OSError:
            continue
        rest = stat.rsplit(")", 1)[-1].split()
        try:
            state, ppid, pgrp, sid = rest[0], int(rest[1]), int(rest[2]), int(rest[3])
            start = int(rest[19]) / CLK_TCK
        except (IndexError, ValueError):
            continue
        if ppid != 1 or sid in skip_sid:
            continue
        if not cmd:
            continue
        # gpufarm's own detached daemons are ppid 1 on purpose
        if "bin/gpufarm" in cmd or "-m gpufarm" in cmd:
            continue
        if rx and not any(r.search(cmd) for r in rx):
            continue
        sigpnd = 0
        for line in status.splitlines():
            if line.startswith(("SigPnd:", "ShdPnd:")):
                try:
                    sigpnd |= int(line.split()[1], 16)
                except ValueError:
                    pass
        out.append({"pid": pid, "pgid": pgrp, "sid": sid, "state": state,
                    "age_s": max(0.0, time.time() - (boot + start)), "cmd": cmd[:300],
                    "sigkill_pending": bool(sigpnd & (1 << (signal.SIGKILL - 1)))})
    return out


def kill(procs: List[Dict[str, Any]], grace: float = 15.0) -> List[str]:
    lines = []
    for p in procs:
        try:
            os.kill(p["pid"], signal.SIGTERM)
            lines.append(f"TERM pid={p['pid']}")
        except ProcessLookupError:
            continue
        except PermissionError as e:
            lines.append(f"cannot signal pid={p['pid']}: {e}")
    deadline = time.time() + grace
    while time.time() < deadline and any(Path(f"/proc/{p['pid']}").exists() for p in procs):
        time.sleep(1)
    for p in procs:
        if Path(f"/proc/{p['pid']}").exists():
            try:
                os.kill(p["pid"], signal.SIGKILL)
                lines.append(f"KILL pid={p['pid']} (ignored TERM)")
            except (ProcessLookupError, PermissionError):
                pass
    time.sleep(2)
    for p in procs:
        if Path(f"/proc/{p['pid']}").exists():
            lines.append(f"UNKILLABLE pid={p['pid']} -- stuck in the kernel/driver; only a node "
                         f"reset frees it. Move the task's output aside instead of retrying.")
    return lines
