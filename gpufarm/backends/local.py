"""Bare GPU box with no scheduler.

Jobs are launched detached (``setsid``, stdin from /dev/null, output to a log)
so they survive the ssh session that started them -- a dispatcher started
under a plain ``nohup`` from an ssh command died with the session twice and
left the cards idle with nobody noticing.

GPU assignment is by *reservation*, not by "memory.used < threshold": a freshly
started trainer takes tens of seconds to allocate memory, so a poll right after
a launch still sees the card as free and the next job lands on the same card
(two folds on one GPU, another idle).  Every launched job leaves a record with
the GPU indices it was given; a card is free only if no live record holds it
AND nobody else is using its memory.  ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` makes the
CUDA index equal the nvidia-smi index.

A record is live while its pid is alive with the same kernel start time (pid
reuse safe).  There is no pending state: when no card is free ``submit`` raises
:class:`NoCapacity` and the caller tries again on its next tick.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time as _t
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..util import (atomic_write_json, atomic_write_text, pid_alive, proc_starttime,
                    read_json, run)
from . import Backend, Command, NoCapacity, SubmitError, render_script


# Double fork: the job must NOT be a child of whoever launched it.  A long-lived
# launcher (the keepalive or claim daemon) never waits for it, so a finished job
# would stay a zombie -- its pid still "alive" to kill(0) -- and keep its GPU
# reserved and its name "queued" forever.  The launcher prints the grandchild's
# pid and exits; the grandchild is re-parented to init, which reaps it.
_LAUNCH = r"""
import os, sys
script, log = sys.argv[1], sys.argv[2]
pid = os.fork()
if pid:
    print(pid, flush=True)
    os._exit(0)
os.setsid()
fd = os.open(os.devnull, os.O_RDONLY); os.dup2(fd, 0)
out = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
os.dup2(out, 1); os.dup2(out, 2)
for f in range(3, 256):
    try: os.close(f)
    except OSError: pass
os.execvp("bash", ["bash", script])
"""


def _is_zombie(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[-1].split()[0] in ("Z", "X")
    except (OSError, IndexError):
        return False


def query_gpus() -> Optional[List[Dict[str, Any]]]:
    r = run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total",
             "--format=csv,noheader,nounits"], timeout=30)
    if r is None or r.returncode != 0:
        return None
    out = []
    for line in r.stdout.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 4:
            continue
        try:
            used = int(p[2])
        except ValueError:
            used = None  # a faulted card reports [N/A]
        out.append({"index": int(p[0]), "uuid": p[1], "used_mib": used})
    return out


class LocalBackend(Backend):
    kind = "local"

    @property
    def opts(self) -> Dict[str, Any]:
        return self.site["local"]

    @property
    def state_dir(self) -> Path:
        return self.site.sub("local-jobs")

    # ---------------------------------------------------------------- records
    def _records(self) -> List[Dict[str, Any]]:
        out = []
        d = self.state_dir
        if not d.is_dir():
            return out
        for p in sorted(d.glob("*.json")):
            rec = read_json(p)
            if not isinstance(rec, dict):
                continue
            rec["_path"] = str(p)
            out.append(rec)
        return out

    def _alive(self, rec: Dict[str, Any]) -> bool:
        pid = int(rec.get("pid") or 0)
        if not pid_alive(pid) or _is_zombie(pid):
            return False
        st = rec.get("starttime")
        return st is None or proc_starttime(pid) in (None, st)

    def _retire(self, rec: Dict[str, Any]) -> None:
        p = Path(rec["_path"])
        ended = self.state_dir / "ended"
        ended.mkdir(parents=True, exist_ok=True)
        rec = {k: v for k, v in rec.items() if k != "_path"}
        rec["ended_seen_at"] = _t.time()
        try:
            atomic_write_json(ended / p.name, rec)
            p.unlink()
        except OSError:
            pass

    def list_mine(self) -> List[Dict[str, Any]]:
        jobs = []
        for rec in self._records():
            if rec.get("status") == "starting" and _t.time() - float(rec.get("created", 0)) < 30:
                alive = True
            else:
                alive = self._alive(rec)
            if not alive:
                self._retire(rec)
                continue
            jobs.append({"id": rec["id"], "name": rec["name"], "state": "R",
                         "gpus": len(rec.get("gpu_indices") or []), "held": False,
                         "reason": "", "pending_seconds": None, "end_time": None,
                         "node": os.uname().nodename, "gpu_indices": rec.get("gpu_indices"),
                         "pid": rec.get("pid"), "started": rec.get("created")})
        return jobs

    # ---------------------------------------------------------------- gpus
    def allowed_gpus(self) -> List[int]:
        g = self.opts.get("gpus", "auto")
        if isinstance(g, list):
            return [int(x) for x in g]
        if not self.opts.get("nvidia_smi", True):
            return []
        info = query_gpus() or []
        return [x["index"] for x in info]

    def free_gpu_indices(self) -> List[int]:
        held = set()
        for j in self.list_mine():
            held.update(int(x) for x in (j.get("gpu_indices") or []))
        allowed = self.allowed_gpus()
        busy = set()
        if self.opts.get("nvidia_smi", True):
            info = query_gpus()
            if info is None:
                return []
            limit = int(self.opts.get("busy_mem_mib", 1000))
            for x in info:
                if x["used_mib"] is None or x["used_mib"] >= limit:
                    busy.add(x["index"])
        return [g for g in allowed if g not in held and g not in busy]

    def free_gpus(self) -> Optional[int]:
        return len(self.free_gpu_indices())

    # ---------------------------------------------------------------- submit
    def submit(self, *, name: str, command: Command, gpus: int = 1, time: Optional[str] = None,
               env: Optional[Dict[str, str]] = None, workdir: Optional[str] = None,
               log: Optional[Path] = None, extra: Sequence[str] = (),
               gpu_indices: Optional[List[int]] = None) -> str:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        # serialise launches on this box so two launchers never pick the same card
        from ..util import MkdirLock

        lock = MkdirLock(self.state_dir / ".launch.lock", stale_after=120)
        for _ in range(60):
            if lock.acquire():
                break
            _t.sleep(1)
        else:
            raise SubmitError("could not take the local launch lock")
        try:
            if gpu_indices is None:
                free = self.free_gpu_indices()
                if len(free) < gpus:
                    raise NoCapacity(f"{len(free)} free GPU(s), need {gpus}")
                gpu_indices = free[:gpus]
            jid = f"L{int(_t.time())}{uuid.uuid4().hex[:4]}"
            log = Path(str(log or (self.site.logs_dir / "jobs" / f"{name}.%j.out")).replace("%j", jid))
            log.parent.mkdir(parents=True, exist_ok=True)
            job_env = {"GPUFARM_SITE": self.site.name, "GPUFARM_JOB_ID": jid,
                       "GPUFARM_JOB_NAME": name, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                       "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in gpu_indices),
                       **(env or {})}
            body = render_script(header=f"# gpufarm local job {name} ({jid})",
                                 env_setup=self.site["env_setup"], command=command,
                                 env=job_env, workdir=workdir)
            script = self.site.sub("scripts") / f"{name}.{jid}.sh"
            atomic_write_text(script, body)
            rec_path = self.state_dir / f"{jid}.json"
            atomic_write_json(rec_path, {"id": jid, "name": name, "status": "starting",
                                         "gpu_indices": gpu_indices, "created": _t.time(),
                                         "log": str(log), "script": str(script)})
            import sys

            r = subprocess.run([sys.executable, "-c", _LAUNCH, str(script), str(log)],
                               capture_output=True, text=True, timeout=60,
                               env={**os.environ, **job_env})
            try:
                pid = int(r.stdout.strip().splitlines()[0])
            except (ValueError, IndexError):
                try:
                    rec_path.unlink()
                except OSError:
                    pass
                raise SubmitError(f"launch failed: {r.stderr.strip()[:300]}")
            atomic_write_json(rec_path, {"id": jid, "name": name, "status": "running",
                                         "pid": pid, "pgid": pid,
                                         "starttime": proc_starttime(pid),
                                         "gpu_indices": gpu_indices,
                                         "created": _t.time(),
                                         "log": str(log), "script": str(script)})
            return jid
        finally:
            lock.release()

    def cancel(self, job_id: str) -> bool:
        for rec in self._records():
            if rec.get("id") != job_id:
                continue
            pgid = int(rec.get("pgid") or rec.get("pid") or 0)
            if pgid <= 0:
                return False
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                self._retire(rec)
                return True
            except PermissionError:
                return False
            deadline = _t.time() + float(self.opts.get("term_grace", 30))
            while _t.time() < deadline and self._alive(rec):
                _t.sleep(1)
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            self._retire(rec)
            return True
        return False

    def run_in_job(self, job_id: str, argv: Sequence[str], timeout: float = 60):
        return run(list(argv), timeout=timeout)

    def one_job_per_node(self) -> List[Dict[str, Any]]:
        return [{"id": "local", "node": os.uname().nodename, "state": "R", "gpus": 0}]

    def live_sessions(self) -> set:
        """Session ids of jobs we launched (they all have ppid 1 by design, so
        the orphan sweep must not mistake them for orphans)."""

        out = set()
        for j in self.list_mine():
            if j.get("pid"):
                try:
                    out.add(os.getsid(int(j["pid"])))
                except OSError:
                    pass
        return out
