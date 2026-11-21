"""Slurm backend.

Policy knobs live in the site's ``slurm`` section because clusters differ in
ways that make the obvious sbatch line fail:

* some submit filters reject ``--cpus-per-task`` and ``--mem`` ("request only
  the GPU count") -- set ``allow_cpus_per_task``/``allow_mem`` to false;
* a job without a finite ``--time`` is never backfilled into a free window,
  and it stops the scheduler from planning anyone else's large job around it,
  so ``default_time`` is finite and UNLIMITED needs ``allow_unlimited_time``;
* a node can have idle GPUs and still start nothing because its CPUs are all
  allocated -- ``cpus_per_gpu_job`` makes :meth:`free_gpus` CPU-aware.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..util import atomic_write_text, parse_duration, run, warn

_now = time.time  # submit() has a parameter called ``time``
from . import Backend, Command, SubmitError, render_script

_GPU = re.compile(r"gpu(?::[^:(),\s]+)?:(\d+)")
SQUEUE_FMT = "%i|%j|%T|%b|%r|%V|%e|%N|%M"
_STATE = {"RUNNING": "R", "CONFIGURING": "R", "PENDING": "PD", "COMPLETING": "CG",
          "SUSPENDED": "S", "STOPPED": "ST", "REQUEUED": "PD", "REQUEUE_HOLD": "PD",
          "RESV_DEL_HOLD": "PD"}


def gpu_count(tres: str) -> int:
    """``gres/gpu:1`` / ``gres:gpu:rtx:4`` / ``gpu:2`` / ``N/A`` -> int."""

    return sum(int(x) for x in _GPU.findall(tres or ""))


def parse_slurm_time(text: str) -> Optional[float]:
    text = (text or "").strip()
    if not text or text.upper() in ("N/A", "UNKNOWN", "NONE", "INVALID"):
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            # squeue prints the controller's LOCAL time; this runs on the site,
            # so local mktime is the right conversion.  (Computing a pending age
            # on another machine in another zone gives negative numbers.)
            return time.mktime(time.strptime(text, fmt))
        except ValueError:
            continue
    return None


def parse_squeue(text: str, now: Optional[float] = None) -> List[Dict[str, Any]]:
    now = time.time() if now is None else now
    jobs = []
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) < 9:
            continue
        jid, name, state, tres, reason, submit, end, node, elapsed = parts[:9]
        st = _STATE.get(state.strip(), state.strip())
        sub_t = parse_slurm_time(submit)
        reason = reason.strip()
        jobs.append({
            "id": jid.strip(), "name": name.strip(), "state": st, "raw_state": state.strip(),
            "gpus": gpu_count(tres), "reason": reason,
            "held": st == "PD" and reason.startswith("JobHeld"),
            "submit_time": sub_t,
            # negative = parsed in another time zone than the controller's; an
            # unknown age is safer than a wrong one (it feeds migration decisions)
            "pending_seconds": (now - sub_t) if (st == "PD" and sub_t and now >= sub_t) else None,
            "end_time": parse_slurm_time(end), "node": node.strip(),
            "elapsed": elapsed.strip(),
        })
    return jobs


def parse_sinfo(text: str, cpus_per_gpu_job: int = 0) -> int:
    """Free GPUs from ``sinfo -N -O NodeHost,Gres,GresUsed,CPUsState,StateLong``."""

    seen = set()
    free = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        host, gres, used, cpus, state = parts[0], parts[1], parts[2], parts[3], " ".join(parts[4:])
        if host in seen:
            continue
        seen.add(host)
        if any(b in state.lower() for b in ("down", "drain", "fail", "maint", "reserved", "boot")):
            continue
        n = max(gpu_count(gres) - gpu_count(used), 0)
        if cpus_per_gpu_job and cpus.count("/") == 3:
            try:
                idle = int(cpus.split("/")[1])
                n = min(n, idle // int(cpus_per_gpu_job))
            except ValueError:
                pass
        free += n
    return free


class SlurmBackend(Backend):
    kind = "slurm"

    @property
    def opts(self) -> Dict[str, Any]:
        return self.site["slurm"]

    # ---------------------------------------------------------------- query
    def list_mine(self) -> List[Dict[str, Any]]:
        r = run(["squeue", "-h", "-u", self.site.user(), "-o", SQUEUE_FMT], timeout=60)
        if r is None or r.returncode != 0:
            raise RuntimeError(f"squeue failed: {(r.stderr if r else 'not runnable').strip()[:200]}")
        return parse_squeue(r.stdout)

    def free_gpus(self) -> Optional[int]:
        cmd = ["sinfo", "-h", "-N", "-O", "NodeHost:60,Gres:100,GresUsed:100,CPUsState:30,StateLong:40"]
        if self.opts.get("partition"):
            cmd[3:3] = ["-p", str(self.opts["partition"])]
        r = run(cmd, timeout=60)
        if r is None or r.returncode != 0:
            return None
        return parse_sinfo(r.stdout, int(self.opts.get("cpus_per_gpu_job") or 0))

    def remaining_seconds(self) -> Optional[float]:
        end = os.environ.get("SLURM_JOB_END_TIME")
        if end and end.isdigit():
            return max(float(end) - time.time(), 0.0)
        jid = os.environ.get("SLURM_JOB_ID")
        if not jid:
            return None
        r = run(["squeue", "-h", "-j", jid, "-o", "%e"], timeout=30)
        if r is None or r.returncode != 0:
            return None
        t = parse_slurm_time(r.stdout.strip().splitlines()[0] if r.stdout.strip() else "")
        return None if t is None else max(t - time.time(), 0.0)

    # ---------------------------------------------------------------- submit
    def _time(self, t: Optional[str]) -> str:
        t = t or self.opts.get("default_time")
        if parse_duration(t) is None:
            if not self.opts.get("allow_unlimited_time"):
                fallback = self.opts.get("default_time")
                if parse_duration(fallback) is None:
                    raise SubmitError("time is UNLIMITED and allow_unlimited_time is false; "
                                      "set slurm.default_time to a finite value")
                warn(f"time {t!r} is unlimited; using {fallback} so the job can be backfilled")
                return str(fallback)
            return "UNLIMITED" if str(t).strip() in ("", "0") else str(t)
        return str(t)

    def header(self, *, name: str, gpus: int, time_s: str, log: Optional[Path],
               extra: Sequence[str] = ()) -> str:
        o = self.opts
        h = [f"#SBATCH --job-name={name}", "#SBATCH --nodes=1", "#SBATCH --ntasks=1",
             f"#SBATCH --time={time_s}", "#SBATCH --open-mode=append"]
        if log:
            h.append(f"#SBATCH --output={log}")
        if o.get("partition"):
            h.append(f"#SBATCH --partition={o['partition']}")
        if o.get("account"):
            h.append(f"#SBATCH --account={o['account']}")
        if o.get("qos"):
            h.append(f"#SBATCH --qos={o['qos']}")
        if gpus > 0:
            h.append(f"#SBATCH --gres={str(o.get('gres') or 'gpu:{n}').replace('{n}', str(gpus))}")
        if o.get("allow_cpus_per_task", True) and o.get("cpus_per_gpu"):
            h.append(f"#SBATCH --cpus-per-task={int(o['cpus_per_gpu']) * max(gpus, 1)}")
        if o.get("allow_mem", True) and o.get("mem_per_gpu"):
            h.append(f"#SBATCH --mem-per-gpu={o['mem_per_gpu']}")
        for d in list(o.get("extra_directives") or []) + list(extra):
            h.append(d if d.startswith("#SBATCH") else f"#SBATCH {d}")
        return "\n".join(h)

    def submit(self, *, name: str, command: Command, gpus: int = 1, time: Optional[str] = None,
               env: Optional[Dict[str, str]] = None, workdir: Optional[str] = None,
               log: Optional[Path] = None, extra: Sequence[str] = ()) -> str:
        scripts = self.site.sub("scripts")
        log = log or (self.site.logs_dir / "jobs" / f"{name}.%j.out")
        Path(str(log)).parent.mkdir(parents=True, exist_ok=True)
        body = render_script(
            header=self.header(name=name, gpus=gpus, time_s=self._time(time), log=log, extra=extra),
            env_setup=self.site["env_setup"], command=command,
            env={"GPUFARM_SITE": self.site.name, **(env or {})}, workdir=workdir)
        # a fresh file per submission: sbatch copies the script, but a human
        # re-running one by hand should get the version that was submitted
        path = scripts / f"{name}.{int(_now())}.sbatch"
        atomic_write_text(path, body)
        r = run(["sbatch", "--parsable", str(path)], timeout=120)
        if r is None:
            raise SubmitError("sbatch did not run")
        if r.returncode != 0:
            raise SubmitError(r.stderr.strip()[:500] or f"sbatch rc={r.returncode}")
        return r.stdout.strip().split(";")[0].split()[-1]

    def cancel(self, job_id: str) -> bool:
        r = run(["scancel", str(job_id)], timeout=60)
        return r is not None and r.returncode == 0

    # ---------------------------------------------------------------- in-job
    def run_in_job(self, job_id: str, argv: Sequence[str], timeout: float = 60):
        """Run a command inside one of our running allocations.  Compute-node
        names often do not resolve from the login node and there may be no ssh
        to them, but ``srun --overlap`` into our own job always works."""

        return run(["srun", "--overlap", f"--jobid={job_id}", "-n1", "-N1", *argv], timeout=timeout)

    def one_job_per_node(self) -> List[Dict[str, Any]]:
        seen, out = set(), []
        for j in self.list_mine():
            if j["state"] != "R" or not j["node"]:
                continue
            if j["node"] in seen:
                continue
            seen.add(j["node"])
            out.append(j)
        return out

    def host_job(self, prefer_prefix: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """The best of our running jobs to host a long-lived loop in: single
        GPU (a multi-GPU job is the first thing an operator cancels, and two
        loops died that way), latest end time (unlimited is best), preferring
        fleet workers."""

        cands = [j for j in self.list_mine() if j["state"] == "R" and j["gpus"] <= 1]
        if not cands:
            return None

        def key(j):
            end = j["end_time"] or float("inf")
            return (0 if prefer_prefix and j["name"].startswith(prefer_prefix) else 1, -end)

        return sorted(cands, key=key)[0]
