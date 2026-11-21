"""Site configuration.

One JSON file (``#`` and ``//`` comments allowed) describes every machine the
farm runs on.  The SAME file is deployed to each machine and to the
workstation; each process picks its own section with ``--site`` (or
``$GPUFARM_SITE``, or ``default_site``).  The workstation-side watchdog needs
all sections at once, because migrating a job means expanding its paths with
the source site's variables on one side and the target site's on the other.

Nothing in the code knows a host name, a user name or a path.  Everything that
differs between clusters is here: the scheduler, partition policy (some reject
``--cpus-per-task``/``--mem``), whether ``--time`` may be UNLIMITED, whether the
login node reaps detached processes (``daemons.mode``), which GPUs a bare box
may use, the environment set-up snippet, and the ``vars`` that job specs use as
``{placeholders}``.
"""

from __future__ import annotations

import copy
import getpass
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .util import expand, load_commented_json

REPO = Path(__file__).resolve().parents[1]

DEFAULT_SITE: Dict[str, Any] = {
    # "slurm" or "local" (a bare GPU box with no scheduler); "auto" picks slurm
    # when sbatch is on PATH.
    "scheduler": "auto",
    # State lives here: queue/, jobs/, logs/, locks/, local-jobs/.  Must be on a
    # filesystem every worker of this site can see.
    "root": "~/.gpufarm",
    # Workstation side: ssh alias of the site's login node (None = this host).
    "ssh": None,
    "ssh_opts": ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                 "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
                 # connection reuse: a 10-minute watchdog over several sites is
                 # otherwise hundreds of handshakes a day per host
                 "-o", "ControlMaster=auto", "-o", "ControlPath=~/.ssh/gpufarm-%r@%h:%p",
                 "-o", "ControlPersist=600"],
    # How the workstation invokes gpufarm ON the site.  Raw shell (so $HOME
    # works); arguments are appended quoted.  Default derived from python/home.
    "remote_cmd": None,
    # Interpreter that runs gpufarm itself on the site.  Stdlib only, so the
    # system python is fine -- the worker holds the card before the training
    # environment even exists.
    "python": None,
    # Path of bin/gpufarm on the site (default: this checkout).
    "gpufarm_bin": None,
    # Path of this config file on the site (default: the one loaded).
    "config_path": None,
    "vars": {},
    # Shell snippet prepended to every batch script / launched job.
    "env_setup": "",
    "queue": {
        "heartbeat_ttl": 900,
        "max_attempts": 3,
        # Cap on a task's est_seconds for walltime fitting; None = no cap.
        "est_seconds_cap": None,
    },
    "slurm": {
        "partition": None,
        "gres": "gpu:{n}",
        "account": None,
        "qos": None,
        # Some sites' submit filters reject these outright.
        "allow_cpus_per_task": True,
        "cpus_per_gpu": None,
        "allow_mem": True,
        "mem_per_gpu": None,
        # A job without a finite --time can never be backfilled, and it also
        # blocks other users' large jobs from ever being planned around it.
        "default_time": "1-00:00:00",
        "allow_unlimited_time": False,
        "extra_directives": [],
        # Free-GPU counting: a node whose CPUs are all allocated cannot start a
        # GPU job however many cards are idle.  CPUs one GPU job needs (0 = ignore).
        "cpus_per_gpu_job": 0,
        "user": None,
    },
    "local": {
        # "auto" = every card nvidia-smi lists; or an explicit list of indices.
        "gpus": "auto",
        # A card with more memory than this in use belongs to someone else.
        "busy_mem_mib": 1000,
        # False in tests / on machines without nvidia-smi.
        "nvidia_smi": True,
        "term_grace": 30,
    },
    "fleet": {
        "worker_prefix": "gfw-",
        "gpus_per_worker": 1,
        "walltime": "7-00:00:00",
        "exit_margin": 900,
        "idle_poll": 45,
        # "hold": keep target cards even with nothing to run (staged uploads,
        #         contended clusters where a released card is gone for hours);
        # "match-work": never hold more workers than there is work, and let
        #         idle workers exit after idle_exit_minutes.
        "idle_policy": "hold",
        "idle_exit_minutes": 30,
        # Run tasks that carry no "command" as: bash <runner> <task>.
        "runner": None,
        # Hold the card but claim nothing until these exist (e.g. the training
        # interpreter of a still-uploading environment).
        "require_paths": [],
        # SIGTERM -> SIGKILL grace for a task's process group when the
        # allocation is ending.  Must be shorter than Slurm's KillWait (30 s by
        # default) or the claim is never released and waits out the TTL.
        "term_grace": 25,
        # Same, for an operator preemption (no external deadline).
        "preempt_grace": 120,
        "gpu_check": True,
        "gpu_check_interval": 120,
        # A task is stalled when its log has not moved for
        # max(stall_minutes, 3 x its own measured cadence).
        "stall_minutes": 90,
        # "report" or "restart" (kill + release without burning an attempt).
        "stall_action": "report",
        "stall_max_restarts": 2,
        # Count our non-worker GPU jobs (multi-GPU jobs, one-off jobs) against
        # target_gpus so the fleet shrinks while they run.
        "count_other_jobs": True,
        "max_per_round": 8,
        "max_total": 500,
        "interval": 300,
    },
    "keepalive": {
        "interval": 300,
        # Missing jobs wait this many ticks before resubmission (NFS lag: a
        # finished job can leave squeue before its done-marker is visible).
        "debounce_ticks": 1,
        "dedup": True,
        # Refuse after this many resubmissions without the checkpoint moving
        # (a crash loop would otherwise resubmit every tick forever).
        "no_progress_limit": 3,
        "max_submits_per_day": 24,
    },
    "daemons": {
        # "detach": setsid on this host.  "in-job": run inside one of our own
        # running single-GPU jobs via srun --overlap, for login nodes that reap
        # processes left behind by an ssh session.
        "mode": "detach",
    },
    "orphans": {
        # Regexes of command lines that count as our workload.
        "patterns": [],
    },
}

DEFAULT_WATCH: Dict[str, Any] = {
    "sites": [],
    "fallback": {},
    "pending_limit": "90m",
    "interval": "10m",
    "daemons": ["keepalive"],
    "failure_backoff": 3,
}


def _merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "vars":
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Site:
    def __init__(self, name: str, data: Dict[str, Any], config: "Config") -> None:
        self.name = name
        self.raw = data
        self.cfg = _merge(DEFAULT_SITE, data)
        self.config = config
        sched = self.cfg["scheduler"]
        if sched == "auto":
            sched = "slurm" if shutil.which("sbatch") else "local"
        if sched not in ("slurm", "local"):
            raise ValueError(f"site {name}: unknown scheduler {sched!r}")
        self.scheduler = sched

    # ---------------------------------------------------------------- basics
    def __getitem__(self, key: str) -> Any:
        return self.cfg[key]

    @property
    def is_remote(self) -> bool:
        return bool(self.cfg.get("ssh"))

    @property
    def root_raw(self) -> str:
        return str(self.cfg["root"])

    @property
    def root(self) -> Path:
        return Path(os.path.expanduser(self.root_raw))

    def sub(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    @property
    def queue_dir(self) -> Path:
        return self.sub("queue")

    @property
    def logs_dir(self) -> Path:
        return self.sub("logs")

    @property
    def jobs_dir(self) -> Path:
        return self.sub("jobs")

    @property
    def locks_dir(self) -> Path:
        return self.sub("locks")

    def user(self) -> str:
        return self.cfg["slurm"].get("user") or os.environ.get("USER") or getpass.getuser()

    # ---------------------------------------------------------------- templates
    def variables(self, **extra: str) -> Dict[str, str]:
        v = {"root": self.root_raw, "site": self.name}
        v.update({k: str(x) for k, x in (self.cfg.get("vars") or {}).items()})
        v.update({k: str(x) for k, x in extra.items()})
        # one level of self-reference ("runs": "{root}/runs")
        for _ in range(3):
            v = {k: (expand(x, v) if isinstance(x, str) else x) for k, x in v.items()}
        return v

    def expand(self, template: Any, **extra: str) -> Any:
        return expand(template, self.variables(**extra))

    def expand_cmd(self, cmd: Any, **extra: str) -> Any:
        """Placeholders, then a leading ``~`` in each argv element (a list
        command is shell-quoted into the batch script, so the shell would not
        expand it).  A string command is left to the shell."""

        cmd = self.expand(cmd, **extra)
        if isinstance(cmd, list):
            return [os.path.expanduser(str(c)) if str(c).startswith("~") else str(c) for c in cmd]
        return cmd

    def expand_env(self, env: Optional[Dict[str, Any]], **extra: str) -> Dict[str, str]:
        out = {}
        for k, v in (env or {}).items():
            v = str(self.expand(str(v), **extra))
            out[str(k)] = os.path.expanduser(v) if v.startswith("~") else v
        return out

    def path(self, template: str, **extra: str) -> Path:
        """Expand placeholders AND ``~`` -- only valid on the site itself."""

        return Path(os.path.expanduser(self.expand(template, **extra)))

    # ---------------------------------------------------------------- invocation
    @staticmethod
    def _local(x: Optional[str]) -> Optional[str]:
        return os.path.expanduser(os.path.expandvars(x)) if x else x

    def python(self) -> str:
        return self._local(self.cfg.get("python")) or sys.executable

    def gpufarm_bin(self) -> str:
        return self._local(self.cfg.get("gpufarm_bin")) or str(REPO / "bin" / "gpufarm")

    def config_path(self) -> Optional[str]:
        return self._local(self.cfg.get("config_path")) or (str(self.config.path) if self.config.path else None)

    def self_argv(self) -> List[str]:
        """argv that re-invokes gpufarm for this site, used inside batch
        scripts and detached daemons on the site."""

        argv = [self.python(), self.gpufarm_bin()]
        cp = self.config_path()
        if cp:
            argv += ["--config", cp]
        return argv + ["--site", self.name]

    def remote_prefix(self) -> str:
        rc = self.cfg.get("remote_cmd")
        if rc:
            return rc
        py = self.cfg.get("python") or "python3"
        binp = self.cfg.get("gpufarm_bin") or "$HOME/gpufarm/bin/gpufarm"
        cp = self.cfg.get("config_path")
        cfg = f" --config {cp}" if cp else ""
        return f"{py} {binp}{cfg} --site {self.name}"

    # ---------------------------------------------------------------- objects
    def queue(self):
        from .queue import TaskQueue

        q = self.cfg["queue"]
        return TaskQueue(self.queue_dir, heartbeat_ttl=float(q["heartbeat_ttl"]),
                         max_attempts=int(q["max_attempts"]),
                         est_seconds_cap=q.get("est_seconds_cap"))

    def backend(self):
        if self.scheduler == "slurm":
            from .backends.slurm import SlurmBackend

            return SlurmBackend(self)
        from .backends.local import LocalBackend

        return LocalBackend(self)


class Config:
    def __init__(self, data: Dict[str, Any], path: Optional[Path]) -> None:
        self.data = data or {}
        self.path = path
        self.sites: Dict[str, Site] = {}
        for name, sd in (self.data.get("sites") or {}).items():
            self.sites[name] = Site(name, sd or {}, self)
        if not self.sites:
            self.sites["default"] = Site("default", {}, self)
        self.watch = _merge(DEFAULT_WATCH, self.data.get("watch") or {})

    def site(self, name: Optional[str] = None) -> Site:
        name = name or os.environ.get("GPUFARM_SITE") or self.data.get("default_site")
        if name:
            if name not in self.sites:
                raise SystemExit(f"gpufarm: no site {name!r} in {self.path} "
                                 f"(have: {', '.join(self.sites)})")
            return self.sites[name]
        if len(self.sites) == 1:
            return next(iter(self.sites.values()))
        raise SystemExit("gpufarm: several sites configured; pass --site or set default_site")


def default_config_path() -> Optional[Path]:
    env = os.environ.get("GPUFARM_CONFIG")
    if env:
        return Path(os.path.expanduser(env))
    p = Path(os.path.expanduser("~/.config/gpufarm/config.json"))
    return p if p.exists() else None


def load(path: Optional[str] = None) -> Config:
    p = Path(os.path.expanduser(path)) if path else default_config_path()
    if p is None:
        return Config({}, None)
    if not p.exists():
        raise SystemExit(f"gpufarm: config {p} does not exist")
    return Config(load_commented_json(p), p.resolve())
