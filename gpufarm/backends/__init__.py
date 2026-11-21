"""Scheduler backends.

A backend answers five questions for one site, and nothing else in the package
talks to a scheduler directly:

* ``list_mine()``      our jobs: id, name, state (R/PD/CG/...), gpus, held,
                       reason, pending_seconds, end_time, node
* ``submit(...)``      start a named job with N GPUs running a command
* ``cancel(id)``       stop one of our jobs
* ``free_gpus()``      cards a new job of ours could start on now (None = unknown)
* ``remaining_seconds()`` time left in the allocation this process runs in

Adding PBS/LSF/k8s means writing one more of these.
"""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from ..util import shell_join

Command = Union[str, Sequence[str]]


class NoCapacity(RuntimeError):
    """No free GPU right now (local backend); try again next tick."""


class SubmitError(RuntimeError):
    pass


def command_line(command: Command) -> str:
    if isinstance(command, str):
        return command
    return shell_join([str(c) for c in command])


def render_script(*, header: str, env_setup: str, command: Command,
                  env: Optional[Dict[str, str]] = None, workdir: Optional[str] = None,
                  exec_last: bool = True) -> str:
    lines = ["#!/usr/bin/env bash", header.rstrip(), "set -uo pipefail"]
    if env_setup.strip():
        lines += ["# --- site env_setup", env_setup.rstrip()]
    for k, v in (env or {}).items():
        lines.append(f"export {k}={shlex.quote(str(v))}")
    if workdir:
        lines.append(f"cd {shlex.quote(os.path.expanduser(str(workdir)))} || exit 2")
    cl = command_line(command)
    if isinstance(command, str):
        lines.append(cl)
    else:
        lines.append(("exec " if exec_last else "") + cl)
    return "\n".join(lines) + "\n"


class Backend:
    kind = "base"

    def __init__(self, site) -> None:
        self.site = site

    def list_mine(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def submit(self, *, name: str, command: Command, gpus: int = 1, time: Optional[str] = None,
               env: Optional[Dict[str, str]] = None, workdir: Optional[str] = None,
               log: Optional[Path] = None, extra: Sequence[str] = ()) -> str:
        raise NotImplementedError

    def cancel(self, job_id: str) -> bool:
        raise NotImplementedError

    def free_gpus(self) -> Optional[int]:
        return None

    def remaining_seconds(self) -> Optional[float]:
        return None

    def run_in_job(self, job_id: str, argv: Sequence[str], timeout: float = 60):
        raise NotImplementedError

    def one_job_per_node(self) -> List[Dict[str, Any]]:
        return []
