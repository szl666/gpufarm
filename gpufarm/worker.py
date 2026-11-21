"""The pilot worker: holds its GPU(s) for the whole allocation and never lets go.

The point of this file is what it does NOT do: it does not exit between tasks.
On a contended cluster the gap between two submissions is exactly when another
user's pending job starts on your card, so one allocation runs

    claim -> run -> commit -> claim -> ...

and stays alive across everything that would normally end a job:

* a task FAILS            -> failure recorded (attempt +1), next task
* the queue is EMPTY      -> keep the card, poll again (or exit after
                             ``idle_exit_minutes`` under idle_policy=match-work)
* operator PAUSE          -> keep the card, claim nothing
* the GPU is UNHEALTHY    -> keep the card (so a successor is not handed the
                             same broken card and burns its attempts too), claim
                             nothing, say so in the log every poll
* required files MISSING  -> keep the card until they land (environment still
                             uploading)
* an unexpected EXCEPTION -> logged, keep going

It exits only when told (drain), when the allocation is about to end (exit
margin -- a standby successor of ours is already pending, see ``claim.py``), or
on SIGTERM.  On SIGTERM/preemption the task's process GROUP is stopped and the
claim is RELEASED, not failed: a kill is not the task's fault, attempts are not
burned, and the task resumes from its own checkpoint in the next worker.

Exit-code contract for task commands::

    0    done
    130  stopped at a checkpoint on request (preemption) -> released
    75   transient failure (EX_TEMPFAIL)                  -> released, retried
    *    failure                                          -> attempt +1
"""

from __future__ import annotations

import os
import signal
import statistics
import subprocess
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import control
from . import gpu as gpumod
from .procs import kill_group
from .queue import TaskQueue, default_ready
from .util import HOST, atomic_write_json, log, newest_mtime, read_json, stamp

EXIT_PREEMPTED = 130
EXIT_TEMPFAIL = 75

_stop = threading.Event()


def _on_term(signum, frame):  # noqa: ARG001
    _stop.set()


def worker_id() -> str:
    job = os.environ.get("SLURM_JOB_ID") or os.environ.get("GPUFARM_JOB_ID") or "nojob"
    return f"{HOST}:{job}:{os.getpid()}"


class Progress(threading.Thread):
    """Heartbeat + progress tracker for one task.

    Liveness of the WORKER (the heartbeat) says nothing about the TASK: a
    trainer spinning on a faulted card, or an inference parent blocked on a dead
    child, leaves the worker perfectly healthy and the claim fresh forever.  The
    only reliable task-level signal is its output moving, so this thread watches
    the newest mtime of the task log (plus the spec's ``progress_files``),
    remembers when it changed, and calls the task stalled after
    ``max(stall_minutes, 3 x its own median gap)`` of silence -- three of its own
    cadences, so a 60-minute-per-epoch task is not flagged after one epoch.
    """

    def __init__(self, q: TaskQueue, name: str, me: str, files: List[Path],
                 stall_minutes: float, interval: float = 60.0) -> None:
        super().__init__(daemon=True)
        self.q, self.name, self.me = q, name, me
        self.files = files
        self.stall_s = stall_minutes * 60.0
        self.interval = interval
        self.phase = "running"
        self.started = time.time()
        self.last_change = self.started
        self.last_mtime: Optional[float] = None
        self.events: List[float] = []
        self.stalled = threading.Event()
        self._done = threading.Event()

    def cadence(self) -> Optional[float]:
        gaps = [b - a for a, b in zip(self.events, self.events[1:]) if b > a]
        return statistics.median(gaps[-10:]) if gaps else None

    def threshold(self) -> float:
        c = self.cadence()
        return max(self.stall_s, 3 * c) if c else self.stall_s

    def poll(self) -> None:
        m = newest_mtime(self.files)
        if m is not None and m != self.last_mtime:
            if self.last_mtime is not None:
                self.last_change = time.time()
                self.events.append(self.last_change)
                self.events = self.events[-21:]
            self.last_mtime = m
        silent = time.time() - self.last_change
        if self.stall_s > 0 and silent > self.threshold():
            self.stalled.set()
        try:
            atomic_write_json(self.q.claim_dir(self.name) / "progress.json", {
                "last_change": self.last_change, "silent_s": silent,
                "cadence_s": self.cadence(), "threshold_s": self.threshold(),
                "stalled": self.stalled.is_set(), "events": self.events[-10:]})
        except OSError:
            pass
        self.q.beat(self.name, self.me, phase=self.phase, started=self.started)

    def run(self) -> None:
        while not self._done.wait(self.interval):
            try:
                self.poll()
            except Exception:  # noqa: BLE001 - never let the heartbeat die
                pass

    def stop(self) -> None:
        self._done.set()


class Worker:
    def __init__(self, site, *, exit_margin: Optional[float] = None, walltime: Optional[str] = None,
                 idle_poll: Optional[float] = None, require: Optional[List[str]] = None,
                 gpu_check: Optional[bool] = None, max_tasks: int = 0,
                 idle_exit_minutes: Optional[float] = None, poll_interval: float = 5.0,
                 progress_interval: float = 60.0, control_poll: float = 30.0) -> None:
        self.site = site
        self.fleet = site["fleet"]
        self.q = site.queue()
        self.qdir = site.queue_dir
        self.me = worker_id()
        self.exit_margin = float(self.fleet["exit_margin"] if exit_margin is None else exit_margin)
        self.idle_poll = float(self.fleet["idle_poll"] if idle_poll is None else idle_poll)
        self.require = list(self.fleet.get("require_paths") or []) + list(require or [])
        self.gpu_check = bool(self.fleet["gpu_check"] if gpu_check is None else gpu_check)
        self.max_tasks = max_tasks
        self.idle_exit = idle_exit_minutes
        self.poll_interval = poll_interval
        self.progress_interval = progress_interval
        self.control_poll = control_poll
        rem = None
        if walltime:
            from .util import parse_duration

            rem = parse_duration(walltime)
        if rem is None:
            try:
                rem = site.backend().remaining_seconds()
            except Exception:  # noqa: BLE001
                rem = None
        self.end_time = (time.time() + rem) if rem is not None else None
        self.env = dict(os.environ)
        # nvidia-smi enumerates in PCI order; make CUDA agree, so the indices in
        # CUDA_VISIBLE_DEVICES are the ones the health check asks about
        self.env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        self.env["GPUFARM_WORKER"] = self.me
        self.env["GPUFARM_QUEUE"] = str(self.qdir)
        self.n_done = 0
        # tasks this worker was just preempted from: an operator preempts to move
        # a task elsewhere (or change it), so taking it straight back defeats it
        self.avoid: Dict[str, float] = {}
        self.preempt_cooldown = 600.0
        self._ctl_cache: Tuple[float, Dict[str, Any]] = (0.0, {})

    # ---------------------------------------------------------------- helpers
    def say(self, msg: str) -> None:
        log(f"[worker {self.me}] {msg}")

    def say_idle(self, msg: str) -> None:
        """Idle states repeat every poll; print one when it changes, then every 10 min."""

        last, t = getattr(self, "_idle_said", ("", 0.0))
        if msg != last or time.time() - t > 600:
            self.say(msg)
            self._idle_said = (msg, time.time())

    def remaining(self) -> Optional[float]:
        return None if self.end_time is None else max(self.end_time - time.time(), 0.0)

    def ctl(self, max_age: float = 0.0) -> Dict[str, Any]:
        t, c = self._ctl_cache
        if not c or time.time() - t > max_age:
            c = control.read(self.qdir)
            self._ctl_cache = (time.time(), c)
        return c

    def ready(self, spec: dict) -> bool:
        if self.avoid.get(spec["name"], 0) > time.time():
            return False
        from .jobs import jv

        return default_ready(spec, lambda s: self.site.expand(s, **jv(spec)))

    def missing_requirements(self) -> List[str]:
        out = []
        for raw in self.require:
            p = self.site.path(raw)
            if not p.exists():
                out.append(str(p))
        return out

    def build(self, name: str, spec: dict) -> Tuple[List[str], Dict[str, str], Optional[str]]:
        cmd = spec.get("command")
        if cmd is None:
            runner = self.fleet.get("runner")
            if not runner:
                raise ValueError("task has no 'command' and fleet.runner is not set")
            cmd = ["bash", runner, name]
        from .jobs import jv

        v = jv(spec)
        cmd = self.site.expand_cmd(cmd, **v)
        argv = ["bash", "-c", cmd] if isinstance(cmd, str) else [str(c) for c in cmd]
        env = dict(self.env)
        env["GPUFARM_TASK"] = name
        env.update(self.site.expand_env(spec.get("env"), **v))
        wd = spec.get("workdir")
        return argv, env, (str(self.site.path(wd, **v)) if wd else None)

    def task_log(self, name: str) -> Path:
        return self.site.logs_dir / "tasks" / f"{name}.log"

    def progress_files(self, name: str, spec: dict) -> List[Path]:
        files = [self.task_log(name)]
        for raw in spec.get("progress_files") or []:
            from .jobs import jv

            p = self.site.path(raw, **jv(spec))
            files.extend(sorted(p.parent.glob(p.name)) if any(c in p.name for c in "*?[") else [p])
        return files

    # ---------------------------------------------------------------- one task
    def run_task(self, name: str, spec: dict) -> str:
        argv, env, cwd = self.build(name, spec)
        logf = self.task_log(name)
        logf.parent.mkdir(parents=True, exist_ok=True)
        prog = Progress(self.q, name, self.me, self.progress_files(name, spec),
                        float(self.fleet.get("stall_minutes") or 0), interval=self.progress_interval)
        prog.phase = "running"
        prog.poll()
        prog.start()
        started = time.time()
        record: Dict[str, Any] = {"worker": self.me, "host": HOST,
                                  "job": self.env.get("SLURM_JOB_ID") or self.env.get("GPUFARM_JOB_ID"),
                                  "gpus": self.env.get("CUDA_VISIBLE_DEVICES"), "argv": argv}
        reason = ""
        rc: Optional[int] = None
        try:
            with logf.open("a") as fh:
                fh.write(f"\n=== {stamp()} worker {self.me} gpus={env.get('CUDA_VISIBLE_DEVICES','?')}\n"
                         f"=== {' '.join(argv)}\n")
                fh.flush()
                proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=cwd,
                                        stdin=subprocess.DEVNULL, start_new_session=True)
                self.say(f"开始 {name}（pid {proc.pid}）")
                while proc.poll() is None:
                    if _stop.is_set():
                        reason = "stop"
                        kill_group(proc, float(self.fleet["term_grace"]))
                        break
                    if name in self.ctl(max_age=self.control_poll)["preempt_tasks"]:
                        reason = "preempt"
                        kill_group(proc, float(self.fleet["preempt_grace"]))
                        break
                    if prog.stalled.is_set() and self.fleet.get("stall_action") == "restart":
                        reason = "stall"
                        kill_group(proc, float(self.fleet["preempt_grace"]))
                        break
                    _stop.wait(self.poll_interval)
                rc = proc.returncode
        except Exception as exc:  # noqa: BLE001 - e.g. command not found
            record["error"] = f"{type(exc).__name__}: {exc}"
            rc = -1
        finally:
            prog.stop()
        record["rc"] = rc
        record["seconds"] = round(time.time() - started, 1)

        if reason == "stop" or (rc is not None and _stop.is_set() and rc != 0):
            self.q.release(name)
            self.say(f"被中止，已释放 {name}，由下一个 worker 从检查点续上")
            return "released"
        if reason == "preempt" or rc == EXIT_PREEMPTED:
            self.q.release(name)
            control.clear_preempt(self.qdir, name)
            self.avoid[name] = time.time() + self.preempt_cooldown
            self.say(f"{name} 按指令让出，交还队列（本 worker {self.preempt_cooldown/60:.0f} 分钟内不再领它）")
            return "released"
        if reason == "stall":
            sf = self.qdir / "stalls" / f"{name}.json"
            n = int((read_json(sf) or {}).get("restarts", 0)) + 1
            atomic_write_json(sf, {"restarts": n, "at": stamp(), "worker": self.me})
            if n > int(self.fleet.get("stall_max_restarts", 2)):
                record["error"] = f"stalled {n} times (no output for {prog.threshold()/60:.0f} min)"
                att = self.q.fail(name, record)
                self.say(f"{name} 第 {n} 次停滞，记为失败（attempt {att}）")
                return "failed"
            self.q.release(name)
            self.say(f"{name} 停滞（{prog.threshold()/60:.0f} 分钟无输出），已杀掉并释放（第 {n} 次）")
            return "released"
        if rc == 0:
            self.q.complete(name, record)
            self.n_done += 1
            self.say(f"{name} 完成，用时 {record['seconds']/60:.1f} 分钟")
            return "done"
        if rc == EXIT_TEMPFAIL:
            self.q.release(name)
            self.say(f"{name} 暂时性失败（rc 75），释放后重试")
            _stop.wait(self.idle_poll)
            return "released"
        record.setdefault("error", f"exit code {rc}")
        att = self.q.fail(name, record)
        cap = self.q.max_attempts_for(spec)
        if att >= cap:
            self.say(f"{name} 失败（{record['error']}，attempt {att}/{cap}）——已停放，worker 不退出、"
                     f"继续占卡。日志 {logf}；修好后执行 gpufarm requeue {name} 即可续算")
        else:
            self.say(f"{name} 失败（{record['error']}，attempt {att}/{cap}）——不退出，稍后重试")
        return "failed"

    # ---------------------------------------------------------------- loop
    def step(self) -> Optional[str]:
        """One pass of the loop.  Returns "exit" to stop, else a status word."""

        ctl = self.ctl()
        if self.me in ctl["drain_workers"]:
            control.clear_drain(self.qdir, self.me)
            self.say(f"收到腾空指令，退出（本次完成 {self.n_done} 个）")
            return "exit"
        left = self.remaining()
        if left is not None and left < self.exit_margin:
            self.say(f"剩余 {left/60:.0f} 分钟 < 余量 {self.exit_margin/60:.0f} 分钟，"
                     f"干净退出让排队的后继接班（本次完成 {self.n_done} 个）")
            return "exit"
        if ctl["paused"]:
            self.say_idle("已暂停：保持占卡，不领新任务")
            return "idle"
        miss = self.missing_requirements()
        if miss:
            self.say_idle(f"依赖尚未就绪（{miss[0]}），保持占卡等待")
            return "idle"
        if self.gpu_check:
            now = time.time()
            if now - getattr(self, "_last_gpu", 0) > float(self.fleet["gpu_check_interval"]):
                self._gpu = gpumod.healthy(gpumod.visible_ids(self.env))
                self._last_gpu = now
            ok, detail = self._gpu
            if not ok:
                self.say_idle(f"GPU 不健康（{detail}）：保持占卡但不领任务，请管理员 reset 这张卡")
                return "idle"
        budget = None if left is None else left - self.exit_margin
        picked = self.q.next_runnable(self.me, ready=self.ready, budget_seconds=budget)
        if picked is None:
            self.say_idle(f"无可运行任务，保持占卡等待（{self.idle_poll:.0f}s）")
            return "idle"
        name, spec = picked
        return self.run_task(name, spec)

    def run(self) -> int:
        signal.signal(signal.SIGTERM, _on_term)
        signal.signal(signal.SIGINT, _on_term)
        try:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        except (AttributeError, ValueError):
            pass
        left = self.remaining()
        self.say(f"启动 site={self.site.name} GPU={self.env.get('CUDA_VISIBLE_DEVICES', '?')} "
                 f"剩余 {'∞' if left is None else f'{left/3600:.1f} h'} 队列 {self.qdir}")
        idle_since: Optional[float] = None
        idle_exit = self.idle_exit
        if idle_exit is None:
            pol = control.effective(self.fleet, self.ctl(), "idle_policy")
            idle_exit = float(self.fleet["idle_exit_minutes"]) if pol == "match-work" else 0.0
        while not _stop.is_set():
            try:
                res = self.step()
            except Exception:  # noqa: BLE001 - an error must not cost the card
                self.say("循环内异常（已记录，继续）:\n" + traceback.format_exc())
                res = "idle"
            if res == "exit":
                break
            if res != "idle":
                self._idle_said = ("", 0.0)
            if res == "idle":
                idle_since = idle_since or time.time()
                if idle_exit and time.time() - idle_since > idle_exit * 60:
                    self.say(f"空闲超过 {idle_exit:g} 分钟，退出归还卡")
                    break
                _stop.wait(self.idle_poll)
            else:
                idle_since = None
                if self.max_tasks and self.n_done >= self.max_tasks:
                    self.say(f"已完成 {self.n_done} 个任务（--max-tasks），退出")
                    break
        self.say(f"退出，本次完成 {self.n_done} 个任务")
        return 0


def exec_task(site, name: str, *, ignore_holds: bool = True) -> int:
    """Run ONE named task in the current allocation (e.g. a multi-GPU task that
    is held so fleet workers cannot take it).  Claims it like a worker would --
    so the queue stays the single source of truth and a second copy cannot
    start -- runs it with the same exit-code contract, and records the result
    in the same shape."""

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    w = Worker(site, gpu_check=False)
    q = w.q
    spec = q.spec(name)
    if spec is None:
        log(f"no such task: {name}")
        return 2
    if q.is_done(name):
        log(f"{name} is already done")
        return 0
    if not q.try_claim(name, w.me, ignore_holds=ignore_holds):
        st = q.claim_state(name) or {}
        log(f"REFUSING: {name} could not be claimed (owner {st.get('worker', '?')}, "
            f"attempts {q.attempts(name)})")
        return 3
    res = w.run_task(name, spec)
    return {"done": 0, "released": EXIT_TEMPFAIL, "failed": 1}.get(res, 1)
