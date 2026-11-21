"""``gpufarm`` command line.  Run ``gpufarm -h`` / ``gpufarm <cmd> -h``."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__, claim, config, control, daemon, jobs, status
from .queue import dump as dump_spec
from .util import as_list, atomic_write_text, fmt_age, log, md5sum, parse_duration, stamp


def _kv(items: List[str]) -> Dict[str, str]:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"expected KEY=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def _read_spec(arg: Optional[str]) -> Dict[str, Any]:
    if not arg:
        return {}
    text = sys.stdin.read() if arg == "-" else Path(arg).expanduser().read_text()
    d = json.loads(text)
    if not isinstance(d, dict):
        raise SystemExit("spec must be a JSON object")
    return d


def _print(obj: Any, as_json: bool) -> None:
    if as_json:
        print(status.dumps(obj))
    else:
        print(json.dumps(obj, indent=1, ensure_ascii=False, default=str))


def _seconds(text: Optional[str]) -> Optional[float]:
    return parse_duration(text) if text else None


# --------------------------------------------------------------------- queue
def cmd_init(site, a) -> int:
    for d in (site.root, site.logs_dir, site.jobs_dir, site.locks_dir):
        d.mkdir(parents=True, exist_ok=True)
    q = site.queue()
    if not control.exists(site.queue_dir):
        control.write(site.queue_dir, dict(control.DEFAULTS), create=True)
    print(f"site {site.name} ({site.scheduler}) initialised at {site.root}")
    print(f"  queue    {q.root}")
    print(f"  jobs     {site.jobs_dir}")
    print(f"  logs     {site.logs_dir}")
    return 0


def cmd_add(site, a) -> int:
    q = site.queue()
    spec = _read_spec(a.spec)
    if a.tail:
        spec["command"] = a.tail
    if a.cmd:
        spec["command"] = a.cmd
    if a.priority is not None:
        spec["priority"] = a.priority
    if a.est:
        spec["est_seconds"] = _seconds(a.est)
    if a.depends_on:
        spec["depends_on"] = list(spec.get("depends_on") or []) + a.depends_on
    if a.requires:
        spec["requires"] = list(spec.get("requires") or []) + a.requires
    if a.env:
        spec["env"] = {**(spec.get("env") or {}), **_kv(a.env)}
    if a.workdir:
        spec["workdir"] = a.workdir
    if a.max_attempts:
        spec["max_attempts"] = a.max_attempts
    if a.progress_file:
        spec["progress_files"] = a.progress_file
    if "command" not in spec and not site["fleet"].get("runner"):
        raise SystemExit("task needs a command (-- argv..., --cmd STR, or a spec) "
                         "or the site needs fleet.runner")
    if q.add(a.name, spec, overwrite=a.replace):
        print(f"added {a.name}")
        return 0
    print(f"{a.name} exists (use --replace)")
    return 1


def cmd_tasks(site, a) -> int:
    q = site.queue()
    claimed = set(q.claimed())
    rows = []
    for n in q.all_tasks():
        spec = q.spec(n) or {}
        if q.is_done(n):
            st = "done"
        elif n in claimed:
            st = (q.claim_state(n) or {}).get("phase", "claimed")
        elif q.is_parked(n, spec):
            st = "FAILED"
        elif q.holds(spec):
            st = "held " + ",".join(q.holds(spec))
        elif not q.deps_satisfied(spec):
            st = "waiting-deps"
        else:
            st = "pending"
        rows.append({"task": n, "state": st, "attempts": q.attempts(n), "priority": spec.get("priority", 100)})
    if a.json:
        print(status.dumps(rows))
    else:
        for r in rows:
            print(f"{r['task']:<50} {r['state']:<24} attempts {r['attempts']}")
        print(json.dumps(q.summary(), ensure_ascii=False))
    return 0


def cmd_show(site, a) -> int:
    q = site.queue()
    out = {"spec": q.spec(a.name), "done": q.done_record(a.name),
           "failed": (q.root / "failed" / f"{a.name}.json").exists() and json.loads(
               (q.root / "failed" / f"{a.name}.json").read_text()),
           "claim": q.claim_state(a.name), "heartbeat_age_s": q.heartbeat_age(a.name)}
    _print(out, a.json)
    return 0


def cmd_requeue(site, a) -> int:
    q = site.queue()
    for n in a.names:
        p = q.requeue(n)
        print(f"{n}: " + (f"failure record cleared (kept at {p})" if p else "no failure record"))
        if a.done:
            p = q.reset_done(n)
            print(f"{n}: " + (f"done record cleared (kept at {p})" if p else "no done record"))
    return 0


def cmd_hold(site, a) -> int:
    q = site.queue()
    for n in a.names:
        if a.release:
            print(f"{n}: removed {q.unhold(n, a.tag)}")
        else:
            q.hold(n, a.tag or "manual")
            print(f"{n}: held ({q.holds(q.spec(n))})")
    return 0


def cmd_task_exec(site, a) -> int:
    from .worker import exec_task

    return exec_task(site, a.name, ignore_holds=not a.respect_holds)


def cmd_task_submit(site, a) -> int:
    """Run a farm task as its own (multi-GPU) job, kept alive like any job.

    The task is HELD first so no fleet worker can claim it; the job then claims
    it itself with ``task exec`` (holds ignored), so the queue still records one
    owner and one result."""

    q = site.queue()
    if q.spec(a.name) is None:
        raise SystemExit(f"no task {a.name}")
    q.hold(a.name, a.hold_tag)
    spec = {"name": f"task-{a.name}", "command": site.self_argv() + ["task", "exec", a.name],
            "gpus": a.gpus, "time": a.time,
            "done_when": [f"{{root}}/queue/done/{a.name}.json"], "fresh": True,
            "note": f"farm task {a.name} on {a.gpus} GPU(s)", "extra": a.extra or []}
    jobs.Registry(site).put(spec, replace=a.replace)
    print(f"held {a.name} ({jobs.Registry(site).dir}/task-{a.name}.json registered)")
    jobs.tick(site, only=[spec["name"]], no_debounce=True)
    return 0


# --------------------------------------------------------------------- fleet
def cmd_worker(site, a) -> int:
    from .worker import Worker

    w = Worker(site, exit_margin=a.exit_margin, walltime=a.walltime, idle_poll=a.idle_poll,
               require=a.require, gpu_check=False if a.no_gpu_check else None,
               max_tasks=a.max_tasks, idle_exit_minutes=a.idle_exit_minutes)
    return w.run()


def cmd_claim(site, a) -> int:
    if a.loop:
        total = {"n": 0}

        def t():
            r = claim.tick(site, submitted_so_far=total["n"])
            total["n"] += len(r.get("submitted") or [])

        return daemon.run_loop(site, "claim", t)
    from .util import MkdirLock

    lk = MkdirLock(site.locks_dir / "claim.tick", stale_after=600)
    if not lk.acquire():
        print("another claim pass is running; try again in a minute")
        return 1
    try:
        r = claim.tick(site, dry_run=a.dry_run)
    finally:
        lk.release()
    if a.json:
        print(status.dumps(r))
    return 0


def cmd_control(site, a) -> int:
    qd = site.queue_dir
    st = control.read(qd)
    changed = []

    def setk(k, v):
        if st.get(k) != v:
            changed.append(f"{k}: {st.get(k)!r} -> {v!r}")
            st[k] = v

    if a.target is not None:
        setk("target_gpus", a.target)
    if a.standby is not None:
        setk("standby", a.standby)
    if a.policy is not None:
        setk("idle_policy", None if a.policy == "default" else a.policy)
    if a.max_per_round is not None:
        setk("max_per_round", a.max_per_round)
    if a.pause:
        setk("paused", True)
    if a.resume:
        setk("paused", False)
    for t in a.preempt:
        if t not in st["preempt_tasks"]:
            st["preempt_tasks"] = st["preempt_tasks"] + [t]
            changed.append(f"preempt + {t}")
    for t in a.unpreempt:
        if t in st["preempt_tasks"]:
            st["preempt_tasks"] = [x for x in st["preempt_tasks"] if x != t]
            changed.append(f"preempt - {t}")
    for w in a.drain:
        if w not in st["drain_workers"]:
            st["drain_workers"] = st["drain_workers"] + [w]
            changed.append(f"drain + {w}")
    for w in a.undrain:
        if w in st["drain_workers"]:
            st["drain_workers"] = [x for x in st["drain_workers"] if x != w]
            changed.append(f"drain - {w}")
    if a.note is not None:
        setk("note", a.note)
    if changed:
        try:
            after = control.write(qd, st)
        except control.NotAQueue as e:
            raise SystemExit(str(e))
        print(f"updated {control.path_for(qd)} (takes effect on the next pass, no restart):")
        for c in changed:
            print(f"  {c}")
        # re-read and show what is ACTUALLY on disk, not what we meant to write
        print(f"on disk now: target_gpus={after['target_gpus']} standby={after['standby']} "
              f"paused={after['paused']} idle_policy={after['idle_policy']} updated_at={after['updated_at']}")
    else:
        print(json.dumps(st, indent=1, ensure_ascii=False))
    return 0


# --------------------------------------------------------------------- jobs
def cmd_job_add(site, a) -> int:
    reg = jobs.Registry(site)
    spec = _read_spec(a.spec)
    spec["name"] = a.name or spec.get("name")
    if not spec.get("name"):
        raise SystemExit("job needs a name")
    if a.tail:
        spec["command"] = a.tail
    if a.cmd:
        spec["command"] = a.cmd
    for k, v in (("gpus", a.gpus), ("time", a.time), ("workdir", a.workdir),
                 ("resume_from", a.resume_from), ("note", a.note)):
        if v is not None:
            spec[k] = v
    if a.done_when:
        spec["done_when"] = a.done_when
    if a.fresh:
        spec["fresh"] = True
    if a.env:
        spec["env"] = {**(spec.get("env") or {}), **_kv(a.env)}
    if a.extra:
        spec["extra"] = a.extra
    if a.fingerprint_file:
        spec["fingerprint"] = {"file": a.fingerprint_file, "line": a.fingerprint_line,
                               "expect": a.expect}
    if a.sync or a.verify:
        spec["migrate"] = {"sync": a.sync or [], "verify": a.verify or []}
    try:
        ok = reg.put(spec, replace=a.replace)
    except ValueError as e:
        raise SystemExit(str(e))
    if not ok:
        print(f"{spec['name']} is already registered (use --replace)")
        return 1
    print(f"registered {spec['name']} -> {reg.dir / (spec['name'] + '.json')}")
    if a.submit:
        jobs.tick(site, only=[spec["name"]], no_debounce=True)
    return 0


def cmd_job_list(site, a) -> int:
    rows = jobs.listing(site)
    if a.json:
        print(status.dumps(rows))
        return 0
    for r in rows:
        q = ",".join(f"{j['id']}:{j['state']}" for j in r["queue"]) or "-"
        state = "done" if r["done"] else ("migrated->" + r["migrated_to"] if r["migrated_to"] else q)
        msg = (r.get("last_message") or "").splitlines()[0][:80] if r.get("last_message") else ""
        print(f"{r['name']:<32} {'' if r['enabled'] else '[off] '}{state:<18} "
              f"ckpt {fmt_age(r['checkpoint_age_s']):>6}  {msg}")
    return 0


def cmd_job_show(site, a) -> int:
    for r in jobs.listing(site):
        if r["name"] == a.name:
            r["state"] = jobs.Registry(site).state(a.name)
            _print(r, a.json)
            return 0
    raise SystemExit(f"no job {a.name}")


def cmd_job_simple(site, a) -> int:
    reg = jobs.Registry(site)
    if a.action == "rm":
        print("removed" if reg.remove(a.name) else "no such job")
    elif a.action in ("enable", "disable"):
        spec = reg.get(a.name)
        if spec is None:
            raise SystemExit(f"no job {a.name}")
        spec["enabled"] = a.action == "enable"
        reg.put(spec, replace=True)
        if a.action == "enable":
            st = reg.state(a.name)
            st.pop("migrated_to", None)
            reg.save_state(a.name, st)
        print(f"{a.name}: {a.action}d")
    elif a.action == "reset":
        reg.reset(a.name)
        print(f"{a.name}: guards reset (submission history, no-progress count, checkpoint-seen)")
    return 0


def cmd_job_cancel(site, a) -> int:
    gone = jobs.cancel(site, a.name, migrated_to=a.migrated_to, disable=a.disable)
    if a.json:
        print(status.dumps({"cancelled": gone}))
    else:
        print(f"cancelled {gone or 'nothing'}" + (f"; marked migrated to {a.migrated_to}" if a.migrated_to else ""))
    return 0


def cmd_keepalive(site, a) -> int:
    r = jobs.tick(site, dry_run=a.dry_run, only=a.only or None, no_debounce=a.no_debounce)
    if a.json:
        print(status.dumps(r))
    return 0


def cmd_daemon(site, a) -> int:
    kind = a.kind
    if a.action == "run":
        if kind == "keepalive":
            return daemon.run_loop(site, kind, lambda: jobs.tick(site), ticks=a.ticks)
        total = {"n": 0}

        def t():
            r = claim.tick(site, submitted_so_far=total["n"])
            total["n"] += len(r.get("submitted") or [])

        return daemon.run_loop(site, kind, t, ticks=a.ticks)
    if a.action == "start":
        r = daemon.start(site, kind, mode=a.mode)
    elif a.action == "stop":
        r = daemon.stop(site, kind)
    else:
        r = daemon.check(site, kind)
    if a.json:
        print(daemon.dumps(r))
    elif a.action == "check":
        print(f"{kind}: {'alive' if r['alive'] else 'DOWN'} "
              + (f"{r.get('host')}:{r.get('pid')} heartbeat {fmt_age(r.get('age_s'))}" if r.get("host") else ""))
    return 0 if r.get("alive") or a.action == "stop" else 1


def cmd_dedup(site, a) -> int:
    be = site.backend()
    names = set(jobs.Registry(site).names())
    by = {}
    for j in be.list_mine():
        if a.any or j["name"] in names:
            by.setdefault(j["name"], []).append(j)
    n = 0
    for name, js in sorted(by.items()):
        if len(js) < 2:
            continue
        js = sorted(js, key=jobs._job_key)
        for extra in js[1:]:
            print(f"{name}: {'would cancel' if a.dry_run else 'cancel'} {extra['id']} ({extra['state']}), "
                  f"keeping {js[0]['id']}")
            if not a.dry_run:
                be.cancel(extra["id"])
            n += 1
    print(f"{n} duplicate(s)")
    return 0


# --------------------------------------------------------------------- ops
def cmd_gpus(site, a) -> int:
    be = site.backend()
    mine = be.list_mine()
    out = {"site": site.name, "free": be.free_gpus(),
           "mine_running": sum(j["gpus"] for j in mine if j["state"] == "R"),
           "mine_pending": sum(j["gpus"] for j in mine if j["state"] == "PD")}
    if be.kind == "local":
        out["free_indices"] = be.free_gpu_indices()
    _print(out, a.json)
    return 0


def cmd_gpu_health(site, a) -> int:
    rows = status.gpu_health_jobs(site) if a.jobs else status.gpu_health_local()
    if a.json:
        print(status.dumps(rows))
    else:
        for r in rows:
            print(f"{r.get('job', '-'):<10} {r.get('node', '-'):<14} gpu {r.get('index', '?'):<3} "
                  f"{r.get('pci.bus_id', ''):<16} util {r.get('utilization.gpu', '?'):>5} "
                  f"power {r.get('power.draw', '?'):>8}  {r['verdict']}")
        bad = [r for r in rows if r["verdict"] != "OK"]
        print(f"{len(rows)} card(s), {len(bad)} not OK")
    return 1 if any(r["verdict"] != "OK" for r in rows) else 0


def cmd_orphans(site, a) -> int:
    from . import procs

    if a.all_nodes:
        be = site.backend()
        rows = []
        for j in be.one_job_per_node():
            argv = site.self_argv() + ["orphans", "--json"] + sum((["--pattern", p] for p in a.pattern), [])
            if a.kill:
                argv.append("--kill")
            r = be.run_in_job(j["id"], argv, timeout=120)
            try:
                got = json.loads((r.stdout if r else "").strip().splitlines()[-1])
            except (ValueError, IndexError):
                got = [{"node": j["node"], "error": (r.stderr if r else "srun failed")[:200]}]
            for g in got:
                g.setdefault("node", j["node"])
            rows += got
    else:
        rows = status.orphans_local(site, a.pattern or None)
        for r in rows:
            r["node"] = os.uname().nodename
        if a.kill and rows:
            for line in procs.kill(rows):
                print(line, file=sys.stderr)
    if a.json:
        print(status.dumps(rows))
    else:
        for r in rows:
            flag = " SIGKILL-PENDING(unkillable)" if r.get("sigkill_pending") else ""
            print(f"ORPHAN {r.get('node')} pid={r.get('pid')} age {fmt_age(r.get('age_s'))} "
                  f"stat={r.get('state')}{flag}  {r.get('cmd', r.get('error', ''))[:160]}")
        if not rows:
            print("no orphans (no process of ours with ppid 1 matches the patterns)")
    return 0


def cmd_stalls(site, a) -> int:
    rows = [r for r in status.claims(site) if r["stalled"] or r["heartbeat_stale"] or a.all]
    if a.json:
        print(status.dumps(rows))
    else:
        for r in rows:
            print(f"{r['task']:<44} silent {fmt_age(r['silent_s'])} (threshold {fmt_age(r['threshold_s'])}, "
                  f"cadence {fmt_age(r['cadence_s'])}) heartbeat {fmt_age(r['heartbeat_age_s'])} "
                  f"{r['worker']}{' STALLED' if r['stalled'] else ''}{' HEARTBEAT-STALE' if r['heartbeat_stale'] else ''}")
        if not rows:
            print("no stalled claims")
    return 0


def cmd_status(site, a) -> int:
    while True:
        s = status.collect(site)
        if a.html:
            atomic_write_text(Path(a.html).expanduser(), status.render_html(s))
        if a.json:
            print(status.dumps(s))
        elif not a.html or not a.loop:
            print(status.render_text(s))
        if not a.loop:
            return 0
        time.sleep(a.loop)


def cmd_pathinfo(site, a) -> int:
    out = {}
    for raw in a.paths:
        p = Path(os.path.expanduser(raw))
        d = {"exists": p.exists(), "is_dir": p.is_dir()}
        if p.is_file():
            d["size"] = p.stat().st_size
            d["mtime"] = p.stat().st_mtime
            if a.md5:
                d["md5"] = md5sum(p)
        out[raw] = d
    print(json.dumps(out))
    return 0


def cmd_mkdirs(site, a) -> int:
    for raw in a.paths:
        Path(os.path.expanduser(raw)).mkdir(parents=True, exist_ok=True)
    return 0


def cmd_config(site, a) -> int:
    print(json.dumps({"site": site.name, "scheduler": site.scheduler, "config_file": str(site.config.path),
                      "root": str(site.root), "vars": site.variables(), "self_argv": site.self_argv(),
                      "remote_prefix": site.remote_prefix(), "cfg": site.cfg}, indent=1,
                     ensure_ascii=False, default=str))
    return 0


# --------------------------------------------------------------------- workstation
def cmd_watch(cfg, a) -> int:
    from .watch import watch

    sites = a.sites.split(",") if a.sites else None
    return watch(cfg, sites=sites, ticks=a.ticks, interval=_seconds(a.interval), dry_run=a.dry_run,
                 migrate_enabled=not a.no_migrate)


def cmd_migrate(cfg, a) -> int:
    from .watch import migrate

    return 0 if migrate(cfg, a.name, a.src, a.dst, dry_run=a.dry_run) else 1


def cmd_remote(cfg, a) -> int:
    from .watch import Remote

    site = cfg.site(a.target)
    r = Remote(site).gpufarm(a.tail, timeout=a.timeout)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode


# --------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gpufarm", description="GPU task farm: auto-claim GPUs, run a queue "
                                "of tasks without releasing cards, bring killed jobs back.")
    p.add_argument("--config", help="config JSON (default $GPUFARM_CONFIG or ~/.config/gpufarm/config.json)")
    p.add_argument("--site", help="site name in the config (default $GPUFARM_SITE / default_site)")
    p.add_argument("--version", action="version", version=f"gpufarm {__version__}")
    sp = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    def add(name, fn, help_, site=True):
        x = sp.add_parser(name, help=help_, description=help_)
        x.set_defaults(fn=fn, needs_site=site)
        return x

    add("init", cmd_init, "create the state directories and CONTROL.json for this site")

    x = add("add", cmd_add, "add a task to the farm queue (command after --)")
    x.add_argument("name")
    x.add_argument("--cmd", help="command as one shell string")
    x.add_argument("--spec", help="JSON spec file (or - for stdin); flags override it")
    x.add_argument("--priority", type=float)
    x.add_argument("--est", help="estimated runtime, e.g. 6h or 1-12:00:00")
    x.add_argument("--depends-on", action="append", default=[])
    x.add_argument("--requires", action="append", default=[], help="path that must exist first")
    x.add_argument("--env", action="append", default=[], metavar="K=V")
    x.add_argument("--workdir")
    x.add_argument("--max-attempts", type=int)
    x.add_argument("--progress-file", action="append", default=[])
    x.add_argument("--replace", action="store_true")

    x = add("tasks", cmd_tasks, "list farm tasks and their state")
    x.add_argument("--json", action="store_true")
    x = add("show", cmd_show, "show one task (spec, claim, done/failed records)")
    x.add_argument("name")
    x.add_argument("--json", action="store_true")
    x = add("requeue", cmd_requeue, "clear failure records (archived) so tasks run again")
    x.add_argument("names", nargs="+")
    x.add_argument("--done", action="store_true", help="also clear the done record (rerun a finished task)")
    x = add("hold", cmd_hold, "hold tasks so no worker claims them (or --release)")
    x.add_argument("names", nargs="+")
    x.add_argument("--tag", help="hold tag (default 'manual'; --release without --tag removes all holds)")
    x.add_argument("--release", action="store_true")

    t = sp.add_parser("task", help="run one farm task outside the fleet (e.g. multi-GPU)")
    tsp = t.add_subparsers(dest="taskcmd", required=True)
    x = tsp.add_parser("exec", help="claim and run one task in the current allocation")
    x.add_argument("name")
    x.add_argument("--respect-holds", action="store_true")
    x.set_defaults(fn=cmd_task_exec, needs_site=True)
    x = tsp.add_parser("submit", help="hold a task and run it as its own kept-alive job")
    x.add_argument("name")
    x.add_argument("--gpus", type=int, default=1)
    x.add_argument("--time")
    x.add_argument("--extra", action="append", default=[], help="extra scheduler directive")
    x.add_argument("--hold-tag", default="exec")
    x.add_argument("--replace", action="store_true")
    x.set_defaults(fn=cmd_task_submit, needs_site=True)

    x = add("worker", cmd_worker, "pilot worker: hold this allocation's GPU(s) and run queue tasks")
    x.add_argument("--exit-margin", type=float)
    x.add_argument("--walltime", help="assumed allocation length when the scheduler does not say")
    x.add_argument("--idle-poll", type=float)
    x.add_argument("--require", action="append", default=[], help="hold the card until this path exists")
    x.add_argument("--no-gpu-check", action="store_true")
    x.add_argument("--max-tasks", type=int, default=0)
    x.add_argument("--idle-exit-minutes", type=float)

    x = add("claim", cmd_claim, "one auto-claim pass: submit workers up to the GPU target (+ standby)")
    x.add_argument("--dry-run", action="store_true")
    x.add_argument("--loop", action="store_true", help="run as the claim daemon in the foreground")
    x.add_argument("--json", action="store_true")

    x = add("control", cmd_control, "change fleet controls live (target, standby, pause, drain, preempt)")
    x.add_argument("--target", type=int, help="GPUs the fleet should hold")
    x.add_argument("--standby", type=int, help="pending successor workers")
    x.add_argument("--policy", choices=["hold", "match-work", "default"])
    x.add_argument("--max-per-round", type=int)
    x.add_argument("--pause", action="store_true")
    x.add_argument("--resume", action="store_true")
    x.add_argument("--preempt", action="append", default=[], metavar="TASK")
    x.add_argument("--unpreempt", action="append", default=[], metavar="TASK")
    x.add_argument("--drain", action="append", default=[], metavar="WORKER_ID")
    x.add_argument("--undrain", action="append", default=[], metavar="WORKER_ID")
    x.add_argument("--note")
    x.add_argument("--show", action="store_true")

    j = sp.add_parser("job", help="kept-alive jobs: registered, resubmitted when killed")
    jsp = j.add_subparsers(dest="jobcmd", required=True)
    x = jsp.add_parser("add", help="register a job (command after --)")
    x.add_argument("name", nargs="?")
    x.add_argument("--cmd")
    x.add_argument("--spec", help="JSON spec file or - for stdin")
    x.add_argument("--gpus", type=int)
    x.add_argument("--time", help="finite time limit per submission, e.g. 14:00:00")
    x.add_argument("--workdir")
    x.add_argument("--env", action="append", default=[], metavar="K=V")
    x.add_argument("--extra", action="append", default=[], help="extra scheduler directive")
    x.add_argument("--done-when", action="append", default=[], metavar="PATH")
    x.add_argument("--resume-from", metavar="CHECKPOINT")
    x.add_argument("--fresh", action="store_true", help="may start without a checkpoint")
    x.add_argument("--fingerprint-file")
    x.add_argument("--fingerprint-line", type=int, default=1)
    x.add_argument("--expect", help="expected fingerprint line")
    x.add_argument("--sync", action="append", default=[], help="path to copy when migrating")
    x.add_argument("--verify", action="append", default=[], help="input that must be identical on the target")
    x.add_argument("--note")
    x.add_argument("--replace", action="store_true")
    x.add_argument("--submit", action="store_true", help="submit now (no debounce)")
    x.set_defaults(fn=cmd_job_add, needs_site=True)
    x = jsp.add_parser("list")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_job_list, needs_site=True)
    x = jsp.add_parser("show")
    x.add_argument("name")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_job_show, needs_site=True)
    for act in ("rm", "enable", "disable", "reset"):
        x = jsp.add_parser(act)
        x.add_argument("name")
        x.set_defaults(fn=cmd_job_simple, needs_site=True, action=act)
    x = jsp.add_parser("cancel", help="cancel a job's queued copies")
    x.add_argument("name")
    x.add_argument("--migrated-to")
    x.add_argument("--disable", action="store_true", help="also stop keepalive from resubmitting it")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_job_cancel, needs_site=True)

    k = sp.add_parser("keepalive", help="one idempotent keepalive pass")
    ksp = k.add_subparsers(dest="kacmd", required=True)
    x = ksp.add_parser("tick")
    x.add_argument("--dry-run", action="store_true")
    x.add_argument("--only", action="append", default=[])
    x.add_argument("--no-debounce", action="store_true")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_keepalive, needs_site=True)

    x = add("daemon", cmd_daemon, "run/start/stop/check the keepalive or claim loop")
    x.add_argument("action", choices=["run", "start", "stop", "check"])
    x.add_argument("kind", choices=list(daemon.KINDS))
    x.add_argument("--mode", choices=["detach", "in-job"])
    x.add_argument("--ticks", type=int, default=0, help="run: stop after N ticks (testing)")
    x.add_argument("--json", action="store_true")

    x = add("dedup", cmd_dedup, "cancel duplicate copies of registered jobs (keep the oldest)")
    x.add_argument("--any", action="store_true", help="any of our jobs, not only registered names")
    x.add_argument("--dry-run", action="store_true")

    x = add("gpus", cmd_gpus, "free GPUs on this site and how many we hold")
    x.add_argument("--json", action="store_true")
    x = add("gpu-health", cmd_gpu_health, "health of the visible cards (or --jobs: every card we hold)")
    x.add_argument("--jobs", action="store_true")
    x.add_argument("--json", action="store_true")
    x = add("orphans", cmd_orphans, "our ppid-1 processes matching the workload patterns")
    x.add_argument("--pattern", action="append", default=[])
    x.add_argument("--kill", action="store_true")
    x.add_argument("--all-nodes", action="store_true", help="every node we have a job on (srun --overlap)")
    x.add_argument("--json", action="store_true")
    x = add("stalls", cmd_stalls, "claimed tasks whose output stopped moving")
    x.add_argument("--all", action="store_true")
    x.add_argument("--json", action="store_true")
    x = add("status", cmd_status, "everything about this site")
    x.add_argument("--json", action="store_true")
    x.add_argument("--html", help="write a self-contained HTML page")
    x.add_argument("--loop", type=float, default=0, help="repeat every N seconds")
    x = add("pathinfo", cmd_pathinfo, "JSON facts about paths (used by migrate)")
    x.add_argument("paths", nargs="+")
    x.add_argument("--md5", action="store_true")
    x = add("mkdirs", cmd_mkdirs, "mkdir -p (used by migrate)")
    x.add_argument("paths", nargs="+")
    add("config", cmd_config, "print the resolved site configuration")

    x = add("watch", cmd_watch, "workstation watchdog over several sites", site=False)
    x.add_argument("--sites", help="comma-separated (default watch.sites)")
    x.add_argument("--ticks", type=int, default=0)
    x.add_argument("--interval")
    x.add_argument("--dry-run", action="store_true")
    x.add_argument("--no-migrate", action="store_true")
    x = add("migrate", cmd_migrate, "move a registered job from one site to another", site=False)
    x.add_argument("name")
    x.add_argument("--from", dest="src", required=True)
    x.add_argument("--to", dest="dst", required=True)
    x.add_argument("--dry-run", action="store_true")
    x = add("remote", cmd_remote, "run gpufarm on a site over ssh: gpufarm remote SITE -- ARGS", site=False)
    x.add_argument("target")
    x.add_argument("--timeout", type=float, default=600)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    tail: List[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, tail = argv[:i], argv[i + 1:]
    p = build_parser()
    a = p.parse_args(argv)
    a.tail = tail
    cfg = config.load(a.config)
    if getattr(a, "needs_site", True):
        site = cfg.site(a.site)
        return int(a.fn(site, a) or 0)
    return int(a.fn(cfg, a) or 0)
