"""Status, stalls, GPU health sweep and orphan sweep for one site."""

from __future__ import annotations

import html
import json
import time
from typing import Any, Dict, List, Optional

from . import control, daemon, jobs
from . import gpu as gpumod
from . import procs
from .jobs import jv
from .queue import default_ready
from .util import fmt_age, read_json, stamp


def claims(site) -> List[Dict[str, Any]]:
    q = site.queue()
    rows = []
    for name in q.claimed():
        own = q.claim_state(name) or {}
        prog = read_json(q.claim_dir(name) / "progress.json", {}) or {}
        hb = q.heartbeat_age(name)
        rows.append({"task": name, "worker": own.get("worker"), "phase": own.get("phase"),
                     "job": own.get("job"), "gpus": own.get("gpus"), "heartbeat_age_s": hb,
                     "heartbeat_stale": hb is not None and hb > q.heartbeat_ttl,
                     "silent_s": prog.get("silent_s"), "threshold_s": prog.get("threshold_s"),
                     "cadence_s": prog.get("cadence_s"), "stalled": bool(prog.get("stalled")),
                     "attempts": q.attempts(name)})
    return rows


def collect(site) -> Dict[str, Any]:
    q = site.queue()
    ready = (lambda s: default_ready(s, lambda t: site.expand(t, **jv(s))))
    out: Dict[str, Any] = {"site": site.name, "scheduler": site.scheduler, "at": time.time(),
                           "at_utc": stamp(), "queue": q.summary(ready), "control": control.read(site.queue_dir),
                           "claims": claims(site)}
    be = site.backend()
    try:
        mine = be.list_mine()
        out["jobs"] = mine
        prefix = site["fleet"]["worker_prefix"]
        out["jobs_summary"] = {
            "running": sum(1 for j in mine if j["state"] == "R"),
            "pending": sum(1 for j in mine if j["state"] == "PD"),
            "gpus_running": sum(j["gpus"] for j in mine if j["state"] == "R"),
            "workers_running": sum(1 for j in mine if j["state"] == "R" and j["name"].startswith(prefix)),
            "workers_pending": sum(1 for j in mine if j["state"] == "PD" and j["name"].startswith(prefix)),
        }
    except Exception as e:  # noqa: BLE001
        out["jobs_error"] = str(e)
    try:
        out["free_gpus"] = be.free_gpus()
    except Exception:  # noqa: BLE001
        out["free_gpus"] = None
    keys = ("name", "enabled", "done", "migrated_to", "last_result", "last_message", "checkpoint_age_s")
    out["registry"] = [{**{k: r[k] for k in keys}, "queue": [[j["id"], j["state"]] for j in r["queue"]]}
                       for r in jobs.listing(site, be)]
    out["daemons"] = {k: daemon.check(site, k) for k in daemon.KINDS}
    return out


def render_text(s: Dict[str, Any]) -> str:
    L = []
    qs = s["queue"]
    L.append(f"site {s['site']} ({s['scheduler']})  {s['at_utc']}")
    L.append(f"queue: total {qs['total']}  done {qs['done']}  running {qs['running']}  pending {qs['pending']}"
             f"  claimable {qs.get('claimable', '?')}  held {qs['held']}  waiting-deps {qs['waiting_deps']}"
             f"  failed {qs['failed']}")
    c = s["control"]
    L.append(f"control: target {c['target_gpus']} GPU  standby {c['standby']}  paused {c['paused']}"
             f"  policy {c.get('idle_policy') or '(site default)'}"
             + (f"  drain {c['drain_workers']}" if c["drain_workers"] else "")
             + (f"  preempt {c['preempt_tasks']}" if c["preempt_tasks"] else ""))
    if "jobs_summary" in s:
        js = s["jobs_summary"]
        L.append(f"jobs: {js['running']} running ({js['gpus_running']} GPU, {js['workers_running']} workers)"
                 f"  {js['pending']} pending ({js['workers_pending']} workers)  free GPUs on site: "
                 f"{s.get('free_gpus') if s.get('free_gpus') is not None else '?'}")
    elif "jobs_error" in s:
        L.append(f"jobs: ERROR {s['jobs_error']}")
    for k, d in s["daemons"].items():
        L.append(f"daemon {k}: {'alive' if d['alive'] else 'DOWN'}"
                 + (f" {d.get('host')}:{d.get('pid')} heartbeat {fmt_age(d.get('age_s'))}" if d.get("host") else ""))
    if s["claims"]:
        L.append("claims:")
        for r in s["claims"]:
            flag = " STALLED" if r["stalled"] else (" HEARTBEAT-STALE" if r["heartbeat_stale"] else "")
            L.append(f"  {r['task']:<44} {str(r['phase']):<9} silent {fmt_age(r['silent_s']):>6}"
                     f" / {fmt_age(r['threshold_s']):>6}  {r['worker']}{flag}")
    if s["registry"]:
        L.append("keepalive jobs:")
        for r in s["registry"]:
            q = ",".join(f"{a}:{b}" for a, b in r["queue"]) or "-"
            msg = (r.get("last_message") or "").splitlines()[0][:90]
            L.append(f"  {r['name']:<30} {'done' if r['done'] else q:<16} ckpt {fmt_age(r['checkpoint_age_s']):>6}  {msg}")
    return "\n".join(L)


def render_html(s: Dict[str, Any], refresh: int = 120, stale_after: int = 360) -> str:
    """Self-contained page.  The render time is embedded and compared with the
    BROWSER's clock: a page whose writer has died keeps reloading the same file
    and every age printed in it stays frozen, so the only honest staleness
    signal is one computed outside the component that can die."""

    body = html.escape(render_text(s))
    return f"""<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="{refresh}"><title>gpufarm {html.escape(s['site'])}</title>
<style>
:root{{--bg:#fff;--fg:#111;--bad:#b00020}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111;--fg:#eee;--bad:#ff6b6b}}}}
body{{background:var(--bg);color:var(--fg);font:13px/1.45 ui-monospace,monospace;margin:16px}}
#stale{{display:none;background:var(--bad);color:#fff;padding:8px 12px;margin-bottom:12px}}
pre{{white-space:pre-wrap}}
</style></head><body>
<div id="stale"></div>
<pre id="main">{body}</pre>
<script>
var made={int(s['at'])}*1000, lim={stale_after}*1000;
function chk(){{var age=Date.now()-made; if(age>lim){{var b=document.getElementById('stale');
b.style.display='block'; b.textContent='STALE: this page was written '+Math.round(age/60000)+
' min ago -- the writer is not running. Restart: gpufarm status --html <file> --loop';
document.getElementById('main').style.opacity=.45;}}}}
chk(); setInterval(chk,30000);
</script></body></html>
"""


# --------------------------------------------------------------------- ops
def gpu_health_local() -> List[Dict[str, Any]]:
    rows, err = gpumod.query(None)
    if rows is None:
        return [{"verdict": f"UNREACHABLE {err}"}]
    return gpumod.sweep_rows(rows)


def gpu_health_jobs(site) -> List[Dict[str, Any]]:
    """Health of every card we hold, read from inside each allocation (on a
    shared node a job only sees its own card -- unless the node leaks one, in
    which case every job on it sees the bad card too, which is itself the
    tell)."""

    be = site.backend()
    out = []
    for j in be.list_mine():
        if j["state"] != "R" or j["gpus"] <= 0:
            continue
        r = be.run_in_job(j["id"], ["nvidia-smi", f"--query-gpu={','.join(gpumod.FIELDS)}",
                                    "--format=csv,noheader,nounits"], timeout=30)
        if r is None or r.returncode != 0:
            out.append({"job": j["id"], "name": j["name"], "node": j["node"], "verdict": "UNREACHABLE"})
            continue
        for line in r.stdout.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            row = dict(zip(gpumod.FIELDS, p))
            out.append({"job": j["id"], "name": j["name"], "node": j["node"], **row,
                        "verdict": gpumod.verdict(row)})
    return out


def orphans_local(site, patterns: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    pats = patterns or list(site["orphans"].get("patterns") or [])
    excl = set()
    if site.scheduler == "local":
        excl = site.backend().live_sessions()
    return procs.scan(pats, exclude_sessions=excl)


def dumps(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, default=str)
