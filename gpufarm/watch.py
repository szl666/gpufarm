"""Workstation side: watch several sites, restart their daemons, migrate jobs.

Runs where every site is reachable by ssh (usually the workstation -- sites
often cannot reach each other).  Each pass, per site:

1. keepalive (and optionally claim) daemon dead?  -> start it again;
2. a registered job PENDING longer than ``pending_limit`` and one of the
   site's ``fallback`` sites has enough free GPUs -> migrate it there;
3. report registered jobs that are neither done, queued, nor accounted for.

Everything on a site is done by invoking gpufarm there over ssh, so the remote
side applies its own locks and guards; the watchdog only decides.  Pending
time is computed ON the site (the controller prints local time; computing an
age in another time zone gave negative numbers).

Migration (``migrate``) refuses unless every ``migrate.verify`` file is
byte-identical (md5) on both sites -- a rebuilt input (e.g. a regenerated
cache) can differ in ways that silently change a resumed run -- then cancels
the source copy AND marks it migrated before copying anything (two hosts
writing one run is how a run gets corrupted, and the source keepalive would
otherwise bring it straight back), copies ``migrate.sync`` paths through the
workstation, registers the same spec on the target, and ticks it there.  The
spec's ``{placeholders}`` are expanded with each site's own vars, so one spec
names the right paths on both machines.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .util import as_list, log, parse_duration, shell_join


class RemoteError(RuntimeError):
    pass


class Remote:
    def __init__(self, site) -> None:
        self.site = site

    def _argv(self, shell_cmd: str) -> List[str]:
        if not self.site.is_remote:
            return ["bash", "-c", shell_cmd]
        return ["ssh", *self.site["ssh_opts"], self.site["ssh"], "--", shell_cmd]

    def sh(self, shell_cmd: str, *, input: Optional[str] = None, timeout: float = 180
           ) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(self._argv(shell_cmd), capture_output=True, text=True,
                                  input=input, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise RemoteError(f"{self.site.name}: timeout after {timeout:.0f}s") from e
        except OSError as e:
            raise RemoteError(f"{self.site.name}: {e}") from e

    def gpufarm(self, args: List[str], **kw) -> subprocess.CompletedProcess:
        if self.site.is_remote:
            cmd = f"{self.site.remote_prefix()} {shell_join(args)}"
        else:
            cmd = shell_join(self.site.self_argv() + list(args))
        return self.sh(cmd, **kw)

    def json(self, args: List[str], **kw) -> Any:
        r = self.gpufarm(args, **kw)
        if r.returncode == 255 and self.site.is_remote:
            raise RemoteError(f"{self.site.name}: ssh failed: {r.stderr.strip()[:200]}")
        out = r.stdout.strip()
        if not out:
            raise RemoteError(f"{self.site.name}: gpufarm {' '.join(args)} printed nothing "
                              f"(rc {r.returncode}): {r.stderr.strip()[:300]}")
        try:
            return json.loads(out.splitlines()[-1])
        except ValueError as e:
            raise RemoteError(f"{self.site.name}: not JSON: {out[-300:]}") from e

    def rsync_spec(self, path: str) -> str:
        """rsync address of ``path`` on this site.  A leading ``~/`` becomes a
        path relative to the remote home: newer rsync quotes remote arguments
        and would otherwise look for a directory literally named ``~``."""

        p = path[2:] if path.startswith("~/") else path
        return f"{self.site['ssh']}:{p}" if self.site.is_remote else str(Path(path).expanduser())

    def rsync_e(self) -> List[str]:
        return ["-e", shell_join(["ssh", *self.site["ssh_opts"]])] if self.site.is_remote else []


def migrate(cfg, name: str, src_name: str, dst_name: str, *, dry_run: bool = False) -> bool:
    src_site, dst_site = cfg.sites[src_name], cfg.sites[dst_name]
    src, dst = Remote(src_site), Remote(dst_site)
    row = src.json(["job", "show", name, "--json"])
    spec = row.get("spec") or {}
    mig = spec.get("migrate") or {}
    if not as_list(mig.get("sync")):
        log(f"[migrate] {name}: spec has no migrate.sync; refusing")
        return False
    gpus = int(spec.get("gpus", 1))
    from .jobs import jv

    v = jv(spec)

    # 1. identical inputs on both sides
    for raw in as_list(mig.get("verify")):
        a = src.json(["pathinfo", "--md5", src_site.expand(raw, **v)])
        b = dst.json(["pathinfo", "--md5", dst_site.expand(raw, **v)])
        (ia,), (ib,) = a.values(), b.values()
        log(f"[migrate] verify {raw}: {src_name}={ia.get('md5')} {dst_name}={ib.get('md5')}")
        if not ia.get("md5") or ia.get("md5") != ib.get("md5"):
            log(f"[migrate] {name}: ABORT -- {raw} is missing or differs on {dst_name}; a resume "
                f"there would read different inputs")
            return False

    # 2. capacity on the target
    g = dst.json(["gpus", "--json"])
    if (g.get("free") or 0) < gpus:
        log(f"[migrate] {name}: ABORT -- {dst_name} has {g.get('free')} free GPU(s), need {gpus}")
        return False
    if dry_run:
        log(f"[migrate] {name}: dry-run, checks passed ({src_name} -> {dst_name})")
        return True

    # 3. stop the source copy and stop its keepalive from bringing it back
    r = src.json(["job", "cancel", name, "--migrated-to", dst_name, "--json"])
    log(f"[migrate] {name}: cancelled on {src_name}: {r.get('cancelled')}")
    time.sleep(5)
    row = src.json(["job", "show", name, "--json"])
    if row.get("queue"):
        log(f"[migrate] {name}: ABORT -- still queued on {src_name}: {row['queue']}")
        return False

    # 4. copy run state through this machine
    tmp = Path(tempfile.mkdtemp(prefix=f"gpufarm-mig-{name}-"))
    try:
        for i, raw in enumerate(as_list(mig.get("sync"))):
            sp, dp = src_site.expand(raw, **v), dst_site.expand(raw, **v)
            info = next(iter(src.json(["pathinfo", sp]).values()))
            if not info.get("exists"):
                log(f"[migrate] {name}: {sp} does not exist on {src_name}; skipping")
                continue
            stage = tmp / str(i)
            stage.mkdir()
            trail = "/" if info.get("is_dir") else ""
            cmd1 = ["rsync", "-a", *src.rsync_e(), src.rsync_spec(sp) + trail, str(stage) + "/"]
            r1 = subprocess.run(cmd1, capture_output=True, text=True)
            if r1.returncode != 0:
                log(f"[migrate] {name}: rsync from {src_name} failed: {r1.stderr.strip()[:300]}")
                return False
            parent = dp.rstrip("/").rsplit("/", 1)[0] if info.get("is_dir") else dp.rsplit("/", 1)[0]
            dst.gpufarm(["mkdirs", dp if info.get("is_dir") else parent])
            srcp = str(stage) + "/" if info.get("is_dir") else str(stage / Path(sp).name)
            cmd2 = ["rsync", "-a", *dst.rsync_e(), srcp, dst.rsync_spec(dp) + trail]
            r2 = subprocess.run(cmd2, capture_output=True, text=True)
            if r2.returncode != 0:
                log(f"[migrate] {name}: rsync to {dst_name} failed: {r2.stderr.strip()[:300]}")
                return False
            log(f"[migrate] {name}: copied {raw}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 5. register and launch on the target
    spec = {k: v for k, v in spec.items()}
    spec["note"] = (spec.get("note", "") + f" [migrated from {src_name} {time.strftime('%F %T')}]").strip()
    r = dst.gpufarm(["job", "add", "--spec", "-", "--replace"], input=json.dumps(spec))
    if r.returncode != 0:
        log(f"[migrate] {name}: registering on {dst_name} failed: {r.stderr.strip()[:300]}")
        return False
    dst.gpufarm(["job", "reset", name])
    r = dst.gpufarm(["keepalive", "tick", "--only", name, "--no-debounce"])
    log(f"[migrate] {name}: {src_name} -> {dst_name} done\n{r.stdout.strip()[-500:]}")
    return True


def watch(cfg, *, sites: Optional[List[str]] = None, ticks: int = 0, interval: Optional[float] = None,
          dry_run: bool = False, migrate_enabled: bool = True) -> int:
    w = cfg.watch
    sites = sites or list(w.get("sites") or [s for s, x in cfg.sites.items() if x.is_remote])
    interval = interval or float(parse_duration(w.get("interval")) or 600)
    limit = float(parse_duration(w.get("pending_limit")) or 5400)
    fallback: Dict[str, List[str]] = w.get("fallback") or {}
    kinds = as_list(w.get("daemons") or ["keepalive"])
    fails: Dict[str, int] = {}
    n = 0
    while True:
        n += 1
        log(f"===== watch tick {n}{'/' + str(ticks) if ticks else ''}")
        for name in sites:
            site = cfg.sites[name]
            r = Remote(site)
            f = fails.get(name, 0)
            if f >= int(w.get("failure_backoff", 3)) and n % 3:
                log(f"  {name}: unreachable {f} times in a row, backing off this tick")
                continue
            try:
                for kind in kinds:
                    st = r.json(["daemon", "check", kind, "--json"])
                    if st.get("alive"):
                        log(f"  {name}: {kind} alive ({st.get('host')}:{st.get('pid')}, "
                            f"{(st.get('age_s') or 0):.0f}s)")
                    else:
                        log(f"  {name}: {kind} DOWN ({st.get('reason', 'stale heartbeat')}) -> starting")
                        if not dry_run:
                            r.gpufarm(["daemon", "start", kind])
                rows = r.json(["job", "list", "--json"])
                fails[name] = 0
            except RemoteError as e:
                fails[name] = f + 1
                log(f"  {name}: unreachable ({e})")
                continue
            for row in rows:
                if row.get("done") or not row.get("enabled", True) or row.get("migrated_to"):
                    continue
                q = row.get("queue") or []
                if not q:
                    log(f"  {name}: {row['name']} not queued -- {row.get('last_message') or '?'}")
                    continue
                j = q[0]
                ps = j.get("pending_seconds")
                if j.get("state") != "PD" or ps is None or j.get("held"):
                    continue
                log(f"  {name}: {row['name']} PENDING {ps/60:.0f} min ({j.get('reason')})")
                if ps <= limit or not migrate_enabled or not row.get("migratable"):
                    continue
                for tgt in fallback.get(name, []):
                    try:
                        free = Remote(cfg.sites[tgt]).json(["gpus", "--json"]).get("free") or 0
                    except RemoteError as e:
                        log(f"    fallback {tgt} unreachable: {e}")
                        continue
                    if free < int(row.get("gpus", 1)):
                        log(f"    would migrate to {tgt}, but it has {free} free GPU(s)")
                        continue
                    log(f"    -> migrating {row['name']} {name} -> {tgt}")
                    try:
                        if migrate(cfg, row["name"], name, tgt, dry_run=dry_run):
                            break
                    except RemoteError as e:
                        log(f"    migration failed: {e}")
        if ticks and n >= ticks:
            break
        time.sleep(interval)
    return 0
