"""Small stdlib helpers shared by every module.

Everything here has to work on a shared NFS home with several hosts writing to
the same directories, so the two primitives are:

* atomic replace (write a temp file, ``os.replace`` it into place) -- a reader
  never sees a half-written JSON file;
* ``mkdir`` as a lock -- ``mkdir`` is atomic on NFS where ``flock`` and
  ``O_EXCL`` are not reliable.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

HOST = socket.gethostname()


# --------------------------------------------------------------------- output
def stamp(t: Optional[float] = None) -> str:
    """UTC timestamp. Always UTC: the sites live in different time zones and a
    local timestamp compared across them gives negative ages."""

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t if t is not None else time.time()))


def log(msg: str, *, file=None) -> None:
    print(f"[{stamp()}] {msg}", file=file or sys.stdout, flush=True)


def warn(msg: str) -> None:
    log(f"WARN {msg}", file=sys.stderr)


# --------------------------------------------------------------------- files
def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, indent=1, ensure_ascii=False, sort_keys=False) + "\n")


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def strip_json_comments(text: str) -> str:
    """Drop ``#`` and ``//`` comments (whole-line or trailing) outside strings."""

    out, i, n = [], 0, len(text)
    in_str = esc = False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == "#" or text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def load_commented_json(path: Path) -> Any:
    """JSON with ``#`` / ``//`` comments.  Config files need comments (why a
    limit is what it is); plain JSON has none, and tomllib is not on every
    cluster's system python."""

    return json.loads(strip_json_comments(Path(path).read_text()))


def mtime(path: Path) -> Optional[float]:
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return None


def newest_mtime(paths: Iterable[Path]) -> Optional[float]:
    best = None
    for p in paths:
        m = mtime(p)
        if m is not None and (best is None or m > best):
            best = m
    return best


# --------------------------------------------------------------------- procs
def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def proc_starttime(pid: int) -> Optional[int]:
    """Kernel start time of a pid (clock ticks since boot) -- guards against
    pid reuse when a record outlives its process."""

    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # the command name is in parentheses and may contain spaces
    rest = stat.rsplit(")", 1)[-1].split()
    try:
        return int(rest[19])
    except (IndexError, ValueError):
        return None


def run(cmd: Sequence[str], *, timeout: float = 60, input: Optional[str] = None,
        env: Optional[Dict[str, str]] = None, cwd: Optional[str] = None
        ) -> Optional[subprocess.CompletedProcess]:
    """Run a command and capture it. ``None`` when it could not run at all."""

    try:
        return subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout,
                              input=input, env=env, cwd=cwd)
    except (OSError, subprocess.TimeoutExpired):
        return None


def shell_join(argv: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(a)) for a in argv)


# --------------------------------------------------------------------- templates
_VAR = re.compile(r"(?<!\$)\{([A-Za-z_][A-Za-z0-9_]*)\}")


class TemplateError(KeyError):
    pass


def expand(template: Any, variables: Dict[str, str]) -> Any:
    """Expand ``{var}`` placeholders in a string, list or dict (recursively).

    ``${VAR}`` is left alone so shell snippets survive, ``{{`` / ``}}`` give a
    literal brace, and an unknown name is an error: a path that silently keeps
    ``{runs}`` in it points nowhere and the guard that reads it never fires.
    """

    if isinstance(template, str):
        s = template.replace("{{", "\0").replace("}}", "\1")

        def sub(m: "re.Match[str]") -> str:
            key = m.group(1)
            if key not in variables:
                raise TemplateError(f"unknown placeholder {{{key}}} in {template!r}")
            return str(variables[key])

        return _VAR.sub(sub, s).replace("\0", "{").replace("\1", "}")
    if isinstance(template, list):
        return [expand(t, variables) for t in template]
    if isinstance(template, dict):
        return {k: expand(v, variables) for k, v in template.items()}
    return template


# --------------------------------------------------------------------- lock
class LockBusy(RuntimeError):
    pass


class MkdirLock:
    """A lock directory that knows its owner.

    * acquire is ``mkdir`` (atomic on NFS);
    * the owner writes ``owner.json`` with host, pid and a random token, and
      ``touch()``-es it as a heartbeat;
    * a lock is stale when its owner is a dead pid on THIS host, or when the
      heartbeat is older than ``stale_after`` (an owner on another host cannot be
      probed, only aged out);
    * a stale lock is stolen by ``rename`` first -- only one stealer can win a
      rename -- and only then re-created;
    * ``release()`` removes the lock only if the token is still ours.  The first
      version of the shell keepalive deleted the lock in an EXIT trap without
      checking, so killing an old instance removed the new instance's lock and
      the watchdog then started a third.
    """

    def __init__(self, path: Path, *, stale_after: float = 900.0) -> None:
        self.path = Path(path)
        self.stale_after = stale_after
        self.token = uuid.uuid4().hex
        self.held = False

    # -- introspection usable without holding the lock
    def owner(self) -> Optional[dict]:
        return read_json(self.path / "owner.json")

    def age(self) -> Optional[float]:
        m = mtime(self.path / "owner.json") or mtime(self.path)
        return None if m is None else max(0.0, time.time() - m)

    def is_stale(self) -> bool:
        if not self.path.exists():
            return False
        own = self.owner() or {}
        age = self.age()
        if own.get("host") == HOST and isinstance(own.get("pid"), int):
            if not pid_alive(own["pid"]):
                return True
            st = own.get("starttime")
            if st is not None and proc_starttime(own["pid"]) not in (None, st):
                return True  # pid was reused by an unrelated process
        return age is not None and age > self.stale_after

    def acquire(self, *, steal_stale: bool = True) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.path.mkdir()
        except FileExistsError:
            if not (steal_stale and self.is_stale()):
                return False
            try:
                self.path.rename(self.path.with_name(f"{self.path.name}.dead.{int(time.time())}.{os.getpid()}"))
            except OSError:
                return False
            try:
                self.path.mkdir()
            except FileExistsError:
                return False
        self.held = True
        self.touch()
        return True

    def touch(self, **extra: Any) -> None:
        if not self.held:
            return
        try:
            atomic_write_json(self.path / "owner.json", {
                "host": HOST, "pid": os.getpid(), "starttime": proc_starttime(os.getpid()),
                "token": self.token, "since": time.time(), **extra})
        except OSError:
            pass  # an NFS hiccup must not kill the holder

    def release(self) -> None:
        if not self.held:
            return
        own = self.owner() or {}
        if own.get("token") == self.token:
            for child in self.path.glob("*"):
                try:
                    child.unlink()
                except OSError:
                    pass
            try:
                self.path.rmdir()
            except OSError:
                pass
        self.held = False

    def __enter__(self) -> "MkdirLock":
        if not self.acquire():
            own = self.owner() or {}
            raise LockBusy(f"{self.path} is held by {own.get('host')}:{own.get('pid')}")
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


def sweep_dead_locks(parent: Path, older_than: float = 7 * 86400) -> None:
    """Remove ``*.dead.*`` leftovers of stolen locks/claims after a week."""

    try:
        for p in Path(parent).glob("*.dead.*"):
            m = mtime(p)
            if m is not None and time.time() - m > older_than:
                for child in p.glob("*"):
                    try:
                        child.unlink()
                    except OSError:
                        pass
                try:
                    p.rmdir()
                except OSError:
                    pass
    except OSError:
        pass


def parse_duration(text: Any) -> Optional[float]:
    """Slurm-style duration to seconds: ``D-HH:MM:SS``, ``HH:MM:SS``, ``MM:SS``,
    ``MM``, or a number with an ``s/m/h/d`` suffix.  ``UNLIMITED``/``0``/``None``
    give ``None`` (no limit)."""

    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text) if text > 0 else None
    t = str(text).strip()
    if not t or t.upper() in ("UNLIMITED", "INFINITE", "NONE", "N/A", "0"):
        return None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smhd])", t)
    if m:
        return float(m.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
    parts = [int(p) for p in t.split(":")]
    if len(parts) == 1:
        h, mi, s = 0, parts[0], 0
    elif len(parts) == 2:
        h, mi, s = 0, parts[0], parts[1]
    else:
        h, mi, s = parts[-3], parts[-2], parts[-1]
    return float(days * 86400 + h * 3600 + mi * 60 + s)


def fmt_age(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    s = int(seconds)
    if s < 120:
        return f"{s}s"
    if s < 7200:
        return f"{s // 60}m"
    if s < 172800:
        return f"{s / 3600:.1f}h"
    return f"{s / 86400:.1f}d"


def md5sum(path: Path, chunk: int = 1 << 22) -> Optional[str]:
    import hashlib

    h = hashlib.md5()
    try:
        with open(path, "rb") as fh:
            while True:
                b = fh.read(chunk)
                if not b:
                    break
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def as_list(x: Any) -> List[Any]:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]
