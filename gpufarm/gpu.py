"""GPU health, as seen from inside an allocation.

The fault signature that mattered in practice: the card still lists its name
and memory, but ``utilization.gpu`` reads ``[N/A]`` and ``power.draw`` reads
``ERR!``, the process on it spins at 100 % CPU and writes nothing for hours,
and its worker's heartbeat stays fresh -- so nothing times the task out.
Asking nvidia-smi for plain integers is the cheapest honest health question and
needs no Python environment.

A single bad reading is ambiguous (some drivers do not support some queries),
so :func:`sweep` compares a card with its siblings on the same node; one card
reading ``[N/A]`` while its neighbours report watts and clocks is evidence.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .util import run

FIELDS = ["index", "uuid", "pci.bus_id", "utilization.gpu", "memory.total", "memory.used",
          "power.draw", "temperature.gpu", "ecc.errors.uncorrected.volatile.total"]


def visible_ids(env: Optional[Dict[str, str]] = None) -> Optional[List[str]]:
    v = (env or os.environ).get("CUDA_VISIBLE_DEVICES")
    if v is None or v.strip() == "":
        return None
    return [x.strip() for x in v.split(",") if x.strip()]


def _int(x: str) -> Optional[int]:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def query(ids: Optional[Sequence[str]] = None) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    base = ["nvidia-smi", f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits"]
    cmds = [base + ["-i", ",".join(ids)]] if ids else []
    cmds.append(base)
    last = ""
    for cmd in cmds:
        r = run(cmd, timeout=30)
        if r is None:
            return None, "nvidia-smi unavailable"
        if r.returncode != 0:
            last = f"nvidia-smi rc={r.returncode}: {(r.stderr or r.stdout).strip()[:160]}"
            continue
        rows = []
        for line in r.stdout.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) < len(FIELDS):
                p += [""] * (len(FIELDS) - len(p))
            rows.append(dict(zip(FIELDS, p)))
        return rows, ""
    return None, last


def verdict(row: Dict[str, Any]) -> str:
    if _int(row.get("utilization.gpu")) is None:
        return f"FAULT util={row.get('utilization.gpu')!r}"
    total = _int(row.get("memory.total"))
    if total is None or total <= 0:
        return f"FAULT memory.total={row.get('memory.total')!r}"
    if "ERR" in str(row.get("power.draw", "")):
        return f"FAULT power={row.get('power.draw')!r}"
    ecc = _int(row.get("ecc.errors.uncorrected.volatile.total"))
    if ecc is not None and ecc > 0:
        return f"ECC {ecc}"
    return "OK"


def healthy(ids: Optional[Sequence[str]] = None) -> Tuple[bool, str]:
    """``(ok, detail)`` for the cards this process may use."""

    ids = list(ids) if ids is not None else visible_ids()
    rows, err = query(ids)
    if rows is None:
        return False, err
    if not rows:
        return False, "nvidia-smi lists no GPU"
    if ids and len(ids) and all(i.isdigit() for i in ids) and len(rows) > len(ids):
        # -i failed and we fell back to all cards; only judge ours
        keep = [r for r in rows if r.get("index") in ids]
        rows = keep or rows
    bad = [(r.get("index"), r.get("pci.bus_id"), verdict(r)) for r in rows if verdict(r) != "OK"]
    if bad:
        return False, "; ".join(f"gpu {i} ({b}): {v}" for i, b, v in bad)
    return True, ", ".join(f"gpu {r.get('index')} {r.get('utilization.gpu')}% {r.get('memory.used')}/"
                           f"{r.get('memory.total')} MiB" for r in rows)


def sweep_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Annotate each row with its verdict plus a sibling comparison."""

    ok = [r for r in rows if verdict(r) == "OK"]
    out = []
    for r in rows:
        v = verdict(r)
        if v != "OK" and ok:
            v += f" (siblings OK: {len(ok)})"
        out.append({**r, "verdict": v})
    return out
