"""Exact msb stage: trim the Cone-wire MSBs that are never set in one simulation of the exact design."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

from axfpga.explore.ops import TIE_SEP


def members(site: Dict[str, Any]) -> List[str]:
    """Wire names of a wire site (every member of a tied site)."""
    ids = site.get("members") or site["id"].split(TIE_SEP)
    return [m.split("@", 1)[1] for m in ids]


def msb_sites(sites: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Wire sites that take the msb operator."""
    return [s for s in sites if s.get("kind") == "wire" and "msb" in (s.get("ops") or [])]


def or_values(rows: List[Mapping[str, int]], keys: Mapping[str, str], skip: int = 0) -> Dict[str, int]:
    """Bitwise OR of every value of each point (point -> row key) after the first skip rows."""
    out = {p: 0 for p in keys}
    for r in rows[skip:]:
        for p, k in keys.items():
            out[p] |= int(r.get(k, 0))
    return out


def trim_depths(sites: Iterable[Dict[str, Any]], ors: Mapping[str, int]) -> Dict[str, int]:
    """Site id -> msb depth: the leading bits never set in any member wire; sites with an unseen member are left."""
    out: Dict[str, int] = {}
    for s in sites:
        names = members(s)
        if any(n not in ors for n in names):
            continue
        width = int(s["y_width"])
        seen = 0
        for n in names:
            seen |= ors[n]
        k = min(width - seen.bit_length(), width - 1)
        if k > 0:
            out[s["id"]] = k
    return out


def give_back(depths: Mapping[str, int], sites: Iterable[Dict[str, Any]],
              ors: Mapping[str, int]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Depths no deeper than another stream's values allow; also the bits given back per site."""
    by_id = {s["id"]: s for s in sites}
    new, given = {}, {}
    for sid, k in depths.items():
        s = by_id[sid]
        width, seen = int(s["y_width"]), 0
        for n in members(s):
            seen |= ors.get(n, 0)
        k2 = max(0, min(k, width - seen.bit_length()))
        if k2 < k:
            given[sid] = k - k2
        if k2 > 0:
            new[sid] = k2
    return new, given


def genome(depths: Mapping[str, int]) -> Dict[str, Dict[str, Any]]:
    return {sid: {"op": "msb", "k": int(k), "comp": "zero"} for sid, k in depths.items()}


def apply_to_cone(cone_v: Path, module: str, g: Dict[str, Dict[str, Any]], out_dir: Path, name: str = "msb") -> Path:
    """The Cone with a genome applied (written by the ops batch in its own process)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sp, rp = out_dir / f"{name}_spec.json", out_dir / f"{name}_res.json"
    sp.write_text(json.dumps({"cone": str(cone_v), "module": module, "out_wire": None, "genomes": {name: g},
                              "out_dir": str(out_dir)}))
    proc = subprocess.run([sys.executable, "-m", "axfpga.explore.ops", str(sp), str(rp)], capture_output=True, text=True,
                          timeout=1800)
    if proc.returncode != 0 or not rp.exists():
        raise RuntimeError(f"msb trimming failed: {proc.stderr[-400:]}")
    res = json.loads(rp.read_text())
    if name not in res["written"]:
        raise RuntimeError(f"msb trimming failed: {res['errors'].get(name)}")
    return Path(res["written"][name])
