"""Candidate menus for the RTL-level operators (axfpga.operators.core)."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger("axfpga.operators")

UNIFORM_KS = (1, 2, 3, 4, 5, 6, 8, 10, 12)
SINGLE_KS = (2, 4, 8)
OUT_KS = (1, 2, 3, 4, 5, 6, 8)
STEP_KS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)      # the depths a greedy step moves through
MAX_SITES = 16                                   # sites per design that take part (largest first)
SINGLE_SITES = 6                                 # sites that get single-site candidates


def run_operators(cone: Path, module: str, out_wire: Optional[str], genomes: Dict[str, Dict[str, Any]],
                  out_dir: Path, want_sites: bool = False, timeout: int = 900) -> Dict[str, Any]:
    """Apply genomes to the cone in a subprocess (see axfpga.operators.core). Returns the batch result."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = {"cone": str(cone), "module": module, "out_wire": out_wire, "list_sites": want_sites,
            "genomes": genomes, "out_dir": str(out_dir)}
    sp, rp = out_dir / "ops_spec.json", out_dir / "ops_result.json"
    sp.write_text(json.dumps(spec))
    rp.unlink(missing_ok=True)
    proc = subprocess.run([sys.executable, "-m", "axfpga.operators.core", str(sp), str(rp)],
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not rp.exists():
        raise RuntimeError(f"operator batch failed (rc {proc.returncode}): {proc.stderr[-400:]}")
    return json.loads(rp.read_text())


def ranked_sites(sites: Sequence[Dict[str, Any]], max_sites: int = MAX_SITES) -> List[Dict[str, Any]]:
    """Arithmetic sites that can be truncated, heaviest first (ties by id), at most ``max_sites``."""
    arith = [s for s in sites if s["kind"] != "out" and s["max_k"] >= 1]
    arith.sort(key=lambda s: (-s["weight"], s["id"]))
    return arith[:max_sites]


def build_menu(sites: Sequence[Dict[str, Any]], max_sites: int = MAX_SITES, comps: Sequence[str] = ("zero", "mid", "max"),
               stacking: bool = True) -> Dict[str, Dict[str, Any]]:
    """Name -> genome of the first candidate menu. Without ``stacking`` only single-gene candidates are offered."""
    top = ranked_sites(sites, max_sites)
    out = next((s for s in sites if s["kind"] == "out"), None)
    arith_comps = [c for c in ("zero", "mid") if c in comps]
    menu: Dict[str, Dict[str, Any]] = {}
    if stacking:
        for comp in arith_comps:
            for k in UNIFORM_KS:
                g = {s["id"]: {"k": min(k, s["max_k"]), "comp": comp} for s in top}
                if g:
                    menu[f"trunc_all_k{k}_{comp}"] = g
    for r, s in enumerate(top[:SINGLE_SITES]):
        for k in SINGLE_KS:
            if k <= s["max_k"]:
                for comp in arith_comps:
                    menu[f"trunc_s{r}_k{k}_{comp}"] = {s["id"]: {"k": k, "comp": comp}}
    if out is not None:
        for k in OUT_KS:
            if k <= out["max_k"]:
                for comp in comps:
                    menu[f"out_k{k}_{comp}"] = {out["id"]: {"k": k, "comp": comp}}
    return menu


def next_k(k: int, cap: int) -> Optional[int]:
    """The next depth above ``k`` in STEP_KS, limited by ``cap`` (the last step is the cap itself)."""
    for s in STEP_KS:
        if s > k:
            return min(s, cap) if min(s, cap) > k else None
    return cap if cap > k else None


def neighbours(genome: Dict[str, Dict[str, Any]], sites: Sequence[Dict[str, Any]],
               comps: Sequence[str] = ("zero", "mid", "max")) -> Dict[str, Dict[str, Any]]:
    """Genomes one greedy step away: one gene deepened, or one new gene at the smallest step."""
    out: Dict[str, Dict[str, Any]] = {}
    for s in list(ranked_sites(sites)) + [s for s in sites if s["kind"] == "out"]:
        cur = genome.get(s["id"])
        offered = [c for c in comps if c in (("zero", "mid") if s["kind"] != "out" else ("zero", "mid", "max"))]
        comps_here = [cur["comp"]] if cur else offered
        k = next_k(cur["k"] if cur else 0, s["max_k"])
        if k is None:
            continue
        for comp in comps_here:
            g = {sid: dict(gene) for sid, gene in genome.items()}
            g[s["id"]] = {"k": k, "comp": comp}
            out[f"{s['id']}|k{k}|{comp}"] = g
    return out
