"""Output-bit pruning: low bits of the relaxed bus of a 4-LUT mapped Cone forced to 0."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from pyosys import libyosys as ys

from axfpga.alu_splitter import AluSplitter
from axfpga.cone_interface import parse_cone_interface

logger = logging.getLogger("axfpga.explore")

PRUNE_BITS = (1, 2, 3, 4, 6, 8)
_LUT_ASSIGN = re.compile(r"assign\s+([A-Za-z0-9_\[\]\\]+)\s*=\s*(\d+)'h([0-9a-fA-F]+)\s*>>\s*\{([^}]+)\};")
_LUT_CELL = re.compile(r"\\?\$lut\s*#\(\s*\.LUT\((\d+)'b([01]+)\),\s*\.WIDTH\((\d+)\)\s*\)\s*(\S+)\s*\((.*?)\);", re.DOTALL)


def map_luts(cone_src: Path, top: str, out: Path, cut_size: int = 4) -> Path:
    """The Cone mapped to K-LUTs, wide arithmetic chains kept exact on 4-bit boundaries."""
    design = ys.Design()
    ys.run_pass(f"read_verilog -sv {cone_src}; hierarchy -check -top {top};", design)
    AluSplitter(min_width=8, approx_nibble_bits=4).protect_and_split(design, top_module_name=top, as_blackbox=True)
    ys.run_pass(f"proc; opt_clean; techmap; opt; abc -lut {cut_size}; clean", design)
    AluSplitter.unblackbox_exact_modules(design)
    ys.run_pass(f"write_verilog -noattr {out}", design)
    AluSplitter.fixup_verilog_file(out)
    return out


def out_prune_candidates(cone_v: Path, meta_json: Optional[Path], work_dir: Path,
                         exact_cone_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """One candidate per pruned bit count, each a Verilog file of the mapped Cone."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    iface = parse_cone_interface(cone_v, meta_json)
    rel_out = iface.get("relaxed_output")
    if not rel_out:
        return []
    src = Path(exact_cone_path) if exact_cone_path and Path(exact_cone_path).exists() else Path(cone_v)
    mapped = map_luts(src, iface["module_name"], work_dir / "exact_lut_cone.v")
    if not mapped.exists():
        logger.warning("K-LUT mapping failed for %s", src)
        return []
    content = mapped.read_text(encoding="utf-8")
    if not (_LUT_ASSIGN.search(content) or _LUT_CELL.search(content)):
        return []
    target = f"{rel_out} " if rel_out.startswith("\\") and not rel_out.endswith(" ") else rel_out
    cands: List[Dict[str, Any]] = []
    for k in PRUNE_BITS:
        text, replaced = content, 0
        for b in range(k):
            pat = rf"assign\s+{re.escape(rel_out)}\s*\[{b}\]\s*=[^;]+;"
            if re.search(pat, text):
                text = re.sub(pat, lambda _, b=b: f"assign {target}[{b}] = 1'b0;", text)
                replaced += 1
        if replaced:
            p = work_dir / f"out_prune_{k}b.v"
            p.write_text(text, encoding="utf-8")
            cands.append({"name": f"out_prune_{k}b", "path": p, "family": "out_prune", "distance": k,
                          "replaced_luts": replaced})
    return cands
