"""pyALS Approximate Logic Synthesis Bridge for AxFPGA."""

from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from pyosys import libyosys as ys

from axfpga.pyals_ext import FpgaCatalogCache

from axfpga.cone_interface import parse_cone_interface

logger = logging.getLogger("axfpga.pyals_bridge")

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent / "lut_catalog.db"
if not DEFAULT_CATALOG_PATH.exists():
    ALT_PATH = Path(__file__).resolve().parent.parent / "pyALS-lut-catalog" / "lut_catalog.db"
    if ALT_PATH.exists():
        DEFAULT_CATALOG_PATH = ALT_PATH


def _splice(content: str, edits: List[tuple]) -> str:
    """Apply (start, end, text) edits, in increasing start order, in one pass."""
    out, pos = [], 0
    for start, end, text in edits:
        out.append(content[pos:start])
        out.append(text)
        pos = end
    out.append(content[pos:])
    return "".join(out)


class PyAlsBridge:
    """Bridge coordinating pyALS and pyALSlib approximate logic synthesis for AxFPGA."""

    def __init__(
        self,
        cone_verilog_path: str | Path,
        meta_json_path: Optional[str | Path] = None,
        work_dir: Optional[str | Path] = None,
        catalog_db_path: Optional[str | Path] = None,
        cut_size: int = 4,
    ):
        self.cone_vlog = Path(cone_verilog_path).resolve()
        self.meta_json = Path(meta_json_path).resolve() if meta_json_path else None
        self.work_dir = Path(work_dir).resolve() if work_dir else Path(tempfile.mkdtemp(prefix="pyals_"))
        self.work_dir.mkdir(parents=True, exist_ok=True)

        if catalog_db_path and Path(catalog_db_path).exists():
            self.catalog_db = Path(catalog_db_path).resolve()
        else:
            self.catalog_db = DEFAULT_CATALOG_PATH

        self.cut_size = cut_size
        self.cache = FpgaCatalogCache(str(self.catalog_db))
        self._memo: Dict[tuple, Any] = {}

    def _input_drop(self, spec: str, dist: int) -> List[Dict[str, Any]]:
        key = ("drop", spec, dist)
        if key not in self._memo:
            self._memo[key] = self.cache.get_input_dropping_approx_luts(spec, max_dist=dist)
        return self._memo[key]

    def _lut_at_dist(self, spec: str, dist: int):
        key = ("dist", spec, dist)
        if key not in self._memo:
            self._memo[key] = self.cache.get_lut_at_dist(spec, dist)
        return self._memo[key]

    def generate_catalog_candidates(self, bound: float, exact_cone_path: Optional[str | Path] = None) -> List[Dict[str, Any]]:
        """Map cone to 4-LUT network and generate approximate candidate netlists from lut_catalog.db."""
        iface = parse_cone_interface(self.cone_vlog, self.meta_json)
        top_name = iface["module_name"]
        candidates: List[Dict[str, Any]] = []
        cone_src = Path(exact_cone_path) if exact_cone_path and Path(exact_cone_path).exists() else self.cone_vlog
        from axfpga.alu_splitter import AluSplitter
        design = ys.Design()
        lut_netlist = self.work_dir / "exact_lut_cone.v"
        
        ys.run_pass(f"read_verilog -sv {cone_src}; hierarchy -check -top {top_name};", design)
        splitter = AluSplitter(min_width=8, approx_nibble_bits=4)
        split_count = splitter.protect_and_split(design, top_module_name=top_name, as_blackbox=True)
        if split_count > 0:
            logger.info("pyALS protected %d wide arithmetic chains on 4-bit nibble boundaries in %s", split_count, top_name)

        ys.run_pass(f"proc; opt_clean; techmap; opt; abc -lut {self.cut_size}; clean", design)
        AluSplitter.unblackbox_exact_modules(design)
        ys.run_pass(f"write_verilog -noattr {lut_netlist}", design)
        AluSplitter.fixup_verilog_file(lut_netlist)

        if not lut_netlist.exists():
            logger.warning("Yosys K-LUT mapping failed for pyALS cone: %s", lut_netlist)
            return candidates

        content = lut_netlist.read_text(encoding="utf-8")

        lut_assign_pat = re.compile(
            r"assign\s+([A-Za-z0-9_\[\]\\]+)\s*=\s*(\d+)'h([0-9a-fA-F]+)\s*>>\s*\{([^}]+)\};"
        )
        lut_cell_pat = re.compile(
            r"\\?\$lut\s*#\(\s*\.LUT\((\d+)'b([01]+)\),\s*\.WIDTH\((\d+)\)\s*\)\s*(\S+)\s*\((.*?)\);",
            re.DOTALL,
        )

        assign_matches = list(lut_assign_pat.finditer(content))
        cell_matches = list(lut_cell_pat.finditer(content))
        total_luts = len(assign_matches) + len(cell_matches)
        logger.info("pyALS extracted %d LUT elements (%d assigns, %d cells) from %s",
                    total_luts, len(assign_matches), len(cell_matches), top_name)

        if total_luts == 0:
            return candidates

        for dist in [1, 2, 3, 4]:
            edits = []
            num_replaced = 0

            for match in assign_matches:
                wire_name = match.group(1)
                width_bits = int(match.group(2))
                hex_str = match.group(3)
                inputs_str = match.group(4)

                bin_spec = bin(int(hex_str, 16))[2:].zfill(width_bits)[::-1]
                input_drop_luts = self._input_drop(bin_spec, dist)
                if input_drop_luts:
                    best_cand = input_drop_luts[0]
                    synth_spec = best_cand["synth_spec"][::-1]
                    approx_hex = f"{int(synth_spec, 2):0{max(1, width_bits // 4)}x}"
                    rep_assign = f"assign {wire_name} = {width_bits}'h{approx_hex} >> {{{inputs_str}}};"
                    edits.append((match.start(), match.end(), rep_assign))
                    num_replaced += 1

            if num_replaced > 0:
                cand_v = self.work_dir / f"cand_pyals_input_drop_dist{dist}.v"
                cand_v.write_text(_splice(content, edits), encoding="utf-8")
                candidates.append({
                    "name": f"pyALS_input_drop_dist{dist}",
                    "path": cand_v,
                    "strategy": "pyals",
                    "family": "pyals_catalog",
                    "distance": dist,
                    "replaced_luts": num_replaced,
                    "input_dropping": True,
                })
                logger.info("Generated input-dropping candidate 'pyALS_input_drop_dist%d' with %d rewritten LUTs",
                            dist, num_replaced)

        # input dropping on the lowest k LUTs only
        for k in [1, 2, 3, 4]:
            if k <= len(assign_matches):
                for dist in [1, 2]:
                    edits = []
                    num_replaced = 0
                    for match in assign_matches[:k]:
                        wire_name = match.group(1)
                        width_bits = int(match.group(2))
                        hex_str = match.group(3)
                        inputs_str = match.group(4)
                        bin_spec = bin(int(hex_str, 16))[2:].zfill(width_bits)[::-1]
                        input_drop_luts = self._input_drop(bin_spec, dist)
                        if input_drop_luts:
                            best_cand = input_drop_luts[0]
                            synth_spec = best_cand["synth_spec"][::-1]
                            approx_hex = f"{int(synth_spec, 2):0{max(1, width_bits // 4)}x}"
                            rep_assign = f"assign {wire_name} = {width_bits}'h{approx_hex} >> {{{inputs_str}}};"
                            edits.append((match.start(), match.end(), rep_assign))
                            num_replaced += 1
                    if num_replaced > 0:
                        cand_v = self.work_dir / f"cand_pyals_lsb_drop_{k}_dist{dist}.v"
                        cand_v.write_text(_splice(content, edits), encoding="utf-8")
                        candidates.append({
                            "name": f"pyALS_lsb_drop_{k}_dist{dist}",
                            "path": cand_v,
                            "strategy": "pyals",
                            "family": "pyals_catalog",
                            "distance": dist,
                            "replaced_luts": num_replaced,
                        })

        for dist in [1, 2, 3, 4]:
            edits = []
            num_replaced = 0

            for match in cell_matches:
                width_bits = int(match.group(1))
                bin_spec = match.group(2)[::-1]
                cell_name = match.group(4)
                conn_str = match.group(5)

                input_drop_luts = self._input_drop(bin_spec, dist)
                if input_drop_luts:
                    best_cand = input_drop_luts[0]
                    synth_spec = best_cand["synth_spec"][::-1]
                    rep_cell = f"\\$lut #( .LUT({width_bits}'b{synth_spec}), .WIDTH({width_bits}) ) {cell_name} ({conn_str});"
                    edits.append((match.start(), match.end(), rep_cell))
                    num_replaced += 1

            if num_replaced > 0:
                cand_v = self.work_dir / f"cand_pyals_cell_input_drop_dist{dist}.v"
                cand_v.write_text(_splice(content, edits), encoding="utf-8")
                candidates.append({
                    "name": f"pyALS_cell_input_drop_dist{dist}",
                    "path": cand_v,
                    "strategy": "pyals",
                    "family": "pyals_catalog",
                    "distance": dist,
                    "replaced_luts": num_replaced,
                    "input_dropping": True,
                })

        # distance-k rewrites of assign-style LUTs
        for dist in [1, 2, 3, 4]:
            edits = []
            num_replaced = 0

            for match in assign_matches:
                wire_name = match.group(1)
                width_bits = int(match.group(2))
                hex_str = match.group(3)
                inputs_str = match.group(4)

                bin_spec = bin(int(hex_str, 16))[2:].zfill(width_bits)[::-1]
                approx_lut = self._lut_at_dist(bin_spec, dist)

                if approx_lut:
                    synth_spec = approx_lut[0][::-1]
                    approx_hex = f"{int(synth_spec, 2):0{max(1, width_bits // 4)}x}"
                    rep_assign = f"assign {wire_name} = {width_bits}'h{approx_hex} >> {{{inputs_str}}};"
                    edits.append((match.start(), match.end(), rep_assign))
                    num_replaced += 1

            if num_replaced > 0:
                cand_v = self.work_dir / f"cand_pyals_dist{dist}.v"
                cand_v.write_text(_splice(content, edits), encoding="utf-8")
                candidates.append({
                    "name": f"pyALS_dist{dist}",
                    "path": cand_v,
                    "strategy": "pyals",
                    "family": "pyals_catalog",
                    "distance": dist,
                    "replaced_luts": num_replaced,
                })
                logger.info("Generated pyALS candidate 'pyALS_dist%d' with %d rewritten LUTs", dist, num_replaced)

        # distance-k rewrites of $lut cells
        for dist in [1, 2, 3, 4]:
            edits = []
            num_replaced = 0

            for match in cell_matches:
                width_bits = int(match.group(1))
                bin_spec = match.group(2)[::-1]
                cell_name = match.group(4)
                conn_str = match.group(5)

                approx_lut = self._lut_at_dist(bin_spec, dist)
                if approx_lut:
                    synth_spec = approx_lut[0][::-1]
                    rep_cell = f"\\$lut #( .LUT({width_bits}'b{synth_spec}), .WIDTH({width_bits}) ) {cell_name} ({conn_str});"
                    edits.append((match.start(), match.end(), rep_cell))
                    num_replaced += 1

            if num_replaced > 0:
                cand_v = self.work_dir / f"cand_pyals_cell_dist{dist}.v"
                cand_v.write_text(_splice(content, edits), encoding="utf-8")
                candidates.append({
                    "name": f"pyALS_cell_dist{dist}",
                    "path": cand_v,
                    "strategy": "pyals",
                    "family": "pyals_catalog",
                    "distance": dist,
                    "replaced_luts": num_replaced,
                })

        # single low-weight LUT forced to 0
        for i, match in enumerate(assign_matches[:min(len(assign_matches), 4)]):
            wire_name = match.group(1)
            width_bits = int(match.group(2))
            inputs_str = match.group(4)
            zero_hex = "0" * max(1, width_bits // 4)
            rep_zero = f"assign {wire_name} = {width_bits}'h{zero_hex} >> {{{inputs_str}}};"
            cand_zero_code = content.replace(match.group(0), rep_zero)
            cand_zero_v = self.work_dir / f"cand_pyals_prune_lut_{i}.v"
            cand_zero_v.write_text(cand_zero_code, encoding="utf-8")
            candidates.append({
                "name": f"pyALS_prune_lut_{i}",
                "path": cand_zero_v,
                "strategy": "pyals",
                "family": "pyals_prune",
                "distance": 1,
                "replaced_luts": 1,
            })

        # cumulative pruning of low-weight LUTs
        cum_code = content
        for k in range(1, min(len(assign_matches) + 1, 9)):
            m = assign_matches[k - 1]
            w_name = m.group(1)
            w_bits = int(m.group(2))
            inp_str = m.group(4)
            z_hex = "0" * max(1, w_bits // 4)
            rep_z = f"assign {w_name} = {w_bits}'h{z_hex} >> {{{inp_str}}};"
            cum_code = cum_code.replace(m.group(0), rep_z)
            cand_cum_v = self.work_dir / f"cand_pyals_cum_prune_{k}.v"
            cand_cum_v.write_text(cum_code, encoding="utf-8")
            candidates.append({
                "name": f"pyALS_cum_prune_{k}",
                "path": cand_cum_v,
                "strategy": "pyals",
                "family": "pyals_prune",
                "distance": k,
                "replaced_luts": k,
            })

        # low output bits of the relaxed bus forced to 0
        rel_out = iface.get("relaxed_output")
        if rel_out:
            for k in [1, 2, 3, 4, 6, 8]:
                out_cand = content
                replaced = 0
                for b in range(k):
                    pat = rf"assign\s+{re.escape(rel_out)}\s*\[{b}\]\s*=[^;]+;"
                    if re.search(pat, out_cand):
                        rel_out_str = f"{rel_out} " if rel_out.startswith("\\") and not rel_out.endswith(" ") else rel_out
                        out_cand = re.sub(pat, lambda _, b=b, r=rel_out_str: f"assign {r}[{b}] = 1'b0;", out_cand)
                        replaced += 1
                if replaced > 0:
                    cand_out_v = self.work_dir / f"cand_pyals_out_bits_{k}.v"
                    cand_out_v.write_text(out_cand, encoding="utf-8")
                    candidates.append({
                        "name": f"pyALS_out_prune_{k}b",
                        "path": cand_out_v,
                        "strategy": "pyals",
                        "family": "out_prune",
                        "distance": k,
                        "replaced_luts": replaced,
                    })

        return candidates
