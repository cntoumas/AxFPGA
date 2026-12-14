"""FPGA Resource and Utilization Estimator for AxFPGA."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
from axfpga import cache
from axfpga.config import yosys_cmd
from axfpga.dsp_guard import MULTONLY, dsp_used, same_function
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("fpga_estimator")
# DSP use, widest first: (name, script prefix, -nodsp); a mapping that does not match its source moves down
LEVELS = (("full", "", False), ("multonly", MULTONLY, False), ("nodsp", "", True))
FALLBACKS = LEVELS[1:]

# Standard Reference FPGA Device Capacities
FPGA_DEVICE_CAPACITIES: Dict[str, Dict[str, int]] = {
    "xc7a35t": {
        "luts": 20800,
        "ffs": 41600,
        "carry4": 5200,
        "dsps": 90,
        "bram36": 50,
        "slices": 8150,
    },
    "xc7a100t": {
        "luts": 63400,
        "ffs": 126800,
        "carry4": 15850,
        "dsps": 240,
        "bram36": 135,
        "slices": 15850,
    },
    "xc7z010": {
        "luts": 17600,
        "ffs": 35200,
        "carry4": 4400,
        "dsps": 80,
        "bram36": 60,
        "slices": 4400,
    },
    "xc7z020": {
        "luts": 53200,
        "ffs": 106400,
        "carry4": 13300,
        "dsps": 220,
        "bram36": 140,
        "slices": 13300,
    },
}


class FpgaEstimator:
    """Evaluates FPGA resource utilization and computes savings for approximate circuits."""

    def __init__(
        self,
        family: str = "xc7",
        device: str = "xc7a35t",
        nodsp: bool = False,
    ):
        self.family = family.lower()
        self.device = device.lower()
        self.nodsp = nodsp
        self.device_capacity = FPGA_DEVICE_CAPACITIES.get(
            self.device, FPGA_DEVICE_CAPACITIES["xc7a35t"]
        )

    def evaluate_netlist(
        self,
        netlist_path: str | Path,
        top_module: str,
        out_mapped_vlog: Optional[str | Path] = None,
        work_dir: Optional[str | Path] = None,
        out_mapped_json: Optional[str | Path] = None,
        verify: bool = True,
        dsp_level: str = "full",
    ) -> Dict[str, Any]:
        """Synthesize a Verilog netlist to target FPGA primitives and extract resource counts.

        verify: simulate a mapping that uses DSP48E1s against its source and map again with narrower
        DSP use when they differ (LEVELS, see dsp_guard). dsp_level: the DSP use to start from, so an
        approximate design is mapped no wider than its exact design was.
        """
        netlist = Path(netlist_path).resolve()
        if not netlist.exists():
            raise FileNotFoundError(f"Netlist file not found: {netlist}")

        t0 = time.time()
        names = [n for n, _, _ in LEVELS]
        first = names.index(dsp_level) if dsp_level in names else 0
        ckey = cache.make_key("synth", [netlist], top=top_module, family=self.family, nodsp=self.nodsp,
                              vlog=bool(out_mapped_vlog), json=bool(out_mapped_json), dsp_guard=int(verify), depth="comb",
                              dsp_level=names[first])
        hit = cache.load("synth", ckey)
        if hit is not None:
            res, fdir = hit
            if (not out_mapped_vlog or cache.restore(fdir, "mapped.v", out_mapped_vlog)) and \
                    (not out_mapped_json or cache.restore(fdir, "mapped.json", out_mapped_json)):
                return self._device_fields(dict(res))
        with tempfile.TemporaryDirectory(prefix="axf_synth_") as tmp:
            map_v = Path(out_mapped_vlog) if out_mapped_vlog else (Path(tmp) / "mapped.v" if verify and not self.nodsp else None)
            dsp_packing, prefix, flag = LEVELS[first]
            proc = self._synth(netlist, top_module, map_v, out_mapped_json, work_dir, prefix=prefix, nodsp=flag)
            mapping_check = "not run"
            if verify and map_v is not None and not self.nodsp and dsp_used(map_v.read_text(errors="ignore")):
                same = same_function(netlist, map_v, top_module, Path(tmp) / "guard")
                mapping_check = {True: "match", None: "not checkable"}.get(same, "fallback")
                if same is False:
                    # Yosys DSP mapping changes the function: narrower DSP use until the mapping checks out
                    for dsp_packing, prefix, flag in LEVELS[first + 1:]:
                        logger.warning("%s: DSP mapping changes the function; mapped again with DSP use '%s'",
                                       top_module, dsp_packing)
                        proc = self._synth(netlist, top_module, map_v, out_mapped_json, work_dir, prefix=prefix, nodsp=flag)
                        if same_function(netlist, map_v, top_module, Path(tmp) / "guard") is not False:
                            break
                    else:
                        logger.error("%s: no DSP setting gives a mapping that matches the source", top_module)
                        dsp_packing = "unverified"

        # Parse JSON stat output
        stat_data = self._extract_json_stat(proc.stdout)
        elapsed = time.time() - t0

        cells_by_type: Dict[str, int] = {}
        if stat_data and "design" in stat_data and "num_cells_by_type" in stat_data["design"]:
            cells_by_type = stat_data["design"]["num_cells_by_type"]
        elif stat_data and "modules" in stat_data:
            # Fallback to module key
            mod_key = f"\\{top_module}"
            if mod_key in stat_data["modules"]:
                cells_by_type = stat_data["modules"][mod_key].get("num_cells_by_type", {})
            elif len(stat_data["modules"]) == 1:
                # Only one module synthesized (e.g. specialized parameter top)
                sole_mod = next(iter(stat_data["modules"].values()))
                cells_by_type = sole_mod.get("num_cells_by_type", {})

        if not cells_by_type:
            logger.warning(
                "Yosys stat JSON did not contain cell statistics for module '%s'. Stat data: %s",
                top_module, stat_data
            )

        # Compute FPGA primitives
        luts_by_type = {k: v for k, v in cells_by_type.items() if k.startswith("LUT")}
        total_luts = sum(luts_by_type.values())
        carry4_count = cells_by_type.get("CARRY4", 0)
        ff_count = sum(v for k, v in cells_by_type.items() if k.startswith("FD"))
        dsp_count = cells_by_type.get("DSP48E1", 0)
        muxf_count = sum(v for k, v in cells_by_type.items() if k.startswith("MUXF"))
        ramb36_count = cells_by_type.get("RAMB36E1", 0)
        ramb18_count = cells_by_type.get("RAMB18E1", 0)
        bram_count = ramb36_count + ramb18_count

        lut_cap = self.device_capacity["luts"]
        ff_cap = self.device_capacity["ffs"]

        # Longest topological path (timing)
        m_ltp = re.search(r"Longest topological path in [^\n]+\(length=(\d+)\)", proc.stdout)
        logic_levels = int(m_ltp.group(1)) if m_ltp else None      # combinational depth, flip-flops excluded


        result = {
            "top_module": top_module,
            "family": self.family,
            "device": self.device,
            "total_luts": total_luts,
            "luts_by_type": luts_by_type,
            "carry4": carry4_count,
            "ffs": ff_count,
            "dsps": dsp_count,
            "muxf": muxf_count,
            "brams": bram_count,
            "ramb36": ramb36_count,
            "ramb18": ramb18_count,
            "logic_levels": logic_levels,
            "device_capacity": self.device_capacity,
            "lut_utilization_pct": round((total_luts / lut_cap) * 100.0, 3) if lut_cap else 0.0,
            "ff_utilization_pct": round((ff_count / ff_cap) * 100.0, 3) if ff_cap else 0.0,
            "dsp_utilization_pct": round((dsp_count / self.device_capacity["dsps"]) * 100.0, 3),
            "bram_utilization_pct": round(((ramb36_count + 0.5 * ramb18_count) / self.device_capacity["bram36"]) * 100.0, 3),
            "cells_by_type": cells_by_type,
            "synth_time_sec": round(elapsed, 2),
            "dsp_packing": dsp_packing,
            "mapping_check": mapping_check,
        }
        cfiles = {}
        if out_mapped_vlog:
            cfiles["mapped.v"] = out_mapped_vlog
        if out_mapped_json:
            cfiles["mapped.json"] = out_mapped_json
        cache.save("synth", ckey, result, cfiles)
        return dict(result)

    def _synth(self, netlist: Path, top: str, map_v: Optional[Path], map_j: Optional[str | Path],
               work_dir: Optional[str | Path], prefix: str = "", nodsp: bool = False) -> subprocess.CompletedProcess:
        """One synth_xilinx run; writes the mapped Verilog/JSON when asked, prints ltp and stat -json."""
        dsp_flag = "-nodsp" if self.nodsp or nodsp else ""
        out_cmd = f"write_verilog -noattr {map_v};" if map_v else ""
        if map_j:
            out_cmd += f" write_json {map_j};"
        if out_cmd:
            # Public names for every net so the mapped Verilog, its JSON and simulation VCDs agree
            out_cmd = f"rename -enumerate -pattern axn_%; {out_cmd}"
        script = (f"{prefix}read_verilog -sv {netlist}; setattr -unset keep_hierarchy; "
                  f"synth_xilinx -family {self.family} -flatten -noiopad {dsp_flag} -top {top}; {out_cmd} ltp * t:FD* %d; stat -json")
        proc = subprocess.run(yosys_cmd() + ["-p", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              cwd=str(work_dir) if work_dir else None)
        if proc.returncode != 0:
            logger.error("Yosys synth_xilinx failed: %s", proc.stderr)
            raise RuntimeError(f"Yosys synth_xilinx failed with code {proc.returncode}: {proc.stderr}")
        return proc

    def _device_fields(self, res: Dict[str, Any]) -> Dict[str, Any]:
        """Set the device name, capacity and utilization percentages of a synthesis result for self.device"""
        cap = self.device_capacity
        res["device"] = self.device
        res["device_capacity"] = cap
        res["lut_utilization_pct"] = round((res["total_luts"] / cap["luts"]) * 100.0, 3) if cap["luts"] else 0.0
        res["ff_utilization_pct"] = round((res["ffs"] / cap["ffs"]) * 100.0, 3) if cap["ffs"] else 0.0
        res["dsp_utilization_pct"] = round((res["dsps"] / cap["dsps"]) * 100.0, 3)
        res["bram_utilization_pct"] = round(((res["ramb36"] + 0.5 * res["ramb18"]) / cap["bram36"]) * 100.0, 3)
        return res

    def compare_exact_vs_approx(
        self,
        exact_netlist: str | Path,
        approx_netlist: str | Path,
        top_module: str,
        work_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Evaluate and compare exact baseline vs approximate netlist on FPGA."""
        exact_res = self.evaluate_netlist(
            exact_netlist,
            top_module=top_module,
            work_dir=work_dir,
        )
        approx_res = self.evaluate_netlist(
            approx_netlist,
            top_module=top_module,
            work_dir=work_dir,
        )

        base_luts = exact_res["total_luts"]
        app_luts = approx_res["total_luts"]
        luts_saved = base_luts - app_luts
        lut_red_pct = ((luts_saved) / base_luts * 100.0) if base_luts > 0 else 0.0

        base_carry = exact_res["carry4"]
        app_carry = approx_res["carry4"]
        carry_saved = base_carry - app_carry
        carry_red_pct = ((carry_saved) / base_carry * 100.0) if base_carry > 0 else 0.0


        return {
            "top_module": top_module,
            "family": self.family,
            "device": self.device,
            "exact": exact_res,
            "approx": approx_res,
            "luts_saved": luts_saved,
            "lut_reduction_pct": round(lut_red_pct, 2),
            "carry_saved": carry_saved,
            "carry_reduction_pct": round(carry_red_pct, 2),
        }

    @staticmethod
    def _extract_json_stat(stdout: str) -> Optional[Dict[str, Any]]:
        """Extract the JSON block emitted by Yosys stat -json using robust balanced brace parsing."""
        brace_start = stdout.find("{\n   \"creator\":")
        if brace_start == -1:
            brace_start = stdout.find("{\n  \"creator\":")
        if brace_start == -1:
            idx = stdout.find('"creator":')
            if idx != -1:
                brace_start = stdout.rfind("{", 0, idx)

        if brace_start != -1:
            depth = 0
            in_string = False
            escape = False
            for i in range(brace_start, len(stdout)):
                char = stdout[i]
                if in_string:
                    if escape:
                        escape = False
                    elif char == '\\':
                        escape = True
                    elif char == '"':
                        in_string = False
                else:
                    if char == '"':
                        in_string = True
                    elif char == '{':
                        depth += 1
                    elif char == '}':
                        depth -= 1
                        if depth == 0:
                            json_str = stdout[brace_start : i + 1]
                            try:
                                return json.loads(json_str)
                            except json.JSONDecodeError:
                                try:
                                    # Fallback: clean stray unescaped single backslashes if any
                                    cleaned_json = re.sub(r'(?<!\\)\\(?![/"\\bfnrtu]|u[0-9a-fA-F]{4})', r'\\\\', json_str)
                                    return json.loads(cleaned_json)
                                except Exception as e:
                                    logger.debug("Failed to parse Yosys stat JSON: %s", e)
                                    break
        return None
