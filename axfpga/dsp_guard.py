"""Guard against wrong DSP48E1 cascades from Yosys xilinx_dsp.

The cascade step of xilinx_dsp can feed PCIN from the wrong DSP when the C operand of a post-adder
mixes bits of two DSP outputs (seen on iir_biquad: a whole product term disappears); kinematics_inv_bhv
also maps wrong with DSP packing limited to multipliers, without any cascade. A mapped netlist that uses
DSP48E1s is simulated against its source; on a mismatch the caller maps again with xilinx_dsp.multonly,
then with -nodsp, and keeps the first mapping that matches.
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

from axfpga.config import xilinx_cells_sim, xilinx_sim_lib, yosys_cmd

logger = logging.getLogger("axfpga.dsp_guard")

MULTONLY = "scratchpad -set xilinx_dsp.multonly 1; "
CYCLES = 128
SEED = 20261122
_CASCADE = re.compile(r"\.(PCIN|ACIN|BCIN)\(\s*(?!\d+'[hb]0+\s*\))")
_PRIMS = ("LUT1", "LUT2", "LUT3", "LUT4", "LUT5", "LUT6", "CARRY4", "FDRE", "DSP48E1")


def dsp_used(mapped_text: str) -> bool:
    """The mapping instantiates a DSP48E1."""
    return bool(re.search(r"\bDSP48E1\b", mapped_text))


def cascade_used(mapped_text: str) -> bool:
    """A DSP48E1 takes PCIN, ACIN or BCIN from another cell."""
    return "DSP48E1" in mapped_text and bool(_CASCADE.search(mapped_text))


def _ports(text: str, module: str) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    body = re.search(rf"module\s+{re.escape(module)}\s*\(.*?\);(.*?)endmodule", text, re.S)
    if not body:
        raise ValueError(f"module {module} not found")
    ins, outs = [], []
    for kind, msb, lsb, name in re.findall(r"^\s*(input|output)\s+(?:\[(\d+):(\d+)\]\s+)?(\S+?)\s*;", body.group(1), re.M):
        w = abs(int(msb) - int(lsb)) + 1 if msb else 1
        (ins if kind == "input" else outs).append((name, w))
    return ins, outs


def _normalize(src: Path, top: str, out: Path) -> None:
    """The source as Yosys reads it (no simulation races of the original RTL), renamed to <top>_gold."""
    text = src.read_text(errors="ignore")
    lib = f"read_verilog -lib {xilinx_cells_sim()}; " if any(p in text for p in _PRIMS) else ""
    cmd = (f"{lib}read_verilog -sv {src}; hierarchy -check -top {top}; setattr -unset keep_hierarchy; proc; flatten; "
           f"opt_clean; rename {top} {top}_gold; write_verilog -noattr {out}")
    res = subprocess.run(yosys_cmd() + ["-q", "-p", cmd], capture_output=True, text=True)
    if res.returncode != 0 or not out.exists():
        raise RuntimeError(f"normalization failed: {res.stderr[-400:]}")


def same_function(src: Path, mapped: Path, top: str, work: Path, cycles: int = CYCLES) -> Optional[bool]:
    """Random-stimulus simulation of the mapped netlist against its source; None when it cannot be run."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    gold, gate, tb, vvp = work / "gold.v", work / "gate.v", work / "tb_guard.v", work / "guard.vvp"
    try:
        _normalize(Path(src), top, gold)
        gate_text = re.sub(rf"\bmodule\s+{re.escape(top)}\s*\(", f"module {top}_gate(", Path(mapped).read_text(errors="ignore"), count=1)
        gate.write_text(gate_text)
        ins, outs = _ports(gold.read_text(errors="ignore"), f"{top}_gold")
    except Exception as exc:
        logger.warning("mapping check of %s not run: %s", top, str(exc)[:200])
        return None
    clocks = [n for n, w in ins if w == 1 and re.fullmatch(r"\\?(clk|clock|\w*_clk|clk_\w*)", n, re.I)]
    resets = [n for n, w in ins if w == 1 and n not in clocks and re.search(r"rst|reset", n, re.I)]
    low = {n for n in resets if re.search(r"(_n|rstn|resetn)$|^\\?n_?(rst|reset)", n, re.I)}
    data = [(n, w) for n, w in ins if n not in clocks and n not in resets]

    def ident(n: str) -> str:
        return n if not n.startswith("\\") else n + " "

    idx = {n: k for k, (n, _) in enumerate(ins)}
    L = ["`timescale 1ns/1ps", "module tb_guard;"]
    L += [f"  reg [{w - 1}:0] i{k};" for k, (_, w) in enumerate(ins)]
    L += [f"  wire [{w - 1}:0] g{k}, m{k};" for k, (_, w) in enumerate(outs)]
    for tag, mod in (("g", f"{top}_gold"), ("m", f"{top}_gate")):
        conns = [f".{ident(n)}(i{k})" for k, (n, _) in enumerate(ins)] + [f".{ident(n)}({tag}{k})" for k, (n, _) in enumerate(outs)]
        L.append(f"  {mod} u{tag} ({', '.join(conns)});")
    L += [f"  integer bad = 0, seen = 0, c, seed = {SEED};", "  reg on;", "  initial begin"]
    L += [f"    i{k} = 0;" for k in range(len(ins))]
    L += [f"    for (c = 0; c < {cycles}; c = c + 1) begin", "      on = c < 4 || ($random(seed) % 50) == 0;"]
    L += [f"      i{idx[n]} = {'~on' if n in low else 'on'};" for n in resets]
    for n, w in data:
        words = ", ".join(["$random(seed)"] * ((w + 31) // 32))
        L.append(f"      i{idx[n]} = {{{words}}};")
    if clocks:
        L += ["      #5 " + " ".join(f"i{idx[n]} = 1;" for n in clocks), "      #5 " + " ".join(f"i{idx[n]} = 0;" for n in clocks)]
    else:
        L.append("      #10;")
    # X on either side (uninitialized model state) is not compared
    L += [f"      if (c >= 4 && ^g{k} !== 1'bx && ^m{k} !== 1'bx) begin seen = seen + 1; if (g{k} !== m{k}) bad = bad + 1; end"
          for k in range(len(outs))]
    L += ["    end", '    $display("GUARD_MISMATCH %0d SEEN %0d", bad, seen);', "    $finish;", "  end", "endmodule"]
    tb.write_text("\n".join(L) + "\n")
    try:
        r = subprocess.run(["iverilog", "-g2012", "-o", str(vvp), "-s", "tb_guard", str(tb), str(gold), str(gate),
                            str(xilinx_sim_lib())], capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            logger.warning("mapping check of %s does not compile: %s", top, r.stderr[-300:])
            return None
        r = subprocess.run(["vvp", "-n", str(vvp)], capture_output=True, text=True, timeout=3600)
        m = re.search(r"GUARD_MISMATCH (\d+) SEEN (\d+)", r.stdout)
        if not m:
            return None
        bad, seen = int(m.group(1)), int(m.group(2))
        if bad:
            return False
        return True if seen >= (cycles - 4) * len(outs) // 10 else None
    except subprocess.TimeoutExpired:
        logger.warning("mapping check of %s timed out", top)
        return None
    finally:
        for f in (gold, gate, tb, vvp):
            f.unlink(missing_ok=True)
