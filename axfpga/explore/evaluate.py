"""Cone-level evaluation for the design-space exploration."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import random
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from axfpga import cache
from axfpga.acceptance import cost, figures, regressions
from axfpga.activity_power import estimate_dynamic_power, run_vector_sim
from axfpga.cone_interface import parse_cone_interface
from axfpga.config import PARETO_GOALS, xilinx_sim_lib, yosys_cmd
from axfpga.dsp_guard import dsp_used, same_function
from axfpga.quality.formats import NumberFormat
from axfpga.estimator import FALLBACKS, FpgaEstimator

logger = logging.getLogger("axfpga.explore")

EXHAUSTIVE_BITS = 16
SAMPLES = 4096
SEED = 20261106
POWER_VECTORS = 256
OBJECTIVES = ("cost", "power_mw", "depth")      # all minimized
# candidates that instantiate Xilinx primitives need the Yosys simulation models to compile
_XILINX_PRIM = re.compile(r"\b(LUT[1-6](?:_2)?|CARRY4|MUXF[78]|FDRE|FDSE|FDCE|FDPE|DSP48E1)\s*(#|\w+\s*\()")
LOWER_METRICS = ("wce", "med", "mred", "wcre", "er", "rmse")
ERR_CAP = 4.0           # (metric, error) goals: the search covers errors up to this multiple of each limit
CONTEXT_MAX_S = 30.0    # in-context costing only when the exact design synthesizes within this time


def context_max_s() -> float:
    """CONTEXT_MAX_S, or AXFPGA_CONTEXT_MAX_S when set."""
    v = os.environ.get("AXFPGA_CONTEXT_MAX_S", "").strip()
    return float(v) if v else CONTEXT_MAX_S


WCE_GOALS = {g: c for g, (c, _) in PARETO_GOALS.items()}     # Pareto goals on (cost metric, primary error)


def wce_objectives(rec: Dict[str, Any], metric: str, primary: str, base: Dict[str, Any]) -> Tuple[float, float, float]:
    """(metric, primary error, 0) of a synthesized point; a missing power estimate counts as the exact design's."""
    v = rec.get(metric)
    if v is None:
        v = base.get(metric)
    return float(v), float((rec.get("errors") or {}).get(primary, 0.0)), 0.0


class GoalMixin:
    """Search mode of an evaluator: the default objectives, or (metric, error) with a widened error region."""

    goal, primary, metric, depth_slack, gate_ref = "area", "wce", None, 0, None

    def configure(self, goal: str, primary: str, depth_slack: int = 0) -> None:
        self.goal, self.primary, self.depth_slack = goal, primary, depth_slack
        # candidate power only when something reads it: power goals, the scalar goals (their fitness averages cost,
        # power and depth) and PMOTS (power is one of its objectives). AXFPGA_CAND_POWER=1/0 forces it.
        force = os.environ.get("AXFPGA_CAND_POWER", "auto").strip().lower()
        alg = os.environ.get("AXFPGA_ALGORITHM", "").strip().upper()
        self.cand_power = (force not in ("0", "off", "no") if force in ("0", "off", "no", "1", "on", "yes") else
                           not (str(goal).startswith("lut_") and alg != "PMOTS"))
        self.metric = WCE_GOALS.get(goal)
        if self.metric:
            if self.base.get(self.metric) is None:
                raise RuntimeError(f"goal {goal}: the exact design has no {self.metric} figure")
            self.search_limits = {k: v * ERR_CAP for k, v in self.limits.items()}
            cap = self.search_limits.get(primary) or float((1 << max(1, self.err_width)) - 1)
            self.base_objectives = (float(self.base[self.metric]), cap, 0.0)
        else:
            self.search_limits = dict(self.limits)

    def gate(self, rec: Dict[str, Any]) -> None:
        """Under a Pareto goal, a point worse than the exact design in LUT, DSP, BRAM or depth is infeasible."""
        if not self.metric or not rec.get("feasible") or rec.get("cost") is None:
            return
        b = self.base
        base = self.gate_ref or (figures(b) if "total_luts" in b else {k: b.get(k) for k in ("luts", "dsps", "brams", "depth")})
        worse = regressions({k: rec.get(k) for k in ("luts", "dsps", "brams", "depth")}, base, self.depth_slack)
        if worse:
            rec.update(feasible=False, violations=list(rec.get("violations") or []) + ["worse than exact: " + ", ".join(worse)])

    def wce_objectives(self, rec: Dict[str, Any]) -> Tuple[float, float, float]:
        return wce_objectives(rec, self.metric, self.primary, self.base)

    def wce_fitness(self, rec: Dict[str, Any]) -> float:
        """Scalar for single-objective searches under a (metric, error) goal: the metric within the real limits."""
        ref = float(self.base[self.metric])
        if rec.get("feasible") and rec.get("cost") is not None:
            msgs, viol = violations(rec["errors"] or {}, self.limits)
            if not msgs:
                return self.wce_objectives(rec)[0]
            return ref * (2.0 + min(viol, 1e3))
        return ref * (2.0 + min(rec.get("violation", 1e6), 1e3) + ERR_CAP)


def error_metrics(e: np.ndarray, a: np.ndarray, width: int) -> Dict[str, float]:
    """Approximate-computing error metrics of decoded exact values ``e`` and approximate values ``a``."""
    d = a - e
    ad = np.abs(d)
    fs = float((1 << width) - 1) if width else 1.0
    nz = e != 0
    rel = ad[nz] / np.abs(e[nz]) if nz.any() else np.zeros(0)
    n = max(1, ad.size)
    med = float(ad.mean()) if ad.size else 0.0
    mse = float((d * d).mean()) if ad.size else 0.0
    wce = float(ad.max()) if ad.size else 0.0
    return {
        "er": float((ad > 0).sum() / n),
        "med": med,
        "nmed": med / fs,
        "mred": float(rel.mean()) if rel.size else 0.0,
        "wce": wce,
        "wce_pct": 100.0 * wce / fs,
        "wcre": float(rel.max()) if rel.size else 0.0,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "bias": float(d.mean()) if ad.size else 0.0,
        "var_ed": float(d.var()) if ad.size else 0.0,
        "samples": int(ad.size),
    }


def violations(errs: Dict[str, float], limits: Dict[str, float]) -> Tuple[List[str], float]:
    """(messages, total normalized violation) of the lower-is-better limits."""
    msgs, total = [], 0.0
    for m, thr in limits.items():
        v = errs.get(m)
        if v is None or thr is None:
            continue
        if v > thr:
            msgs.append(f"{m} {v:.4g} > {thr:.4g}")
            total += (v - thr) / thr if thr > 0 else v + 1.0
    return msgs, total



def write_exact_cone(iface: Dict[str, Any], work_dir: Path) -> Path:
    """Write the exact Cone, tying floating relaxed-bus bits to their auxiliary ports."""
    exact_v = Path(work_dir) / "exact_cone_clean.v"
    text = iface["raw_content"]
    rel = iface.get("relaxed_output")
    outputs = iface.get("outputs", {})

    def fid(name: str) -> str:
        return f"{name} " if name.startswith("\\") and not name.endswith(" ") else name

    def tie(dst: str, raw: str, bit: int, src: str) -> None:
        nonlocal text
        if f"assign {dst}[{bit}]" not in text and f"assign {raw} [{bit}]" not in text:
            text = text.replace("endmodule", f"  assign {dst}[{bit}] = {src};\nendmodule")

    if rel and rel in outputs:
        info = outputs[rel]
        lsb = info.get("lsb", 0)
        msb = info.get("msb", info["width"] - 1)
        rel_id, clean_rel = fid(rel), rel.lower().lstrip("\\")
        for name, o in outputs.items():
            if name == rel:
                continue
            low, out_id = name.lower(), fid(name)
            if o["width"] == 1 and ("po" in low or "p0" in low):
                tie(rel_id, rel, lsb, out_id)
            elif o["width"] == 1 and any(t in low for t in ("go", "g0", "cout", "co")):
                tie(rel_id, rel, msb, out_id)
            elif low.endswith(f".{clean_rel}") or low == clean_rel:
                for b in range(lsb, msb + 1):
                    tie(rel_id, rel, b, f"{out_id}[{b}]")
                    tie(out_id, name, b, f"{rel_id}[{b}]")
    exact_v.write_text(text, encoding="utf-8")
    return exact_v


def remap(netlist: Path, estimator: FpgaEstimator, out_path: Path) -> Path:
    """Xilinx 7-series re-mapping of a Cone netlist; returns the input path when the pass fails."""
    out_path = Path(out_path)
    nodsp = bool(getattr(estimator, "nodsp", False))
    ckey = cache.make_key("remap", [netlist], family=estimator.family, nodsp=nodsp, dsp_guard=2)
    hit = cache.load("remap", ckey)
    if hit is not None:
        if hit[0] == "ok" and cache.restore(hit[1], "remap.v", out_path):
            return out_path
        if hit[0] == "unchanged":
            return Path(netlist)

    def run(prefix: str = "", no_dsp: bool = False) -> bool:
        cmd = (f"{prefix}read_verilog -sv {netlist}; hierarchy -check -auto-top; opt_clean -purge; "
               f"opt -mux_undef -mux_bool -undriven -fine; "
               f"synth_xilinx -family {estimator.family} -noiopad {'-nodsp ' if nodsp or no_dsp else ''}-run begin:check; "
               f"opt_clean -purge; write_verilog -noattr {out_path}")
        return subprocess.run(yosys_cmd() + ["-q", "-p", cmd], capture_output=True, text=True).returncode == 0 and out_path.exists()

    if not run():
        cache.save("remap", ckey, "unchanged")
        return Path(netlist)
    text = out_path.read_text(errors="ignore")
    if not nodsp and dsp_used(text):
        top = re.search(r"\bmodule\s+(\S+?)\s*\(", text).group(1)
        guard = out_path.parent / f"{out_path.stem}_guard"
        if same_function(Path(netlist), out_path, top, guard) is False:
            logger.info("%s: the DSP mapping of the re-mapping changes the function; narrower DSP use", top)
            if not any(run(prefix, flag) and same_function(Path(netlist), out_path, top, guard) is not False
                       for _, prefix, flag in FALLBACKS):
                cache.save("remap", ckey, "unchanged")
                return Path(netlist)
    cache.save("remap", ckey, "ok", {"remap.v": out_path})
    return out_path


class ConeEvaluator(GoalMixin):
    """Error and cost of candidate cones against one exact cone."""

    def __init__(self, cone_v: Path, meta_json: Optional[Path], work_dir: Path, estimator: FpgaEstimator,
                 limits: Dict[str, float], samples: int = SAMPLES, seed: int = SEED,
                 exhaustive_bits: int = EXHAUSTIVE_BITS, exact_v: Optional[Path] = None, probe: Optional[Any] = None,
                 design_power_vectors: Optional[List[Dict[str, int]]] = None, design_synth_s: Optional[float] = None):
        self.work = Path(work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.iface = parse_cone_interface(cone_v, meta_json)
        self.top = self.iface["module_name"]
        if exact_v is None:
            exact_v = write_exact_cone(self.iface, self.work)
        self.exact_v = Path(exact_v)
        self.estimator = estimator
        self.limits = {k: v for k, v in limits.items() if v is not None}
        self.search_limits = dict(self.limits)
        self.rel = self.iface["relaxed_output"]
        info = self.iface["outputs"][self.rel]
        fmt = self.iface.get("relaxed_format")
        self.out_width = info["width"]
        self.fmt_kind = fmt["kind"] if fmt else ("s" if info.get("signed") else "u")
        self.fmt_width = fmt["width"] if fmt else info["width"]
        self.fmt_lanes = int((fmt or {}).get("lanes") or 1)
        self.fmt_wrap = bool((fmt or {}).get("wrap"))
        self.err_width = self.fmt_width
        # inout ports (a cone can drive a bus it also reads) are connected once, as outputs;
        # the testbench drives them weakly, so the bits the cone only reads carry stimulus
        self.inputs = [(n, i["width"]) for n, i in self.iface["inputs"].items() if n not in self.iface["outputs"]]
        self.inouts = [(n, i["width"]) for n, i in self.iface["inputs"].items() if n in self.iface["outputs"]]
        self.in_bits = sum(w for _, w in self.inputs + self.inouts)
        self.exhaustive = self.in_bits <= exhaustive_bits
        self.n_vectors = (1 << self.in_bits) if self.exhaustive else samples
        self.stim = self.work / "explore_stim.hex"
        self._write_stimulus(seed)
        self._memo: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.evals = 0
        rnd = random.Random(seed + 1)
        self.power_vectors = [{self._port(n): rnd.getrandbits(w) for n, w in self.inputs} for _ in range(POWER_VECTORS)]
        self.power_failures = 0
        self.design_power_vectors = design_power_vectors
        # cost in context: the Cone synthesized inside the design (probe shell), so DSP absorption and
        # cross-boundary optimization count; the isolated Cone when no shell exists or the design is too slow
        self.context = probe if probe is not None and getattr(probe, "shell_v", None) else None
        # DSP mappings are simulated against their source (Yosys can map DSP cascades wrong); candidates start
        # from the DSP use the exact design maps correctly with, as in acceptance
        self.dsp_level = "full"
        if self.context is not None and design_synth_s is not None and design_synth_s > context_max_s():
            # the exact design's own synthesis already took longer: no second full synthesis to find that out
            logger.info("design synthesis took %.0f s: Cone cost measured on the isolated Cone", design_synth_s)
            self.context = None
        if self.context is not None:
            try:
                timing = self._cost(self.exact_v, "exact", verify=False)
                if timing.get("synth_s", 0.0) > context_max_s():
                    logger.info("design synthesis takes %.0f s: Cone cost measured on the isolated Cone", timing["synth_s"])
                    self.context = None
            except Exception as exc:
                logger.warning("cost in design context unavailable (%s): Cone cost measured on the isolated Cone", str(exc)[:200])
                self.context = None
        self.base = self._cost(self.exact_v, "exact")
        if self.base.get("dsp_packing") in ("full", "multonly", "nodsp"):
            self.dsp_level = self.base["dsp_packing"]
        self.cost_scope = "design" if self.context is not None else "cone"
        self.base_cost = self.base["cost"]
        self.base_objectives = self.objectives(self.base)
        # with a probe the error is measured on the relaxed wire of the design, else on the Cone output
        self.probe = probe
        if probe is not None:
            probe.reference(self.exact_v)
        self.exact_vals = self._simulate(self.exact_v, "exact")
        if self.exact_vals is None and probe is None:
            raise RuntimeError("exact cone does not simulate")

    # ------------------------------------------------------------------ cost, power, depth
    @staticmethod
    def _port(name: str) -> str:
        return name.lstrip("\\").strip()

    def _cost(self, cand_v: Path, tag: str, verify: bool = True) -> Dict[str, Any]:
        """LUT, CARRY4, FF, DSP and BRAM counts, logic depth and activity power of one netlist after synth_xilinx."""
        mdir = self.work / "map"
        mdir.mkdir(exist_ok=True)
        uid = hashlib.sha1(f"{tag}{cand_v}{time.time_ns()}{threading.get_ident()}".encode()).hexdigest()[:12]
        map_v, map_j = mdir / f"{uid}.v", mdir / f"{uid}.json"
        ctx = self.context
        try:
            if ctx is not None:
                src, top = mdir / f"{uid}_ctx.v", ctx.sim_kw["top"]
                shell = getattr(ctx, "cost_shell_v", None) or ctx.shell_v
                src.write_text(shell.read_text(errors="ignore") + "\n" + Path(cand_v).read_text(errors="ignore"))
            else:
                src, top = Path(cand_v), self.top
            c = self.estimator.evaluate_netlist(src, top_module=top, out_mapped_vlog=map_v, out_mapped_json=map_j,
                                                verify=verify, dsp_level=self.dsp_level)
            rec = {"luts": c["total_luts"], "dsps": c["dsps"], "carry4": c["carry4"], "brams": c.get("brams", 0),
                   "muxf": c.get("muxf", 0), "ffs": c.get("ffs", 0), "cost": cost(c), "depth": c.get("logic_levels"),
                   "power_mw": None, "synth_s": float(c.get("synth_time_sec") or 0.0), "dsp_packing": c.get("dsp_packing")}
            t_pow = time.time()
            try:
                if tag != "exact" and not getattr(self, "cand_power", True):
                    return rec
                if ctx is not None:
                    kw = dict(ctx.sim_kw, vectors=self.design_power_vectors or ctx.vectors[:POWER_VECTORS],
                              outputs=[o for o in ctx.sim_kw["outputs"] if not o[0].startswith("axm_")])
                else:
                    kw = dict(top=self.top, inputs=[(self._port(n), w) for n, w in self.inputs], vectors=self.power_vectors,
                              outputs=[(self._port(n), i["width"]) for n, i in self.iface["outputs"].items()])
                ps = run_vector_sim([map_v], work_dir=mdir, vcd=True, tag=f"p{uid}", **kw)
                rec["power_mw"] = estimate_dynamic_power(map_j, top, ps["vcd"], ps["cycles"])["dynamic_power_mw"]
                rec["power_s"] = round(time.time() - t_pow, 2)
            except Exception as exc:
                with self._lock:
                    self.power_failures += 1
                    if self.power_failures == 1:
                        logger.warning("cone power estimate failed (%s); such points get no power credit", str(exc)[:200])
            return rec
        finally:
            for f in mdir.glob(f"*{uid}*"):
                f.unlink(missing_ok=True)

    def objectives(self, rec: Dict[str, Any]) -> Tuple[float, float, float]:
        """(cost, power, depth) of a synthesized point; a missing power estimate counts as the exact Cone's."""
        if self.metric:
            return self.wce_objectives(rec)
        base = getattr(self, "base", rec)
        power = rec.get("power_mw")
        if power is None:
            power = base.get("power_mw") or 0.0
        return float(rec["cost"]), float(power), float(rec.get("depth") or 0)

    # ------------------------------------------------------------------ stimulus / simulation
    def _write_stimulus(self, seed: int) -> None:
        rnd = random.Random(seed)
        lines = []
        if self.exhaustive:
            for v in range(self.n_vectors):
                parts, x = [], v
                for _, w in self.inputs + self.inouts:
                    parts.append(f"{x & ((1 << w) - 1):x}")
                    x >>= w
                lines.append(" ".join(parts))
        else:
            for _ in range(self.n_vectors):
                lines.append(" ".join(f"{rnd.getrandbits(w):x}" for _, w in self.inputs + self.inouts))
        self.stim.write_text("\n".join(lines) + "\n")

    def _tb(self, mod: str, out_file: Path) -> str:
        decl, conns, reads = [], [], []
        for i, (name, w) in enumerate(self.inputs):
            decl.append(f"  reg [{w - 1}:0] i{i};")
            conns.append(f".{name} (i{i})")
            reads.append(f"i{i}")
        for j, (name, info) in enumerate(self.iface["outputs"].items()):
            decl.append(f"  wire [{info['width'] - 1}:0] o{j};")
            conns.append(f".{name} (o{j})")
        out_names = list(self.iface["outputs"])
        for k, (name, w) in enumerate(self.inouts):
            decl.append(f"  reg [{w - 1}:0] b{k};")
            decl.append(f"  assign (weak1, weak0) o{out_names.index(name)} = b{k};")
            reads.append(f"b{k}")
        rel_j = out_names.index(self.rel)
        fmt = " ".join(["%h"] * len(reads))
        return f"""`timescale 1ns/1ps
module tb_explore;
{chr(10).join(decl)}
  integer fd, fo, r;
  {mod} u ({", ".join(conns)});
  initial begin
    fd = $fopen("{self.stim}", "r");
    fo = $fopen("{out_file}", "w");
    while (!$feof(fd)) begin
      r = $fscanf(fd, "{fmt}\\n", {", ".join(reads)});
      if (r == {len(reads)}) begin
        #1 $fdisplay(fo, "%b", o{rel_j});
      end
    end
    $fclose(fd); $fclose(fo);
    $finish;
  end
endmodule
"""

    def _simulate(self, cand_v: Path, tag: str) -> Optional[np.ndarray]:
        sim_dir = self.work / "sim"
        sim_dir.mkdir(exist_ok=True)
        uid = hashlib.sha1(f"{tag}{cand_v}{time.time_ns()}{threading.get_ident()}".encode()).hexdigest()[:12]
        mod = f"{self.top}_c{uid}"
        text = Path(cand_v).read_text(encoding="utf-8", errors="ignore")
        text = re.sub(rf"\bmodule\s+{re.escape(self.top)}\b", f"module {mod}", text, count=1)
        cv, tb, vvp, out = (sim_dir / f"{uid}.v", sim_dir / f"tb_{uid}.v", sim_dir / f"{uid}.vvp", sim_dir / f"{uid}.out")
        cv.write_text(text)
        tb.write_text(self._tb(mod, out))
        try:
            libs = [str(xilinx_sim_lib())] if _XILINX_PRIM.search(text) else []
            r = subprocess.run(["iverilog", "-g2012", "-o", str(vvp), "-s", "tb_explore", str(tb), str(cv)] + libs,
                               capture_output=True, text=True, timeout=600)
            if r.returncode != 0:
                logger.debug("candidate %s does not compile: %s", cand_v, r.stderr[-300:])
                return None
            r = subprocess.run(["vvp", "-n", str(vvp)], capture_output=True, text=True, timeout=1800)
            if r.returncode != 0 or not out.exists():
                return None
            lines = [ln.strip() for ln in out.read_text().split() if ln.strip()]
            if lines and not any(re.search(r"[01]", ln) for ln in lines):
                logger.debug("candidate %s simulates to X on every vector", cand_v)
                return None
            # binary, so an undriven bit reads 0 without hiding the driven bits of its hex digit
            raw = [int(re.sub(r"[xXzZ]", "0", ln), 2) for ln in lines]
        finally:
            for f in (cv, tb, vvp, out):
                f.unlink(missing_ok=True)
        if len(raw) != self.n_vectors:
            return None
        return self._decode(raw)

    def _decode(self, raw: Sequence[int]) -> np.ndarray:
        w = self.fmt_width
        mask = (1 << w) - 1
        vals = []
        lanes = [(x >> (i * w)) for x in raw for i in range(self.fmt_lanes)] if self.fmt_lanes > 1 else raw
        for x in lanes:
            x &= mask
            if self.fmt_kind == "s" and w > 0:
                vals.append(float(x - (1 << w) if (x >> (w - 1)) & 1 else x))
            elif self.fmt_kind == "sm" and w > 1:
                mag = x & ((1 << (w - 1)) - 1)
                vals.append(float(-mag if (x >> (w - 1)) & 1 else mag))
            else:
                vals.append(float(x))
        return np.array(vals, dtype=np.float64)

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, cand_v: Path, synth_infeasible: bool = False) -> Dict[str, Any]:
        """Errors, limit violations and (when feasible) cost of one candidate cone."""
        text = Path(cand_v).read_text(encoding="utf-8", errors="ignore")
        key = hashlib.sha256(text.encode()).hexdigest()
        with self._lock:
            hit = self._memo.get(key)
        if hit is not None and (hit["cost"] is not None or not synth_infeasible):
            return dict(hit, cached=True)
        t0 = time.time()
        if self.probe is not None:
            errs = self.probe.errors(Path(cand_v))
        else:
            vals = self._simulate(Path(cand_v), "cand")
            if vals is not None and self.fmt_wrap:
                vals = NumberFormat("s", self.fmt_width, wrap=True).align(self.exact_vals, vals)
            errs = None if vals is None else error_metrics(self.exact_vals, vals, self.fmt_width)
        err_s = round(time.time() - t0, 3)
        if errs is None:
            rec = {"ok": False, "feasible": False, "errors": None, "violation": 1e6, "violations": ["does not simulate"],
                   "cost": None, "luts": None, "dsps": None, "carry4": None}
        else:
            msgs, viol = violations(errs, self.search_limits)
            rec = {"ok": True, "feasible": not msgs, "errors": errs, "violation": viol, "violations": msgs,
                   "cost": None, "luts": None, "dsps": None, "carry4": None}
            if not msgs or synth_infeasible:
                try:
                    rec.update(self._cost(Path(cand_v), "cand"))
                    self.gate(rec)
                except Exception as exc:
                    rec.update(ok=False, feasible=False, violations=[f"synthesis failed: {exc}"[:200]], violation=1e6)
        rec["key"] = key
        rec["err_s"] = err_s
        rec["eval_s"] = round(time.time() - t0, 3)
        with self._lock:
            self._memo[key] = rec
            self.evals += 1
        return dict(rec, cached=False)

    def fitness(self, rec: Dict[str, Any]) -> float:
        """Scalar for single-objective baselines: mean of the objectives relative to the exact Cone, in cost units."""
        if self.metric:
            return self.wce_fitness(rec)
        if rec.get("feasible") and rec.get("cost") is not None:
            rel = [o / b if b > 0 else 1.0 for o, b in zip(self.objectives(rec), self.base_objectives)]
            return float(self.base_cost) * sum(rel) / len(rel)
        return float(self.base_cost) * (2.0 + min(rec.get("violation", 1e6), 1e3))
