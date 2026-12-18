"""AxFPGA pipeline: one design through synthesis, Cone extraction, exploration, verification and power."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from pyosys import libyosys as ys
from axfpga.activity_power import estimate_dynamic_power, run_vector_sim
from axfpga.cone_extractor import ConeExtractor
from axfpga.certification import certification_record
from axfpga import cache
from axfpga.operators.core import ARITH
from axfpga.acceptance import ACCEPTED, PASSED, Acceptance, Attempt, Measurement, Tools, cost, figures
from axfpga.config import RunConfig, goal_cost, goal_error, yosys_cmd
from axfpga.estimator import FpgaEstimator
from axfpga.explore.design import DesignEvaluator
from axfpga.explore.evaluate import LOWER_METRICS, WCE_GOALS, ConeEvaluator, error_metrics, remap
from axfpga.explore.probe import SHELL_FILE, DesignProbe, write_probe_shell
from axfpga.explore.search import pareto
from axfpga.explore import msb_stage as msb
from axfpga.explore.stage import GOAL_ORDER, explore, explore_cone, goal_key, list_cone_sites
from axfpga.explore.techniques import PpgDesignTechnique, RegTechnique
from axfpga.netsim import MappedNetlist, OutputSpec, Unsupported, check_errors
from axfpga.parallel import yosys_serialized
from axfpga.ppg_pruner import PpgPruner
from axfpga.ports import resolve_clock_reset
from axfpga.quality import QualitySpec, make_evaluator, power_cap
from axfpga.quality.stimulus import SEED_TUNING
from axfpga.quality.attrs import WireQuality
from axfpga.quality.formats import NumberFormat
from axfpga.quality.metrics import error_stats as decoded_error_stats
from axfpga.expose import expose_probe_design, expose_cone_ports, expose_existing, expose_probe_shell, expose_wires, port_name
from axfpga.signals import METRIC_KEY, _single, bounded, flat_errors, flat_limits, signals_from_meta
from axfpga.reintegrator import Reintegrator
from axfpga.verifier import FormalControlVerifier, FormalWceVerifier, MiterVerifier

logger = logging.getLogger("axfpga.pipeline")

FPGA_PART = "xc7z010clg400-1"
FPGA_DEVICE = "xc7z010"
# Parts by device: designs larger than the xc7z010 are evaluated on the xc7z020 and labelled with its part.
FPGA_PARTS = {"xc7z010": FPGA_PART, "xc7z020": "xc7z020clg400-1"}
F_CLK_MHZ = 125.0
POWER_CYCLES = 256
FORMAL_TIMEOUT_S = 120
SIM_TIMEOUT_S = 3600           # miter compile/run timeout (large designs, e.g. sobel_npu at 42k LUTs)
MED_FRACTION_OF_BOUND = 0.5    # MED limit = WCE bound / 2
MRED_LIMIT = 0.01              # MRED limit = 1 %
CONE_VARIANTS = ("raw", "remapped")  # reintegration variants tried per candidate, in order


@dataclass
class DesignSpec:
    """One design to approximate. ``bound`` is the WCE budget in LSB units of the relaxed output."""
    id: str
    top: str
    files: List[Path]
    relax_wire: str
    bound: float
    name: str = ""
    domain: str = ""
    precise_signals: List[str] = field(default_factory=list)
    metric: str = "WCE"
    med_limit: Optional[float] = None       # None disables; from_dict defaults it to bound * MED_FRACTION_OF_BOUND
    mred_limit: Optional[float] = None      # None disables; from_dict defaults it to MRED_LIMIT
    patches: List[Tuple[str, str, str]] = field(default_factory=list)   # (file name, old text, new text) on private copies
    quality_attrs: Dict[str, Any] = field(default_factory=dict)   # axc_* attributes inserted on the relaxed wire of the
                              # private annotated copy: {"format": "sm16q9", "quality": "wce<=26;...", "plugin": "x.py", "seed": 1}
    search_dirs: List[Path] = field(default_factory=list)          # where relative plugin / stimulus paths are looked up
    stimulus: Optional[str] = None          # overrides axc_stimulus
    plugin: Optional[str] = None            # overrides axc_plugin
    seed: Optional[int] = None              # overrides axc_seed
    samples: int = 1000                     # default random stimulus length (axc_samples overrides)
    signed: bool = False                    # Verilog-signed relaxed wire (selects the legacy MRED reference)
    clock: Optional[str] = None             # explicit clock / reset ports (axc_clock / axc_reset attributes win)
    reset: Optional[str] = None
    reset_active_low: Optional[bool] = None
    dont_care: List[str] = field(default_factory=list)   # top outputs neither relaxed nor checked for control
    relax_internal: List[str] = field(default_factory=list)   # "module.wire": also relaxed in every instance; the
                              # error is still measured on relax_wire; "module.wire|<axc_quality>": a site with
                              # its own limits, measured on the wire
    precise_internal: List[str] = field(default_factory=list)   # "module.wire": kept exact with its fan-in
    exact_wires: List[str] = field(default_factory=list)   # Cone wire names ("inst.wire"): stay in the Cone, but the
                              # adder / multiplier driving them is not a site and the wire takes only the exact msb trim
    exact_kinds: List[str] = field(default_factory=list)   # site kinds kept exact in the Cone (e.g. "cmp")
    through_registers: bool = True    # arithmetic behind internal registers may be approximated when the run
                              # asks for it (RunConfig.through_registers)
    signals: Optional[List[Any]] = None   # RelaxedSignal list of annotated sources; relax_wire/bound: the first bounded
    annotated: bool = False   # sources already carry (* axc_relax *) / (* axc_precise *); do not insert attributes.
                              # bound/metric then override the attribute values in the Cone metadata.

    def __post_init__(self) -> None:
        self.files = [Path(f) for f in self.files]
        self.search_dirs = [Path(d) for d in self.search_dirs]
        self.name = self.name or self.id

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DesignSpec":
        """Spec from a benchmark-style dict; unknown keys are ignored, MED/MRED limits default when absent."""
        names = {f.name for f in dataclasses.fields(cls)}
        kw = {k: v for k, v in d.items() if k in names}
        kw["med_limit"] = d["med_limit"] if "med_limit" in d else float(d["bound"]) * MED_FRACTION_OF_BOUND
        kw["mred_limit"] = d["mred_limit"] if "mred_limit" in d else MRED_LIMIT
        return cls(**kw)


def annotate_verilog(
    input_files: List[Path],
    output_dir: Path,
    top_module: str,
    relax_wire: str,
    precise_signals: List[str],
    bound: float,
    metric: str = "wce",
    attrs: Optional[Dict[str, Any]] = None,
    clock: Optional[str] = None,
    reset: Optional[str] = None,
    reset_active_low: Optional[bool] = None,
    internal: Sequence[str] = (),
    dont_care: Sequence[str] = (),
    precise_internal: Sequence[str] = (),
) -> List[Path]:
    """Insert IEEE Verilog attributes (* axc_relax *) and (* axc_precise *) into design files.

    internal: "module.wire" relaxed in every instance of module (a region: its error is measured on relax_wire), or
    "module.wire|<axc_quality>" a site with its own limits (measured on the wire, in every instance).
    precise_internal: "module.wire" kept exact (with its whole fan-in) in every instance of module."""
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_files: List[Path] = []

    extra = ""
    for k, v in (attrs or {}).items():
        k = k if k.startswith("axc_") else f"axc_{k}"
        extra += f', {k}={v}' if isinstance(v, (int, float)) and not isinstance(v, bool) else f', {k}="{v}"'
    attr_relax = f'(* axc_relax, axc_metric="{metric.lower()}", axc_bound={int(bound)}{extra} *) '

    def port_attr(name: str) -> str:
        roles = []
        if name in precise_signals:
            roles.append("axc_precise")
        if name == clock:
            roles.append("axc_clock")
        if name == reset:
            roles.append('axc_reset="low"' if reset_active_low else "axc_reset")
        return f"(* {', '.join(roles)} *) "

    found = {item: 0 for item in [*internal, *precise_internal]}
    for fpath in input_files:
        content = fpath.read_text(encoding="utf-8", errors="ignore")
        modified = content

        # Target the top module specifically if present in this file
        top_m = re.search(rf"\bmodule\s+{re.escape(top_module)}\b.*?\bendmodule\b", modified, re.DOTALL)
        if top_m:
            top_block = top_m.group(0)
            pat_out = rf"(?m)^([ \t]*)output\s+((?:(?:reg|wire|logic)\s+)?(?:signed\s+)?(?:\[[^\]]+\]\s*)?{re.escape(relax_wire)}\b)"
            if re.search(pat_out, top_block):
                new_top = re.sub(pat_out, rf"\g<1>{attr_relax}output \g<2>", top_block, count=1)
            else:
                pat_wire = rf"(?m)^([ \t]*)wire\s+((?:\[[^\]]+\]\s*)?{re.escape(relax_wire)}\b)"
                if re.search(pat_wire, top_block):
                    new_top = re.sub(pat_wire, rf"\g<1>{attr_relax}wire \g<2>", top_block, count=1)
                else:
                    pat_any = rf"\boutput\s+((?:(?:reg|wire|logic)\s+)?(?:signed\s+)?(?:\[[^\]]+\]\s*)?{re.escape(relax_wire)}\b)"
                    new_top = re.sub(pat_any, rf"{attr_relax}output \g<1>", top_block, count=1)

            for p_sig in list(dict.fromkeys([*precise_signals, *(n for n in (clock, reset) if n)])):
                attr_p = port_attr(p_sig)
                pat_in = rf"(?m)^([ \t]*)input\s+((?:\[[^\]]+\]\s*)?{re.escape(p_sig)}\b)"
                if re.search(pat_in, new_top):
                    new_top = re.sub(pat_in, lambda m: f"{m.group(1)}{attr_p}input {m.group(2)}", new_top, count=1)
                else:
                    pat_in_any = rf"\binput\s+((?:\[[^\]]+\]\s*)?{re.escape(p_sig)}\b)"
                    new_top = re.sub(pat_in_any, lambda m: f"{attr_p}input {m.group(1)}", new_top, count=1)

            for name in dont_care:
                pat_dc = rf"\boutput\s+((?:reg\s+|wire\s+)?(?:signed\s+)?(?:\[[^\]]+\]\s*)?{re.escape(name)}\b)"
                new_top, k = re.subn(pat_dc, r"(* axc_dont_care *) output \g<1>", new_top, count=1)
                if not k:
                    raise ValueError(f"don't-care output '{name}' is not an output of {top_module}")
            modified = modified[:top_m.start()] + new_top + modified[top_m.end():]
        for item in internal:
            site, _, quality = item.partition("|")
            mod, wire = site.split(".", 1)
            attr = "axc_relax, axc_internal" + (f', axc_quality="{quality.strip()}"' if quality.strip() else "")
            modified, n = _annotate_internal(modified, mod, wire, attr)
            found[item] += n
        for item in precise_internal:
            mod, wire = item.split(".", 1)
            modified, n = _annotate_internal(modified, mod, wire, "axc_precise")
            found[item] += n

        out_path = output_dir / fpath.name
        out_path.write_text(modified, encoding="utf-8")
        annotated_files.append(out_path)
    missing = [k for k, n in found.items() if not n]
    if missing:
        raise ValueError(f"internal annotated wire(s) not declared in their module: {', '.join(missing)}")
    return annotated_files


def _with_goal_metric(sig: Any, metric: str, bench: Dict[str, Any]) -> Any:
    """The signal measured in the goal's metric, normalized by its own limit in that metric (nerr = error / bound).
    A WCE bound stays the bound of a WCE goal; for another metric the signal's axc_quality limit is used, the
    output's from the benchmark quality; without one the annotated bound is kept."""
    if metric.lower() == "wce":
        return dataclasses.replace(sig, metric="WCE")
    cons = (sig.quality or {}).get("constraints") or []
    qtext = str((bench.get("quality_attrs") or {}).get("quality") or "").strip()
    if not cons and sig.kind == "output" and qtext:
        cons = [{"metric": c.metric, "op": c.op, "threshold": c.threshold} for c in QualitySpec.parse(qtext, sig.name).constraints]
    thr = next((float(c["threshold"]) for c in cons if c.get("metric") == metric.lower() and c.get("op") in ("<=", "<")), None)
    return dataclasses.replace(sig, metric=metric.upper(), bound=sig.bound if thr is None else thr)


def _annotate_internal(text: str, module: str, wire: str, attr: str = "axc_relax, axc_internal") -> Tuple[str, int]:
    """(* attr *) on the declaration of wire in every definition of module."""
    count, out, pos = 0, [], 0
    decl = re.compile(rf"(?m)^([ \t]*)((?:output(?:\s+(?:wire|reg))?|wire|reg)(?![\w$])\s*(?:signed\s*)?"
                      rf"(?:\[[^\]]+\]\s*)?{re.escape(wire)}\b)")
    for m in re.finditer(rf"\bmodule\s+{re.escape(module)}\b.*?\bendmodule\b", text, re.DOTALL):
        block, k = decl.subn(lambda d: f"{d.group(1)}(* {attr} *) {d.group(2)}", m.group(0), count=1)
        out += [text[pos:m.start()], block]
        pos, count = m.end(), count + k
    return "".join(out) + text[pos:], count


def _patched_files(spec: DesignSpec, work: Path) -> List[Path]:
    """Apply spec.patches to private copies of the sources (originals untouched)."""
    if not spec.patches:
        return list(spec.files)
    out_dir = work / "patched_rtl"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for f in spec.files:
        txt = f.read_text(encoding="utf-8", errors="ignore")
        for name, old, new in spec.patches:
            if f.name == name:
                if old not in txt:
                    raise RuntimeError(f"RTL patch for {spec.id} does not apply to {name}: {old!r}")
                txt = txt.replace(old, new)
        dst = out_dir / f.name
        dst.write_text(txt, encoding="utf-8")
        files.append(dst)
    logger.info("Applied %d RTL patch(es) for %s", len(spec.patches), spec.id)
    return files


@yosys_serialized
def _top_ports(files: List[Path], top: str, clock: Optional[str] = None, reset: Optional[str] = None,
               reset_active_low: Optional[bool] = None, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Top-level ports of the exact design, with clock/reset split out."""
    d = ys.Design()
    ys.run_pass(" ".join(f"read_verilog -sv {f};" for f in files) + f" hierarchy -top {top}", d)
    mod = d.top_module()
    ins = [(w.name.str().lstrip("\\"), w.width) for w in mod.wires_.values() if w.port_input]
    outs = [(w.name.str().lstrip("\\"), w.width) for w in mod.wires_.values() if w.port_output]
    cr = resolve_clock_reset([{"name": n, "width": w} for n, w in ins], meta or {}, clock, reset, reset_active_low)
    clk, rst = cr["clk"], cr["rst"]
    data_ins = [(n, w) for n, w in ins if n not in (clk, rst)]
    return {"inputs": data_ins, "outputs": outs, "clk": clk, "rst": rst,
            "rst_active_low": bool(rst and cr["rst_active_low"]), "all_inputs": ins}


def _with_meta_ports(ports: Dict[str, Any], meta: Dict[str, Any], clock: Optional[str], reset: Optional[str],
                     reset_active_low: Optional[bool]) -> Dict[str, Any]:
    """Re-resolve clock / reset once the cone metadata (axc_clock / axc_reset) is known. Pure Python: the Yosys"""
    if not (meta.get("clock") or meta.get("reset")):
        return ports
    ins = ports["all_inputs"]
    cr = resolve_clock_reset([{"name": n, "width": w} for n, w in ins], meta, clock, reset, reset_active_low)
    clk, rst = cr["clk"], cr["rst"]
    return {**ports, "inputs": [(n, w) for n, w in ins if n not in (clk, rst)], "clk": clk, "rst": rst,
            "rst_active_low": bool(rst and cr["rst_active_low"])}


def _normalize_rtl(src: Path, top: str, out: Path) -> Path:
    """Yosys-normalized netlist (proc; flatten) with synthesis semantics."""
    lib = "read_verilog -lib +/xilinx/cells_sim.v; " if any(
        p in src.read_text(errors="ignore") for p in ("LUT1", "LUT2", "LUT3", "LUT4", "LUT5", "LUT6", "CARRY4", "FDRE")) else ""
    ckey = cache.make_key("norm", [src], top=top, lib=bool(lib))
    hit = cache.load("norm", ckey)
    if hit is not None and cache.restore(hit[1], "norm.v", out):
        return out
    cmd = (f"{lib}read_verilog -sv {src}; hierarchy -check -top {top}; setattr -unset keep_hierarchy; "
           f"proc; flatten; opt_clean; write_verilog -noattr {out}")
    res = subprocess.run(yosys_cmd() + ["-q", "-p", cmd], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Yosys normalization of {src.name} failed: {res.stderr[-1500:]}")
    cache.save("norm", ckey, True, {"norm.v": out})
    return out


@yosys_serialized
def _reintegrate(bench: Dict[str, Any], bench_work: Path, shell_v: Path, cone_v: Path,
                 approx_cone_v: Path, final_approx_top_v: Path) -> None:
    """Stitch an approximate Cone back into the top shell, writing final_approx_top_v."""
    top_mod = bench["top"]
    if not (shell_v.exists() and cone_v.exists()):
        shutil.copy(approx_cone_v, final_approx_top_v)
        return
    if len(bench["files"]) == 1:
        Reintegrator(top_shell_path=shell_v, approx_cone_path=approx_cone_v,
                     extracted_cone_path=cone_v).reintegrate(out_final_path=final_approx_top_v, flatten=False)
        return
    # Multi-file design: keep original untouched submodules (memory/DSP behavioral primitives)
    untouched = [f.read_text(encoding="utf-8", errors="ignore") for f in bench["files"]
                 if not re.search(rf"\bmodule\s+{top_mod}\b", f.read_text(encoding="utf-8", errors="ignore"))]
    d_shell = ys.Design()
    ys.run_pass(f"read_verilog {shell_v}", d_shell)
    shell_top_only = bench_work / ".tmp_shell_top_only.v"
    ys.run_pass(f"select -module {top_mod}; write_verilog -selected {shell_top_only}; select -clear", d_shell)
    extra = []
    d_approx = ys.Design()
    ys.run_pass(f"read_verilog -sv {approx_cone_v}", d_approx)
    approx_mods = set(m.str().lstrip("\\") for m in d_approx.modules_.keys())
    d_extracted = ys.Design()
    ys.run_pass(f"read_verilog -sv {cone_v}", d_extracted)
    missing = set(m.str().lstrip("\\") for m in d_extracted.modules_.keys()) - approx_mods
    if missing:
        tmp = bench_work / ".tmp_extra_cones.v"
        sel = " ".join(f"\\{m}" for m in sorted(missing))
        ys.run_pass(f"select {sel}; write_verilog -selected {tmp}; select -clear", d_extracted)
        if tmp.exists():
            extra.append(tmp.read_text(encoding="utf-8", errors="ignore"))
            tmp.unlink()
    parts = untouched + extra + [shell_top_only.read_text(encoding="utf-8", errors="ignore"),
                                 approx_cone_v.read_text(encoding="utf-8", errors="ignore")]
    final_approx_top_v.write_text("\n\n".join(parts), encoding="utf-8")
    shell_top_only.unlink(missing_ok=True)


def _formal_control(exact_top_v: Path, approx_top_v: Path, meta_json: Optional[Path],
                    timeout: int = FORMAL_TIMEOUT_S) -> str:
    try:
        return FormalControlVerifier(exact_vlog=exact_top_v, approx_vlog=approx_top_v, meta_json=meta_json,
                                     timeout=timeout).verify().get("status", "ERROR")
    except Exception as exc:
        logger.warning("Formal control check error: %s", exc)
        return "ERROR"


def _formal_checks(exact_top_v: Path, approx_top_v: Path, cone_v: Path, approx_cone_v: Path,
                   meta_json: Optional[Path], top_mod: str, check_wce: bool = True,
                   timeout: int = FORMAL_TIMEOUT_S) -> Tuple[str, str]:
    """Yosys SAT: control-output equivalence of the tops, WCE bound of the cones."""
    ctrl = _formal_control(exact_top_v, approx_top_v, meta_json, timeout)
    if not check_wce:
        return ctrl, "N/A (metric is not a worst-case bound)"
    meta = json.loads(Path(meta_json).read_text()) if meta_json and Path(meta_json).exists() else {}
    if any(sig.get("internal") and sig.get("kind", "region") == "region" for sig in meta.get("relaxed_signals") or []):
        return ctrl, "N/A (internal relaxed wires: errors measured on the application stream)"
    try:
        wce = FormalWceVerifier(exact_cone_vlog=cone_v, approx_cone_vlog=approx_cone_v, meta_json=meta_json,
                                timeout=timeout, signed_outputs="sub" in top_mod.lower()).verify().get("status", "ERROR")
    except Exception as exc:
        logger.warning("Formal WCE check error: %s", exc)
        wce = "ERROR"
    return ctrl, wce


def _util(res: Dict[str, Any], power: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "luts": res["total_luts"],
        "ffs": res["ffs"],
        "dsps": res["dsps"],
        "brams": res.get("brams", 0),
        "ramb36": res.get("ramb36", 0),
        "ramb18": res.get("ramb18", 0),
        "carry4": res["carry4"],
        "muxf": res.get("muxf", 0),
        "lut_util_pct": res["lut_utilization_pct"],
        "ff_util_pct": res["ff_utilization_pct"],
        "dsp_util_pct": res.get("dsp_utilization_pct", 0.0),
        "bram_util_pct": res.get("bram_utilization_pct", 0.0),
        "dynamic_power_mw": power["dynamic_power_mw"],
        "power_breakdown": power["breakdown"],
        "primitives": dict(res.get("cells_by_type") or {}),
    }


def _pct_saved(a: float, b: float) -> float:
    return round((a - b) / a * 100.0, 2) if a else 0.0


@dataclass
class Prepared:
    """One design ready for exploration: sources, Cone, stimulus and exact reference."""
    spec: DesignSpec
    bench: Dict[str, Any]
    work: Path
    app_dir: Path
    part: str
    exact_top_v: Path
    exact_map_v: Path
    exact_map_j: Path
    exact_res: Dict[str, Any]
    annotated_files: List[Path]
    cone_v: Path
    shell_v: Path
    cone_meta: Optional[Path]
    meta: Dict[str, Any]
    has_cone: bool
    through: Optional[Dict[str, Any]]
    ports: Dict[str, Any]
    evaluator: Any
    quality: QualitySpec
    vectors: List[Dict[str, int]]
    ctx: Dict[str, Any]
    sim_kw: Dict[str, Any]
    skip: int
    exact_sim: Dict[str, Any]
    signals: List[Any] = field(default_factory=list)       # RelaxedSignal list when several points are measured
    evaluators: Dict[str, Any] = field(default_factory=dict)

    @property
    def multi(self) -> bool:
        return bool(self.signals)

    @property
    def top(self) -> str:
        return self.spec.top

    @property
    def exact_cone(self) -> Path:
        """Exact Cone as the search evaluates it, else the extracted Cone."""
        p = self.work / "explore" / "main" / "cone" / "exact_cone_clean.v"
        return p if p.exists() else self.cone_v


def _prepare(spec: DesignSpec, estimator: FpgaEstimator, cfg: RunConfig, work_dir: Union[str, Path],
             evaluator: Any) -> Prepared:
    """Synthesize the exact design, extract the Cone, build the stimulus and the exact reference outputs."""
    bench = dataclasses.asdict(spec)
    top_mod = spec.top
    part = FPGA_PARTS.get(getattr(estimator, "device", FPGA_DEVICE), FPGA_PART)
    logger.info("=" * 80)
    logger.info("Design: %s (%s) on %s | jobs: %d", spec.name, spec.id, part, cfg.jobs)
    logger.info("=" * 80)

    work = Path(work_dir)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    bench["files"] = _patched_files(spec, work)

    exact_top_v = work / "exact_baseline_top.v"
    exact_top_v.write_text("\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in bench["files"]), encoding="utf-8")
    ports = _top_ports(bench["files"], top_mod, bench["clock"], bench["reset"], bench["reset_active_low"])
    app_dir = work / "app"
    app_dir.mkdir(parents=True, exist_ok=True)

    logger.info("[Prepare] synthesis of the exact design, Cone extraction")
    exact_map_v, exact_map_j = work / "exact_mapped.v", work / "exact_mapped.json"
    pre = ThreadPoolExecutor(max_workers=2 if cfg.jobs > 1 else 1)
    f_synth = pre.submit(estimator.evaluate_netlist, exact_top_v, top_module=top_mod, work_dir=work,
                         out_mapped_vlog=exact_map_v, out_mapped_json=exact_map_j)

    annotated_dir = work / "annotated_rtl"
    if bench["annotated"]:
        annotated_dir.mkdir(parents=True, exist_ok=True)
        annotated_files = []
        for f in bench["files"]:
            shutil.copy(f, annotated_dir / f.name)
            annotated_files.append(annotated_dir / f.name)
    else:
        annotated_files = annotate_verilog(
            input_files=bench["files"], output_dir=annotated_dir, top_module=top_mod, relax_wire=bench["relax_wire"],
            precise_signals=bench["precise_signals"], bound=bench["bound"], metric=bench["metric"],
            attrs=bench["quality_attrs"], clock=bench["clock"], reset=bench["reset"],
            reset_active_low=bench["reset_active_low"], internal=bench.get("relax_internal") or (),
            dont_care=bench.get("dont_care") or (), precise_internal=bench.get("precise_internal") or ())

    cone_v, shell_v, meta_json = work / "extracted_cone.v", work / "top_shell.v", work / "cone_meta.json"
    through = bool(spec.through_registers and cfg.through_registers)

    def extract(thr: bool) -> Dict[str, Any]:
        return ConeExtractor(annotated_files, top_module=top_mod, through_registers=thr,
                             fold_resets=bool(bench.get("relax_internal"))).extract_safe_cone(
            submod_tag=f"{top_mod}_axc_cone_0", out_submod_path=cone_v, out_top_path=shell_v, out_meta_path=meta_json)

    def free_arith() -> bool:
        """Some arithmetic site of the Cone is open to the search (exact_wires drivers do not count)."""
        if not any(t in ARITH for t in meta.get("cell_types") or {}):
            return False
        if not (spec.exact_wires or spec.exact_kinds) or not cone_v.exists():
            return True
        from axfpga.explore.ops import list_sites
        from axfpga.operators import core
        _, m = core.load(str(cone_v), meta["submodule_module"])
        return any(x["kind"] not in ("wire", "out") for x in list_sites(m, None))

    meta = extract(through)
    if not through and spec.through_registers and not free_arith():
        logger.info("the Cone holds no arithmetic: the arithmetic behind internal registers is searched too")
        through = True
        meta = extract(True)
    logger.info("Cone extraction status: %s | Safe cells: %d", meta.get("status"), len(meta.get("safe_cells", [])))
    measured = [s for s in meta.get("relaxed_signals") or [] if s.get("kind") in ("output", "internal")]
    if bench["annotated"] and len(measured) == 1:
        measured[0]["bound"] = bench["bound"]    # the spec (attribute or --bound) is the single source of the budget
        meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    has_cone = (cone_v.exists() and len(meta.get("safe_cells", [])) > 0
                and meta.get("status") not in ("NO_RELAX_SIGNALS", "TAINTED_EMPTY_SAFE_SET"))
    if not has_cone:
        logger.warning("No safe cells extracted for %s (status: %s)", top_mod, meta.get("status"))

    ports = _with_meta_ports(ports, meta, bench["clock"], bench["reset"], bench["reset_active_low"])
    # sites with their own limits ("module.wire|<axc_quality>") are measured like pre-annotated internal wires
    sites = any("|" in str(x) for x in bench.get("relax_internal") or ())
    signals = signals_from_meta(meta) if bench["annotated"] or sites else []
    signals = [] if not signals or _single(signals) else signals
    goal_metric = goal_error(cfg.goal)
    if goal_metric:                        # the goal's metric wins over the annotated one
        bench["metric"] = goal_metric.upper()
        signals = [_with_goal_metric(s, goal_metric, bench) if s.kind != "fallback" else s for s in signals]
    evaluators: Dict[str, Any] = {}
    if signals:
        evaluators = _quality_evaluators(spec, bench, meta, ports, signals)
        for s in bounded(signals) if goal_metric and not GATE_ALL else ():
            evaluators[s.name]._quality = evaluators[s.name].quality.gating(_metric_key(s.metric), s.bound)
        evaluator = evaluator or stimulus_owner(evaluators)
        quality = evaluator.quality
    else:
        if evaluator is None:
            evaluator = _quality_evaluator(spec, bench, meta, ports)
        quality = _resolve_quality(evaluator, bench)
        if goal_metric and not GATE_ALL:
            quality = quality.gating(_metric_key(bench["metric"]), bench["bound"])
            evaluator._quality = quality
    vectors, ctx = evaluator.build_stimulus(spec.id)
    extra = [(port_name(x.name), x.width) for x in signals if x.kind == "internal"]
    sim_kw = dict(top=top_mod, inputs=ports["inputs"], outputs=list(ports["outputs"]) + extra, work_dir=app_dir,
                  clk=ports["clk"], rst=ports["rst"], rst_active_low=ports["rst_active_low"])

    def exact_reference() -> Dict[str, Any]:
        src = _sim_copy(signals, None, top_mod, exact_top_v, app_dir, "exact")
        norm = _normalize_rtl(src, top_mod, app_dir / "exact_norm.v")
        return run_vector_sim([norm], vectors=vectors, tag="app_exact", **sim_kw)

    f_sim = pre.submit(exact_reference) if cfg.jobs > 1 else None
    exact_res = f_synth.result()
    exact_sim = f_sim.result() if f_sim else exact_reference()
    pre.shutdown()
    logger.info("Exact: LUT=%d CARRY4=%d FF=%d MUXF=%d DSP=%d BRAM=%d", exact_res["total_luts"], exact_res["carry4"],
                exact_res["ffs"], exact_res.get("muxf", 0), exact_res["dsps"], exact_res["brams"])
    return Prepared(spec=spec, bench=bench, work=work, app_dir=app_dir, part=part, exact_top_v=exact_top_v,
                    exact_map_v=exact_map_v, exact_map_j=exact_map_j, exact_res=exact_res,
                    annotated_files=annotated_files, cone_v=cone_v, shell_v=shell_v,
                    cone_meta=meta_json if meta_json.exists() else None, meta=meta, has_cone=has_cone,
                    through=meta.get("through_registers") if through else None, ports=ports, evaluator=evaluator,
                    quality=quality, vectors=vectors, ctx=ctx, sim_kw=sim_kw, skip=16 if ports["clk"] else 0,
                    exact_sim=exact_sim, signals=signals, evaluators=evaluators)


def _metric_key(metric: Any) -> str:
    """Error key of an annotated metric name (WCE -> wce); WCE when not set."""
    return METRIC_KEY.get(str(metric or "WCE").upper(), "wce")


def _sim_copy(signals: List[Any], cone_module: Optional[str], top: str, top_v: Path, out_dir: Path, tag: str) -> Path:
    """Simulation-only copy with every measured internal wire as a top output; top_v itself when there is none."""
    internal = [x for x in signals if x.kind == "internal"]
    if not internal:
        return Path(top_v)
    v = Path(top_v)
    ports = {x.name: x.cone_ports[0] for x in internal if x.cone_ports}
    names = {x.name: x.name for x in internal if not x.cone_ports}
    if ports and cone_module and re.search(rf"\b{re.escape(cone_module)}\b", v.read_text(errors="ignore")):
        v = expose_cone_ports(v, top, cone_module, ports, Path(out_dir) / f"{tag}_ports.v")
    else:
        names.update({k: k for k in ports})
    if names:
        v = expose_wires(v, top, names, Path(out_dir) / f"{tag}_names.v")
    return v


def _point_errors(d: "Prepared", exact_rows, rows, stream: str, vectors) -> Tuple[Dict[str, Dict[str, float]], List[str],
                                                                                 List[Dict[str, Any]], Dict[str, Any]]:
    """Per-point errors, prefixed violations, constraint records and the headline signal's application metric."""
    per, fails, recs, app0 = {}, [], [], None
    head = _headline(d.signals)
    for x in d.signals:
        key = x.name
        if x.kind == "internal":             # the exposed port's values under the signal's own name
            exact_rows = [dict(r, **{key: r[port_name(key)]}) for r in exact_rows]
            rows = [dict(r, **{key: r[port_name(key)]}) for r in rows]
        ev = d.evaluators.get(x.name)
        if ev is None:
            fmt = NumberFormat("u").bind(x.width, key)
            per[x.name] = decoded_error_stats(fmt, exact_rows, rows, key, d.skip)
            continue
        errs = ev.error_stats(d.spec.id, exact_rows, rows, key, d.skip)
        app = ev.app_metrics_for(stream, vectors, exact_rows, rows, d.skip)
        f, r = ev.quality.evaluate(errs, None, app)
        per[x.name] = errs
        fails += [f"{x.name}: {m}" for m in f]
        recs += [dict(rr, signal=x.name) for rr in r]
        if x.name == head or app0 is None:
            app0 = app
    return per, fails, recs, app0


def _signals_record(d: "Prepared", m: Optional[Measurement]) -> Dict[str, Dict[str, Any]]:
    """Errors of every measured point of the selected design (zero for the exact design)."""
    out = {}
    for x in d.signals:
        e = (m.per_point.get(x.name) if m is not None else None) or {"wce": 0.0, "med": 0.0, "mred": 0.0, "er": 0.0}
        failed = m is not None and any(v.startswith(f"{x.name}: ") for v in m.violations)
        out[x.name] = {"kind": x.kind, "bound": x.bound, "metric": x.metric, "wce": float(e["wce"]),
                       "med": round(float(e["med"]), 4), "mred_pct": round(float(e["mred"]) * 100.0, 4),
                       "er": round(float(e["er"]), 4), "bias": round(float(e.get("bias", 0.0)), 6),
                       "pass": None if x.kind == "fallback" else not failed}
    return out


def _headline(signals) -> str:
    """Headline point: the first bounded output port, else the first bounded signal."""
    b = bounded(signals)
    return next((s.name for s in b if s.kind != "internal"), b[0].name)


def _multi_errs(d: "Prepared", per: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """The first bounded signal's errors under the usual keys, plus every point's and nerr."""
    first = _headline(d.signals)
    return {**per[first], **flat_errors(per, d.signals)}


def _power_vectors(d: Prepared) -> List[Dict[str, int]]:
    """The report's power stimulus: the application stream capped at POWER_CYCLES cycles."""
    return power_cap(d.evaluator.power_vectors(d.spec.id, d.vectors), POWER_CYCLES)


def _power_of(d: Prepared, map_v: Path, map_j: Path, tag: str, work_dir: Path,
              pvecs: Optional[List[Dict[str, int]]] = None) -> Dict[str, Any]:
    """Activity-based dynamic power of a mapped design on the power stimulus."""
    kw = dict(d.sim_kw, work_dir=work_dir, vcd=True, outputs=[o for o in d.sim_kw["outputs"] if not o[0].startswith("axm_")])
    ps = run_vector_sim([map_v], vectors=pvecs or _power_vectors(d), tag=tag, **kw)
    try:
        return estimate_dynamic_power(map_j, d.top, ps["vcd"], ps["cycles"], F_CLK_MHZ)
    finally:
        Path(ps["vcd"]).unlink(missing_ok=True)


ERROR_KEYS = ("wce", "med", "mred", "er")


def _netcheck(d: Prepared, cfg: RunConfig):
    """Errors of a mapped design on every input combination (seeded random inputs above cfg.check_bits), checked
    against each bounded output's constraints; None for designs the netlist simulator does not cover."""
    if cfg.check_bits <= 0 and cfg.check_samples <= 0:
        return None
    lock, state = threading.Lock(), {}

    def setup() -> Tuple[MappedNetlist, List[Tuple[OutputSpec, QualitySpec]]]:
        if d.ports["clk"]:
            raise Unsupported("sequential design")
        outs = dict(d.ports["outputs"])
        if d.multi:
            pairs = []
            for x in bounded(d.signals):
                if x.kind != "output" or len(x.instances) > 1 or x.name not in outs:
                    raise Unsupported(f"{x.name} is not a top output")
                ev = d.evaluators[x.name]
                pairs.append((x.name, ev))
        else:
            wire = d.bench["relax_wire"]
            if wire not in outs:
                raise Unsupported(f"{wire} is not a top output")
            pairs = [(wire, d.evaluator)]
        specs = [(OutputSpec(n, ev.fmt, bool(getattr(ev, "legacy_modular", False) or ev.fmt.wrap), bool(getattr(ev, "signed", False) or ev.fmt.wrap)),
                  ev.quality) for n, ev in pairs]
        return MappedNetlist(d.exact_map_j, d.top), specs

    def run(map_j: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        with lock:
            if "exact" not in state:
                try:
                    state["exact"] = setup()
                except (Unsupported, KeyError, AttributeError) as exc:
                    state["exact"] = None
                    state["why"] = f"netlist check not run: {exc}"
                    logger.info("[Check] %s", state["why"])
        if state["exact"] is None:
            return None, state["why"]
        exact, specs = state["exact"]
        try:
            errs = check_errors(exact, MappedNetlist(map_j, d.top), [s for s, _ in specs], cfg.check_bits,
                                cfg.check_samples, cfg.seed)
        except Unsupported as exc:
            return None, f"netlist check not run: {exc}"
        viol, ratio = [], 1.0
        for s, q in specs:
            for c in q.ordered():
                v = errs[s.name].get(c.metric)
                if c.metric not in ERROR_KEYS or not q.gates(c.metric) or c.holds(v):
                    continue
                viol.append((f"{s.name}: " if d.multi else "") + q._message(c, v, None))
                if c.op == "<=" and v:
                    ratio = min(ratio, c.threshold / v)
        check = next(iter(errs.values()))["check"]
        return {"check": check, "errors": errs, "violations": viol, "ratio": ratio}, None
    return run


def _checked(d: Prepared, m: Measurement, nc: Optional[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Errors of a measurement with the netlist check folded in: its WCE when larger, its MED/MRED/ER (more inputs)."""
    def merge(e: Dict[str, float], c: Dict[str, Any]) -> Dict[str, float]:
        return dict(e, wce=max(float(e["wce"]), float(c["wce"])), med=c["med"], mred=c["mred"], er=c["er"])
    if not nc:
        return m.errs, m.per_point
    if d.multi:
        per = {k: merge(v, nc["errors"][k]) if k in nc["errors"] else v for k, v in m.per_point.items()}
        return _multi_errs(d, per), per
    return merge(m.errs, next(iter(nc["errors"].values()))), m.per_point


def _tools(d: Prepared, estimator: FpgaEstimator, cfg: RunConfig) -> Tools:
    """The synthesis, simulation and proof steps of the acceptance gates for one prepared design."""
    wire, ev = d.bench["relax_wire"], d.evaluator
    ho_cache: Dict[str, Any] = {}
    wce_metric = (any(str(x.metric).upper() == "WCE" for x in bounded(d.signals)) if d.multi
                  else str(d.bench["metric"]).upper() == "WCE")

    def synth(top_v: Path, map_v: Path, map_j: Path) -> Dict[str, Any]:
        # no wider DSP use than the exact design got, so a saving never comes from the DSP setting alone
        return estimator.evaluate_netlist(top_v, top_module=d.top, work_dir=d.work, out_mapped_vlog=map_v,
                                          out_mapped_json=map_j, dsp_level=d.exact_res.get("dsp_packing", "full"))

    def control_ok(top_v: Path) -> bool:
        res = MiterVerifier(exact_vlog=d.exact_top_v, approx_vlog=top_v, meta_json=d.cone_meta, num_cycles=1000,
                            enable_formal=False, sim_timeout=SIM_TIMEOUT_S).verify()
        return res.get("control_integrity") == "PASSED"

    def measure(top_v: Path, key: str) -> Measurement:
        src = _sim_copy(d.signals, d.meta.get("submodule_module"), d.top, top_v, d.app_dir, f"approx_{key}")
        norm = _normalize_rtl(src, d.top, d.app_dir / f"approx_norm_{key}.v")
        out = run_vector_sim([norm], vectors=d.vectors, tag=f"app_approx_{key}", **d.sim_kw)["outputs"]
        if d.multi:
            per, fails, recs, app = _point_errors(d, d.exact_sim["outputs"], out, SEED_TUNING, d.vectors)
            return Measurement(_multi_errs(d, per), app, fails, recs, out, per_point=per)
        errs = ev.error_stats(d.spec.id, d.exact_sim["outputs"], out, wire, d.skip)
        app = ev.app_metrics(d.spec.id, d.vectors, d.exact_sim["outputs"], out, relax_wire=wire, skip=d.skip)
        fails, recs = d.quality.evaluate(errs, None, app)
        return Measurement(errs, app, fails, recs, out)

    def heldout(top_v: Path, sim_out: Any, key: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if not hasattr(ev, "build_heldout"):
            return None, "evaluator provides no held-out stream"
        if d.multi:
            try:
                h = _heldout_multi(d, top_v, sim_out, key, ho_cache)
            except Exception as exc:
                logger.warning("Held-out gate failed: %s", exc)
                return None, f"held-out gate could not be evaluated: {exc}"[:300]
            return (h, None) if h is not None else (None, "evaluator provides no held-out stream")
        try:
            h = _heldout(ev, d.quality, d.spec.id, wire, d.skip, d.vectors, d.exact_sim["outputs"], sim_out,
                         d.app_dir / "exact_norm.v", top_v, d.top, d.sim_kw, cache=ho_cache, tag=f"heldout_{key}")
        except Exception as exc:                  # cannot be evaluated: do not lose the candidate, but say so
            logger.warning("Held-out gate failed: %s", exc)
            return None, f"held-out gate could not be evaluated: {exc}"[:300]
        return (h, None) if h is not None else (None, "evaluator provides no held-out stream")

    def prove(top_v: Path, cone_a: Optional[Path]) -> Tuple[str, str]:
        if cone_a is None:
            return _formal_control(d.exact_top_v, top_v, d.cone_meta, cfg.formal_timeout_s), NO_CONE_PROOF
        return _formal_checks(d.exact_top_v, top_v, d.exact_cone, cone_a, d.cone_meta, d.top, check_wce=wce_metric,
                              timeout=cfg.formal_timeout_s)

    pvecs = _power_vectors(d) if goal_cost(cfg.goal) == "power_mw" else None

    def power(map_v: Path, map_j: Path, tag: str) -> Optional[float]:
        try:
            return _power_of(d, map_v, map_j, f"gate_pwr_{tag}", d.work / "power", pvecs)["dynamic_power_mw"]
        except Exception as exc:
            logger.warning("power of %s unavailable: %s", tag, str(exc)[:200])
            return None

    return Tools(synth=synth, control_ok=control_ok, measure=measure, heldout=heldout, prove=prove if cfg.prove else None,
                 power=power, netcheck=_netcheck(d, cfg))


def run_design(spec: Union[DesignSpec, Dict[str, Any]], estimator: FpgaEstimator, config: Optional[RunConfig] = None, *,
               work_dir: Union[str, Path], evaluator: Any = None,
               cone_estimator: Optional[FpgaEstimator] = None) -> Dict[str, Any]:
    """Prepare, explore, select, verify and report one design."""
    if not isinstance(spec, DesignSpec):
        spec = DesignSpec.from_dict(spec)
    cfg = config or RunConfig.from_env()
    keys = {"AXFPGA_EXACT_WIRES": spec.exact_wires, "AXFPGA_EXACT_KINDS": spec.exact_kinds}
    prev = {k: os.environ.get(k) for k in keys}
    os.environ.update({k: ",".join(v) for k, v in keys.items()})   # read by ops.list_sites, also in subprocesses
    try:
        return _run_design(spec, estimator, cfg, work_dir, evaluator, cone_estimator)
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _run_design(spec, estimator, cfg, work_dir, evaluator, cone_estimator) -> Dict[str, Any]:
    d = _prepare(spec, estimator, cfg, work_dir, evaluator)
    acc = Acceptance(d.exact_res, _tools(d, estimator, cfg), cfg.goal, cfg.depth_slack)
    attempts: List[Attempt] = []
    cone_est = cone_estimator or FpgaEstimator(family="xc7", device=FPGA_DEVICE, nodsp=getattr(estimator, "nodsp", False))
    exact_power = acc.tools.power(d.exact_map_v, d.exact_map_j, "exact") if goal_cost(cfg.goal) == "power_mw" else 0.0
    if exact_power is None:
        accepted, fallback_reason, exploration = None, "the power of the exact design could not be estimated", None
    else:
        if goal_cost(cfg.goal) == "power_mw":
            acc.exact_res = dict(d.exact_res, power_mw=exact_power)
        msb_a, msb_info = None, None
        if cfg.msb_stage:
            msb_a, msb_info = _msb_stage(d, acc, attempts)
            if cfg.techniques and "msb" in cfg.techniques:
                cfg = dataclasses.replace(cfg, techniques=tuple(t for t in cfg.techniques if t != "msb"))
            if msb_a is not None:
                d.cone_v = msb_a.cone_v                      # the search starts from the trimmed Cone
                acc.exact_res = dict(msb_a.res)                 # stage 2 must save beyond the trimmed design
        accepted, fallback_reason, exploration = _explore_stage(d, cfg, acc, estimator, cone_est, attempts)
        if msb_a is not None and accepted is None:
            logger.info("[msb stage] no approximation beats the trimmed design: it is the result")
            accepted, fallback_reason = acc.prove(msb_a), None
            msb_info["result"] = "trimmed design kept"
    rec = _report(d, estimator, cfg, accepted, fallback_reason, exploration, attempts)
    if cfg.msb_stage:
        rec["msb_stage"] = msb_info
    return rec


def _wire_ors(d: Prepared, top_v: Path, inst: str, names: List[str], vectors, work: Path, tag: str) -> Dict[str, int]:
    """OR of every value each Cone wire takes in one simulation of top_v (the Cone an instance named inst)."""
    pts = {n: f"{inst}.{n}" for n in names}
    exposed, found = expose_existing(top_v, d.top, pts, work / f"{tag}_ranges.v")
    if not found:
        return {}
    kw = dict(d.sim_kw, outputs=[(port_name(p), w) for p, w in found.items()], work_dir=work)
    # the exposed copy is already elaborated and flattened by Yosys: simulated as is (no second normalization)
    rows = run_vector_sim([exposed], vectors=vectors, tag=f"msb_{tag}", **kw)["outputs"]
    return msb.or_values(rows, {p: port_name(p) for p in found}, d.skip)


def _zero_error(m: Optional[Dict[str, Any]], per: Optional[Dict[str, Dict[str, float]]] = None) -> bool:
    """Every measured point has WCE 0."""
    if m is None:
        return False
    if per:
        return all(float(e.get("wce", 1)) == 0 for e in per.values())
    return float(m.get("wce", 1)) == 0


def _msb_stage(d: Prepared, acc: Acceptance, attempts: List[Attempt]) -> Tuple[Optional[Attempt], Dict[str, Any]]:
    """Exact range trimming of every Cone wire: the MSBs never set on the selection stream are tied to 0, checked on
    the whole design (error 0 on the selection and held-out streams; bits given back where the held-out stream needs
    them). Returns the passed attempt of the trimmed design, or None."""
    t0 = time.time()
    info: Dict[str, Any] = {"depths": {}, "given_back": {}, "rounds": 0, "result": None, "exact": figures(d.exact_res)}
    if not (d.has_cone and d.shell_v.exists()):
        info["result"] = "no Cone"
        return None, info
    work = d.work / "msb_stage"
    work.mkdir(parents=True, exist_ok=True)
    module = d.meta.get("submodule_module") or f"{d.top}_{d.top}_axc_cone_0"
    inst = d.meta.get("submodule_instance") or module
    try:
        sites = msb.msb_sites(list_cone_sites(d.cone_v, module, None, work / "sites", parts=1 << 20, gate_sites="off"))
        exact_top = work / "exact_reintegrated.v"
        _reintegrate(d.bench, work, d.shell_v, d.cone_v, d.cone_v, exact_top)
        names = sorted({n for s in sites for n in msb.members(s)})
        ors = _wire_ors(d, exact_top, inst, names, d.vectors, work, "tuning")
    except Exception as exc:
        logger.warning("[msb stage] range measurement failed: %s", exc)
        info["result"] = f"range measurement failed: {exc}"[:300]
        return None, info
    depths = msb.trim_depths(sites, ors)
    info.update(sites=len(sites), measured=len(ors))
    logger.info("[msb stage] %d wire site(s), %d measured, %d trimmed (%d bits)", len(sites), len(ors), len(depths),
                sum(depths.values()))
    given: Dict[str, int] = {}
    passed: Optional[Attempt] = None
    guarded = False
    for rnd in range(4):
        info["rounds"] = rnd + 1
        if not depths:
            info["result"] = "nothing to trim"
            break
        vdir = work / f"round{rnd}"
        try:
            cone_t = msb.apply_to_cone(d.cone_v, module, msb.genome(depths), vdir)
            shutil.copy(cone_t, vdir / "msb_cone.v")
            top_t = vdir / "final_top.v"
            _reintegrate(d.bench, vdir, d.shell_v, d.cone_v, vdir / "msb_cone.v", top_t)
        except Exception as exc:
            info["result"] = f"trimming failed: {exc}"[:300]
            break
        a = acc.check(top_t, f"msb stage: {len(depths)} wire(s), {sum(depths.values())} bits", "msb", vdir,
                      f"msb_{rnd}", vdir / "msb_cone.v", info={"technique": "msb_stage", "genome": msb.genome(depths)})
        attempts.append(a)
        if a.gate == "savings":
            info["result"] = f"no savings: {a.reason}"[:300]
            break
        tuned = a.measured.errs if a.measured is not None else None
        if not _zero_error(tuned, a.measured.per_point if a.measured is not None else None):
            info["result"] = f"not exact on the selection stream ({a.reason or tuned})"[:300]
            logger.warning("[msb stage] %s", info["result"])
            break
        ho = a.heldout
        if ho is None or _zero_error(ho.get("errors"), ho.get("signals")):
            if a.outcome == PASSED:
                passed = a
                info["result"] = "trimmed" if ho is not None else "trimmed (no held-out stream)"
            else:
                info["result"] = f"rejected: {a.reason}"[:300]
            break
        built = d.evaluator.build_heldout(d.spec.id) if hasattr(d.evaluator, "build_heldout") else None
        if built is None:
            info["result"] = "held-out error but no held-out stream to measure"
            break
        h_ors = _wire_ors(d, exact_top, inst, names, built[0], work, f"heldout{rnd}")
        depths, back = msb.give_back(depths, sites, h_ors)
        for sid, b in back.items():
            given[sid] = given.get(sid, 0) + b
        logger.info("[msb stage] held-out error: %d bit(s) given back on %d site(s)", sum(back.values()), len(back))
        if not back and guarded:
            info["result"] = "held-out error not explained by the ranges"
            break
        if not back:                                     # no measured overflow: one guard bit back on every site
            for sid in depths:
                given[sid] = given.get(sid, 0) + 1
            depths = {sid: k - 1 for sid, k in depths.items() if k > 1}
            guarded = True
            info["guard_bit"] = True
            logger.info("[msb stage] held-out error not explained by the ranges: one guard bit on every site")
    info.update(depths=depths, given_back=given, bits=sum(depths.values()), bits_given_back=sum(given.values()),
                time_s=round(time.time() - t0, 1))
    if passed is not None:
        r = passed.res
        info["trimmed"] = {"luts": r["total_luts"], "carry4": r["carry4"], "muxf": r.get("muxf", 0), "ffs": r["ffs"],
                           "dsps": r["dsps"], "brams": r.get("brams", 0)}
        logger.info("[msb stage] LUT %d -> %d, CARRY4 %d -> %d, FF %d -> %d in %.0fs", d.exact_res["total_luts"],
                    r["total_luts"], d.exact_res["carry4"], r["carry4"], d.exact_res["ffs"], r["ffs"], info["time_s"])
    return passed, info


def _report(d: Prepared, estimator: FpgaEstimator, cfg: RunConfig, accepted: Optional[Attempt],
            fallback_reason: Optional[str], exploration: Optional[Dict[str, Any]],
            attempts: List[Attempt]) -> Dict[str, Any]:
    """Final netlists, error statistics, power and the result record."""
    bench, ev, wire, work = d.bench, d.evaluator, d.bench["relax_wire"], d.work
    exact_out = d.exact_sim["outputs"]
    final_top_v = work / "final_approx_top.v"
    approx_map_v, approx_map_j = work / "approx_mapped.v", work / "approx_mapped.json"
    fell_back = accepted is None
    if fell_back:
        logger.warning("Keeping exact design: %s", fallback_reason)
        src = (d.exact_top_v, d.exact_map_v, d.exact_map_j)
        approx_res, method = dict(d.exact_res), "exact (fallback)"
        errs = {"wce": 0.0, "med": 0.0, "mred": 0.0, "er": 0.0}
        app = ev.app_metrics(d.spec.id, d.vectors, exact_out, exact_out, relax_wire=wire, skip=d.skip)
        formal_ctrl = formal_wce = "N/A (exact design kept)"
        key = wire if not exact_out or wire in exact_out[0] else port_name(wire)     # an internal wire: its exposed port
        _, q_recs = d.quality.evaluate(ev.error_stats(d.spec.id, exact_out, exact_out, key, d.skip), None, app)
        heldout, heldout_reason, approx_out = None, "exact design kept; nothing to evaluate", exact_out
    else:
        m = accepted.measured
        src = (accepted.top_v, accepted.map_v, accepted.map_j)
        if accepted.cone_v is not None:
            shutil.copy(accepted.cone_v, work / "champion_approx_cone.v")
        approx_res, app, q_recs = accepted.res, m.app, m.quality
        errs, per = _checked(d, m, accepted.netcheck)
        if accepted.netcheck:
            m = dataclasses.replace(m, errs=errs, per_point=per)
        method = accepted.candidate + (f" [{accepted.variant}]" if accepted.variant in cfg.cone_variants else "")
        formal_ctrl, formal_wce = accepted.formal_control, accepted.formal_wce
        heldout, heldout_reason, approx_out = accepted.heldout, accepted.heldout_reason, m.outputs or exact_out
        logger.info("  ACCEPTED %s: LUT %d -> %d, CARRY4 %d -> %d | WCE=%g MED=%.3f MRED=%.4f%% | %s=%s | formal %s/%s", accepted.candidate,
                    d.exact_res["total_luts"], approx_res["total_luts"], d.exact_res["carry4"], approx_res["carry4"], errs["wce"], errs["med"],
                    errs["mred"] * 100, app["name"], fmt(app["value"], 3), formal_ctrl, formal_wce)
    for s, dst in zip(src, (final_top_v, approx_map_v, approx_map_j)):
        shutil.copy(s, dst)
    app["note"] = d.ctx.get("note", "")
    app["samples"] = len(d.vectors)
    errors_full: Optional[Dict[str, Any]] = None
    try:
        from axfpga.quality.metrics import decoded as _decoded
        n_rows = min(len(exact_out), len(approx_out))
        e_col = _decoded(ev.fmt, exact_out, wire, d.skip, n_rows)
        a_col = ev.fmt.align(e_col, _decoded(ev.fmt, approx_out, wire, d.skip, n_rows))
        errors_full = error_metrics(e_col, a_col, int(getattr(ev.fmt, "width", 0) or 0))
        errors_full["domain"] = "application stream, relaxed output decoded in its number format"
    except Exception as exc:
        logger.warning("full error metrics unavailable: %s", exc)

    logger.info("[Report] activity-based dynamic power @ %.0f MHz", F_CLK_MHZ)
    pvecs = _power_vectors(d)
    pwr_dir = work / "power"

    def power_of(map_v: Path, map_j: Path, tag: str) -> Dict[str, Any]:
        return _power_of(d, map_v, map_j, tag, pwr_dir, pvecs)

    with ThreadPoolExecutor(max_workers=2 if cfg.jobs > 1 else 1) as pp:
        f_e = pp.submit(power_of, d.exact_map_v, d.exact_map_j, "pwr_exact")
        f_a = None if fell_back else pp.submit(power_of, approx_map_v, approx_map_j, "pwr_approx")
        exact_pwr = f_e.result()
        approx_pwr = exact_pwr if fell_back else f_a.result()
    for f in pwr_dir.glob("*.vcd"):
        f.unlink()
    logger.info("Power: exact %.3f mW -> approx %.3f mW", exact_pwr["dynamic_power_mw"], approx_pwr["dynamic_power_mw"])

    tr = d.through
    reg_info = None if tr is None else {
        "relaxed_registers": tr["num_registers_relaxed"], "arithmetic_sites": len(tr["sites"]),
        "sites_behind_registers": len(tr["sites_behind_registers"]),
        "tried": sum(1 for a in attempts if a.info.get("technique") == "trunc_reg"),
        "accepted": accepted.candidate if accepted is not None and accepted.info.get("technique") == "trunc_reg" else None}
    eu, au = _util(d.exact_res, exact_pwr), _util(approx_res, approx_pwr)
    out_bits = dict(d.ports["outputs"]).get(wire)   # width of the relaxed output (full scale = 2^bits - 1)
    if getattr(ev.fmt, "lanes", 1) > 1:
        out_bits = ev.fmt.width                      # lane width
    return {
        "id": d.spec.id,
        "name": bench["name"],
        "domain": bench["domain"],
        # deployment width of the data operands (spec "operand_bits"): msb trims below the lane width but not
        # below this are precision scaling, not approximation
        "operand_bits": bench.get("operand_bits"),
        "top": d.top,
        "device": d.part,
        "dsp_inference": not getattr(estimator, "nodsp", False),
        "engine": "design-space exploration",
        "method": method,
        "fell_back": fell_back,
        "fallback_reason": fallback_reason,
        "over_bound": None if fell_back else accepted.info.get("over_bound"),
        "exact_rewrite": bool(not fell_back and errs["wce"] == 0 and heldout is not None
                              and (heldout.get("errors") or {}).get("wce") == 0),
        "metric": bench["metric"],
        "bound": bench["bound"],
        "exact": eu,
        "approx": au,
        "savings_pct": {k: _pct_saved(eu[k], au[k]) for k in ("luts", "carry4", "ffs", "muxf", "dsps", "brams", "dynamic_power_mw")},
        "errors": {
            "wce": errs["wce"],
            "med": round(errs["med"], 4),
            "mred_pct": round(errs["mred"] * 100.0, 4),
            "er": round(errs["er"], 4),
            # signed error approx - exact on the application stream (sampled simulation, not the netlist check)
            "bias": round(float(errs.get("bias", 0.0)), 6),
            "var_ed": round(float(errs.get("var_ed", 0.0)), 6),
            "out_bits": out_bits,
            "wce_pct": round(100.0 * errs["wce"] / ((1 << out_bits) - 1), 6) if out_bits else None,
            "domain": "application stream, relaxed output in its number format (LSB units)" + (
                f"; WCE the larger of that and the netlist check ({accepted.netcheck['check']}), MED, MRED and ER from "
                "the netlist check" if not fell_back and accepted.netcheck else ""),
        },
        # signed mean error (approx - exact) per measured output port, for a later bias fold-in (plan 2.4)
        "port_bias": ({n: round(float(e.get("bias", 0.0)), 6) for n, e in m.per_point.items()}
                      if d.multi and not fell_back and m is not None and m.per_point
                      else {wire: 0.0 if fell_back else round(float(errs.get("bias", 0.0)), 6)}),
        "netlist_check": (None if fell_back else ({k: accepted.netcheck[k] for k in ("check", "errors", "violations")}
                                                    if accepted.netcheck else accepted.netcheck_reason)),
        "formal": {"control_equivalence": formal_ctrl, "wce_bound": formal_wce},
        "certification": certification_record(formal_ctrl, formal_wce, exact_design=fell_back,
                                              feedback=bool(d.meta.get("has_sequential_feedback"))),
        "sequential_feedback": d.meta.get("feedback_registers") or [],
        **({"signals": _signals_record(d, None if fell_back else m)} if d.multi else {}),
        "limits": {"wce": bench["bound"], "med": d.quality.med_limit,
                   "mred_pct": None if d.quality.mred_limit is None else d.quality.mred_limit * 100.0, "app": app["threshold"]},
        "quality": q_recs,
        "heldout": heldout,
        "heldout_reason": heldout_reason,
        "exploration": exploration,
        "errors_full": errors_full,
        "through_registers": reg_info,
        "attempts": [a.export() for a in attempts],
        "app": app,
        "power_model": {k: exact_pwr[k] for k in ("method", "f_clk_mhz", "energy_pj")} | {"cycles": exact_pwr["cycles"]},
    }


def _design_probe(d: Prepared, work: Path) -> DesignProbe:
    """Probe of the design: the exact Cone reintegrated, the design flattened around it, the stimulus of the run."""
    if not d.shell_v.exists():
        raise RuntimeError("no top shell")
    work.mkdir(parents=True, exist_ok=True)
    top_v = work / "exact_reintegrated.v"
    _reintegrate(d.bench, work, d.shell_v, d.cone_v, d.cone_v, top_v)
    module = d.meta.get("submodule_module") or f"{d.top}_{d.top}_axc_cone_0"
    shell = write_probe_shell(top_v, d.top, module, d.work / SHELL_FILE)
    if d.multi:
        internal = [x for x in d.signals if x.kind == "internal"]
        plain = shell
        if internal:
            exposed = expose_probe_design(top_v, d.top, module,
                                          {x.name: x.cone_ports[0] for x in internal if x.cone_ports},
                                          {x.name: x.name for x in internal if not x.cone_ports}, work / "probe_shell.v")
            shell = Path(shutil.copy(exposed, work / "sim_shell.v"))
        points = [{"name": x.name, "key": port_name(x.name) if x.kind == "internal" else x.name, "width": x.width,
                   "format": str(d.evaluators[x.name].fmt if x.name in d.evaluators else NumberFormat("u").bind(x.width, x.name))}
                  for x in d.signals]
        probe = DesignProbe(shell, d.sim_kw, d.vectors, d.evaluator.fmt, d.bench["relax_wire"], d.skip, work / "sim",
                            points=points, signals=[dataclasses.asdict(x) for x in d.signals])
        probe.cost_shell_v = plain
        probe.save(d.work)
        return probe
    probe = DesignProbe(shell, d.sim_kw, d.vectors, d.evaluator.fmt, d.bench["relax_wire"], d.skip, work / "sim")
    probe.save(d.work)
    return probe


def _search_limits(d: Prepared) -> Tuple[Dict[str, float], str]:
    """Lower-is-better limits of the search and its primary error key (nerr for several measured points)."""
    def lower(q: QualitySpec) -> Dict[str, float]:
        return {c.metric: c.threshold for c in q.constraints
                if c.metric in LOWER_METRICS and c.op in ("<=", "<") and q.gates(c.metric)}
    if not d.multi:
        return lower(d.quality), _metric_key(d.bench["metric"])
    limits = flat_limits(d.signals, {n: lower(ev.quality) for n, ev in d.evaluators.items()})
    limits["nerr"] = 1.0
    return limits, "nerr"


GATE_ALL = os.environ.get("AXFPGA_GATE_ALL", "").strip() == "1"     # every quality constraint rejects, not only the goal metric
NO_CONE_PROOF = "N/A (design-level technique; errors measured on application stream)"
BENCHMARK_SPECIFIC = ("ppg_design",)      # matches AxBench's UB1BPPG_* cells by name: opt-in through AXFPGA_TECHNIQUES
DESIGN_POPULATION = 24


def _ppg_instances(d: Prepared, bench: Dict[str, Any], code: str, cfg: RunConfig) -> Optional[Dict[str, List[Any]]]:
    """Multiplier instances in the fan-in of the bounded relaxed signals with their cells; None: one depth for all."""
    if cfg.ppg_granularity != "instance":
        return None
    from axfpga.ppg_instances import Hierarchy, fanin_instances
    h = Hierarchy(code)
    mults = h.multipliers(d.top)
    targets = [x.name for x in bounded(d.signals)] or [bench["relax_wire"]]
    keep = fanin_instances([d.exact_top_v], d.top, targets, mults)
    logger.info("[Explore] ppg_design per instance: %d of %d multipliers in the relaxed fan-in (%s)", len(keep),
                len(mults), ", ".join(sorted(keep)) or "-")
    return {p: h.matrix(mults[p]) for p in sorted(keep)}


def _whole_design_key(a: Attempt, goal: str) -> Tuple[Any, ...]:
    """Order of accepted attempts of different pools, on whole-design numbers."""
    depth = a.res.get("logic_levels") or 0
    errs = a.measured.errs
    err = errs.get("nerr", errs.get(goal_error(goal) or "wce", errs.get("wce", 0.0)))
    if goal_cost(goal) == "luts":
        return (a.res["total_luts"], err, a.candidate)
    if goal_cost(goal) == "power_mw":
        return (a.res["power_mw"], err, a.candidate)
    return ((depth, a.cost) if goal == "timing" else (a.cost, depth)) + (err, a.candidate)


OVERFLOW_RATIO = 8.0


def _msb_genes(row: Dict[str, Any]) -> Dict[str, int]:
    """msb (range-trim) genes of a searched point: site -> depth."""
    out: Dict[str, int] = {}
    for site, g in (row.get("genome") or {}).items():
        if isinstance(g, dict) and g.get("op") == "msb" and int(g.get("k") or 0) > 0:
            out[site] = int(g["k"])
    return out


def _overflow(reason: str, ratio: float = OVERFLOW_RATIO) -> bool:
    """A held-out rejection whose WCE exceeds the limit by ratio or more: an operand outside the trimmed range."""
    for m in re.finditer(r"WCE\s*([0-9.eE+-]+)\s*>\s*([0-9.eE+-]+)", reason):
        try:
            if float(m.group(1)) >= ratio * max(float(m.group(2)), 1e-12):
                return True
        except ValueError:
            pass
    return False


def _walk(rows: List[Dict[str, Any]], check, acc: Acceptance, tries: int, primary: str) -> Tuple[Optional[Attempt], Dict[str, Any]]:
    """Check points in order until one is accepted: a failed check or proof halves the error allowed for the next point."""
    out: Dict[str, Any] = {"tries": 0, "passed": False, "reasons": []}
    cap: Optional[float] = None
    banned: Dict[str, int] = {}       # msb range trims a held-out overflow rejected: site -> lowest depth that failed
    for row in rows:
        if out["tries"] >= tries:
            break
        err = float((row.get("errors") or {}).get(primary, 0.0))
        if cap is not None and err > cap:
            continue
        if banned and any(banned.get(s, 1 << 30) <= k for s, k in _msb_genes(row).items()):
            continue
        out["tries"] += 1
        try:
            a = check(row, out["tries"] - 1)
        except Exception as exc:
            out["reasons"].append(f"check failed: {exc}"[:200])
            continue
        if a.outcome == PASSED and acc.prove(a).outcome == ACCEPTED:
            out["passed"] = True
            return a, out
        out["reasons"].append(a.reason or "rejected")
        msb = _msb_genes(row)
        if a.gate == "held-out" and msb and _overflow(a.reason or ""):
            # a range trim the stimulus never exercised: the held-out error is an overflow, not sampled error, so
            # rows without these trims are tried next instead of halving the error cap
            for site, k in msb.items():
                banned[site] = min(k, banned.get(site, k))
            continue
        if a.gate in ("control", "quality", "held-out", "proof"):
            cap = err / 2.0          # the search measures sampled error; a point of the same error would fail again
        elif a.gate == "netlist":    # scaled by how far the sampled error fell short of the checked one
            cap = err * float(a.info.get("netlist_ratio") or 0.5)
    return None, out


def _violation(row: Dict[str, Any], limits: Dict[str, float]) -> float:
    """Largest relative excess err/limit - 1 of a searched point over the limits."""
    errs = row.get("errors") or {}
    return max([errs[m] / thr - 1.0 for m, thr in limits.items() if thr and errs.get(m) is not None] or [0.0])


def _over_bound(pools: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]], check, limits: Dict[str, float],
                cfg: RunConfig, prove=None) -> Optional[Attempt]:
    """--no-exact-fallback: the saving point of smallest limit violation, checked without the quality gates."""
    seen, cands = set(), []
    for s, rows in pools:
        for row in rows:
            k = (s["technique"], row.get("describe"), json.dumps(row.get("genome"), sort_keys=True, default=str))
            if k not in seen and row.get("errors") is not None:
                seen.add(k)
                cands.append((_violation(row, limits), s, row))
    cands.sort(key=lambda t: (t[0], t[2].get("cost") or 0))
    logger.info("[Explore] no design within the limits: %d over-bound candidate(s), least violation first", len(cands))
    for i, (_, s, row) in enumerate(cands[:cfg.tries]):
        try:
            a = check(s, row, i, relaxed=True)
        except Exception as exc:
            logger.warning("over-bound check failed: %s", str(exc)[:200])
            continue
        if a is not None and a.outcome == PASSED:
            a.formal_control, a.formal_wce = "N/A (over-bound design, not proven)", "N/A (over-bound design)"
            if prove is not None:                  # control outputs still proven; the WCE bound is exceeded by design
                a.formal_control = prove(a.top_v, a.cone_v)[0]
                if a.formal_control == "FALSIFIED":
                    a.reject("proof", "formal control=FALSIFIED")
                    continue
            a.outcome = ACCEPTED
            logger.info("  OVER BOUND %s: %s", a.candidate, "; ".join(a.info["over_bound"]) or "within limits")
            return a
    return None


def _within(row: Dict[str, Any], limits: Dict[str, float]) -> bool:
    """A searched point whose measured errors meet the real limits."""
    errs = row.get("errors") or {}
    return all(errs.get(m) is None or errs[m] <= thr for m, thr in limits.items() if thr is not None)


def _archive(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every evaluated row of a search, from its archive file."""
    try:
        with open(summary["archive"]) as f:
            return [json.loads(ln) for ln in f if ln.strip()]
    except (OSError, KeyError, ValueError):
        return list(summary.get("ranked") or [])


def _spread(front: List[Dict[str, Any]], n: int, primary: str) -> List[Dict[str, Any]]:
    """Up to n front points evenly spaced along the error axis, both ends included."""
    pts = sorted(front, key=lambda r: ((r.get("errors") or {}).get(primary, 0.0), r["objectives"][0]))
    if len(pts) <= n:
        return pts
    idx = sorted({round(i * (len(pts) - 1) / (n - 1)) for i in range(n)}) if n > 1 else [0]
    return [pts[i] for i in idx]


def _design_front(d: Prepared, fronts: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]], cfg: RunConfig,
                  acc: Acceptance, cone_estimator: FpgaEstimator, primary: str) -> List[Dict[str, Any]]:
    """Front points of each search synthesized as full designs: LUTs (and power) and errors after Yosys, no gates or proofs."""
    picks = []
    for s, rows in fronts:
        front = [p[-1] for p in pareto([(r["objectives"][0], (r.get("errors") or {}).get(primary, 0.0), r) for r in rows])]
        picks += [(s, r) for r in _spread(front, cfg.front_points, primary)]
    out_bits = dict(d.ports["outputs"]).get(d.bench["relax_wire"])

    def one(job: Tuple[int, Tuple[Dict[str, Any], Dict[str, Any]]]) -> Dict[str, Any]:
        i, (s, row) = job
        rec: Dict[str, Any] = {"technique": row.get("technique") or s["technique"], "describe": row["describe"][:200],
                               "cone_luts": row["luts"], "cone_error": (row.get("errors") or {}).get(primary),
                               "search_metric": row["objectives"][0]}
        vdir = d.work / "design_front" / f"p{i}"
        vdir.mkdir(parents=True, exist_ok=True)
        try:
            top_v = Path(row["path"])
            if s["level"] == "cone":
                cone_a, top_v = vdir / "approx_cone.v", vdir / "final_top.v"
                shutil.copy(row["path"], cone_a)
                _reintegrate(d.bench, vdir, d.shell_v, d.cone_v, cone_a, top_v)
            res = acc.tools.synth(top_v, vdir / "approx_mapped.v", vdir / "approx_mapped.json")
            m = acc.tools.measure(top_v, f"front_{i}")
            if m.per_point:
                rec["signals"] = {k: {"wce": v["wce"], "med": round(v["med"], 4)} for k, v in m.per_point.items()}
            e = d.exact_res
            rec.update(luts=res["total_luts"], ffs=res["ffs"], dsps=res["dsps"], carry4=res["carry4"],
                       muxf=res.get("muxf", 0), brams=res.get("brams", 0), saved_luts_pct=_pct_saved(e["total_luts"], res["total_luts"]),
                       wce=m.errs["wce"], med=m.errs["med"], mred_pct=m.errs["mred"] * 100.0,
                       wce_pct=round(100.0 * m.errs["wce"] / ((1 << out_bits) - 1), 6) if out_bits else None,
                       app_value=m.app["value"], meets_limits=not m.violations, violations=m.violations[:3])
            nc = acc.tools.netcheck(vdir / "approx_mapped.json")[0] if acc.tools.netcheck else None
            if nc:
                errs, per = _checked(d, m, nc)
                rec.update(wce_sampled=rec["wce"], wce=errs["wce"], med=errs["med"], mred_pct=errs["mred"] * 100.0,
                           wce_pct=round(100.0 * errs["wce"] / ((1 << out_bits) - 1), 6) if out_bits else None,
                           error_check=nc["check"], meets_limits=not m.violations and not nc["violations"],
                           violations=(m.violations + nc["violations"])[:3])
                if per:
                    rec["signals"] = {k: {"wce": v["wce"], "med": round(v["med"], 4)} for k, v in per.items()}
            if goal_cost(cfg.goal) == "power_mw":
                pw = acc.tools.power(vdir / "approx_mapped.v", vdir / "approx_mapped.json", f"front_{i}")
                rec.update(power_mw=pw, saved_power_pct=None if pw is None else _pct_saved(acc.exact_res["power_mw"], pw))
        except Exception as exc:
            rec["error"] = str(exc)[:200]
        for f in vdir.glob("*.v"):
            if f.name != "approx_cone.v":
                f.unlink(missing_ok=True)
        return rec

    with ThreadPoolExecutor(max_workers=max(1, min(cfg.jobs, 4))) as pool:
        recs = list(pool.map(one, enumerate(picks)))
    logger.info("[Front] %d point(s) synthesized in the full design", len(recs))
    return sorted(recs, key=lambda r: (r.get("wce") is None, r.get("wce") or 0.0, r.get("luts") or 0))


def _explore_stage(d: Prepared, cfg: RunConfig, acc: Acceptance, estimator: FpgaEstimator,
                   cone_estimator: FpgaEstimator, attempts: List[Attempt]):
    """Search the Cone (and design-level techniques), then walk each front on the whole design; best accepted wins."""
    bench, ex_dir = d.bench, d.work / "explore"
    only = list(cfg.techniques) if cfg.techniques else None
    limits, primary = _search_limits(d)
    info: Dict[str, Any] = {"algorithm": cfg.algorithm, "goal": cfg.goal, "primary_metric": primary, "limits": limits,
                            "techniques": [], "winner": None, "base_cost": cost(d.exact_res)}
    pools: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []      # (summary, points in walk order)
    fronts: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []     # *_wce goals: (summary, points up to the error cap)

    probe: Optional[DesignProbe] = None
    if d.has_cone:
        try:
            try:
                probe = _design_probe(d, ex_dir / "main" / "probe")
            except Exception as exc:
                if d.multi:
                    raise RuntimeError(f"design probe unavailable with several relaxed signals: {exc}")
                logger.warning("design probe unavailable (%s): the search measures the error on the Cone output", exc)
            cev = ConeEvaluator(d.cone_v, d.cone_meta, ex_dir / "main" / "cone", cone_estimator, limits, probe=probe,
                                design_power_vectors=_power_vectors(d) if goal_cost(cfg.goal) == "power_mw" else None,
                                design_synth_s=d.exact_res.get("synth_time_sec"))
            cev.configure(cfg.goal, primary, cfg.depth_slack)
            cev.parts = int(d.meta.get("parts") or 1)
            if cev.cost_scope == "design":
                cev.gate_ref = figures(acc.exact_res)       # in-context costs compare with the design to beat
            summary, rows = explore_cone(cev, d.cone_v, d.cone_meta, ex_dir / "main", cfg, float(bench["bound"]), primary)
            if summary is not None:
                summary["error_measure"] = probe.describe if probe is not None else "Cone output, random vectors"
                summary["cost_scope"] = cev.cost_scope
                if cfg.goal in WCE_GOALS:
                    better = [r for r in rows if r.get("objectives") is not None and r["objectives"][0] < cev.base_objectives[0]]
                    fronts.append((summary, better))
                    better = [r for r in better if _within(r, limits)]
                else:
                    gi = GOAL_ORDER[cfg.goal][0]
                    better = [r for r in rows if r.get("objectives") is not None and r["cost"] <= cev.base_cost
                              and r["objectives"][gi] < cev.base_objectives[gi]]
                pools.append((summary, sorted(better, key=lambda r: goal_key(r, cfg.goal, primary))))
        except Exception as exc:
            logger.warning("cone exploration unavailable: %s", exc)

    exact_code = d.exact_top_v.read_text(encoding="utf-8", errors="ignore")
    ppgs = PpgPruner.detect_ppg_modules(exact_code)
    want = (lambda n: n in only if only is not None else n not in BENCHMARK_SPECIFIC)
    reg_sites = list(d.through["sites"]) if (d.through and d.through.get("sites_behind_registers")) else []
    if (ppgs and want("ppg_design")) or (reg_sites and want("trunc_reg")):
        try:
            points = None
            if d.multi:
                points = [{"name": x.name, "key": port_name(x.name) if x.kind == "internal" else x.name,
                           "fmt": d.evaluators[x.name].fmt if x.name in d.evaluators else NumberFormat("u").bind(x.width, x.name)}
                          for x in d.signals]
            dev = DesignEvaluator(d.exact_top_v, d.top, ex_dir / "main" / "design", estimator, limits, dict(d.sim_kw),
                                  d.evaluator.fmt, bench["relax_wire"], d.skip,
                                  lambda src, out: _normalize_rtl(_sim_copy(d.signals, None, d.top, src, out.parent, out.stem),
                                                                  d.top, out),
                                  acc.exact_res, vectors=d.vectors,
                                  power_vectors=_power_vectors(d) if goal_cost(cfg.goal) == "power_mw" else None,
                                  points=points, signals=d.signals)
            dev.configure(cfg.goal, primary, cfg.depth_slack)
            info["design_stimulus"] = dev.stimulus
            techs: List[Any] = []
            inst = _ppg_instances(d, bench, exact_code, cfg) if ppgs and want("ppg_design") else None
            if ppgs and want("ppg_design") and inst != {}:
                k_max = max(i + j for i, j in ppgs) + 1
                techs.append(PpgDesignTechnique(exact_code, k_max, PpgPruner(work_dir=ex_dir / "main" / "ppg"), top=d.top,
                                                instances=inst, partial=cfg.ppg_partial, comp=cfg.ppg_comp == "quarter",
                                                rows=cfg.ppg_shapes == "diag+rows"))
            if reg_sites and want("trunc_reg"):
                techs.append(RegTechnique([str(f) for f in d.annotated_files], d.top, reg_sites))
            summaries: List[Dict[str, Any]] = []
            for t in techs:
                # whole-design evaluations are slow: smaller budget; tabu search for a single gene
                multi = len(t.genes) > 1 and cfg.algorithm == "NSGA2"
                design_cfg = dataclasses.replace(
                    cfg, algorithm=cfg.algorithm if multi or cfg.algorithm != "NSGA2" else "OriginalTS",
                    budget_fe=min(cfg.budget_fe, cfg.design_budget_fe),
                    population=min(cfg.population, DESIGN_POPULATION) if multi else cfg.population)
                summaries += explore([t], {"design": dev}, ex_dir / "main", design_cfg, primary)
            for s in summaries:
                if cfg.goal in WCE_GOALS:
                    rows = [r for r in _archive(s) if r.get("objectives") is not None and r["objectives"][0] < dev.base_objectives[0]]
                    fronts.append((s, rows))
                    ok = sorted((r for r in rows if _within(r, limits)), key=lambda r: goal_key(r, cfg.goal, primary))
                    uniform = [r for r in ok if r.get("phase") == "sweep"] if s["technique"] == "ppg_design" else []
                    if uniform:
                        # the single-depth points are checked on their own, so a rejected per-instance point never hides them
                        pools.append((dict(s, pool="uniform"), uniform))
                        ok = [r for r in ok if r.get("phase") != "sweep"]
                    pools.append((s, ok))
                else:
                    pools.append((s, [r for r in s["ranked"] if r["cost"] is not None and r["cost"] < s["base_cost"]]))
        except Exception as exc:
            logger.warning("design-level exploration unavailable: %s", exc)
    logger.info("[Explore] %d pool(s): %s | algorithm %s | goal %s | limits %s", len(pools),
                ", ".join(s["technique"] + (f" ({s['pool']})" if s.get("pool") else "") for s, _ in pools), cfg.algorithm,
                cfg.goal, limits)

    def check(s: Dict[str, Any], row: Dict[str, Any], i: int, relaxed: bool = False) -> Attempt:
        cone_level = s["level"] == "cone"
        tag = f"{'ob_' if relaxed else ''}{s['technique']}{'_' + s['pool'] if s.get('pool') else ''}_{i}"
        label = f"{row.get('technique') or s['technique']}: {row['describe']}"[:160]
        extra = {"technique": row.get("technique") or s["technique"], "search_cost": row["cost"],
                 "search_objectives": row.get("objectives"), "genome": row["genome"]}
        a: Optional[Attempt] = None
        for variant in (cfg.cone_variants if cone_level else ("design",)):
            vdir = d.work / "explore_check" / tag / variant
            vdir.mkdir(parents=True, exist_ok=True)
            cone_a, top_a = None, Path(row["path"])
            if cone_level:
                cone_a, top_a = vdir / "approx_cone.v", vdir / "final_top.v"
                src = Path(row["path"]) if variant == "raw" else remap(Path(row["path"]), cone_estimator, vdir / "remapped_cone.v")
                if a is not None and probe is not None and src != Path(row["path"]) and not probe.same(src, Path(row["path"])):
                    logger.warning("%s: the remapped Cone does not behave as the raw one in simulation; variant skipped", label)
                    continue
                shutil.copy(src, cone_a)
                _reintegrate(bench, vdir, d.shell_v, d.cone_v, cone_a, top_a)
            a = acc.check(top_a, label, variant, vdir, f"x_{tag}_{variant}", cone_a, info=extra, relaxed=relaxed)
            attempts.append(a)
            if a.outcome == PASSED or a.gate != "savings":
                break                      # an error failure is the same for both variants
        return a

    def walk(pool: Tuple[Dict[str, Any], List[Dict[str, Any]]]) -> Tuple[Optional[Attempt], Dict[str, Any]]:
        s, rows = pool
        return _walk(rows, lambda row, i: check(s, row, i), acc, cfg.tries, primary)

    if fronts and cfg.front_points > 0:
        info["design_front"] = _design_front(d, fronts, cfg, acc, cone_estimator, primary)
    with ThreadPoolExecutor(max_workers=max(1, min(cfg.jobs, 4))) as pool:
        results = list(pool.map(walk, pools))
    winners: List[Attempt] = []
    for (s, rows), (a, w) in zip(pools, results):
        s["synthesized"] = None if a is None else {
            "candidate": a.candidate, "luts": a.res["total_luts"], "ffs": a.res["ffs"],
            "dsps": a.res["dsps"], "carry4": a.res["carry4"], "cost": a.cost, "depth": a.res.get("logic_levels"),
            "power_mw": a.res.get("power_mw"),
            "wce": a.measured.errs["wce"], "med": a.measured.errs["med"], "mred_pct": a.measured.errs["mred"] * 100.0,
            "app_value": a.measured.app["value"]}
        s["check"] = {"tries": w["tries"], "passed": w["passed"], "reasons": w["reasons"][:5], "candidates": len(rows)}
        info["techniques"].append(s)
        if a is not None:
            winners.append(a)
    if not winners and cfg.no_exact_fallback:
        best = _over_bound(fronts + pools, check, limits, cfg, acc.tools.prove)
        if best is not None:
            info["winner"] = {"technique": best.info["technique"], "candidate": best.candidate,
                              "genome": best.info.get("genome"), "over_bound": best.info["over_bound"]}
            _front_with_champion(info, best, d, acc.exact_res)
            return best, None, info
    if not winners:
        reasons = [r for _, w in results for r in w["reasons"]]
        reason = ("the search found no point that improves the goal within the error limits" if not any(rows for _, rows in pools)
                  else "no synthesized design saved resources" if reasons and all(r.startswith(("no top-level savings", "uses more DSP")) for r in reasons)
                  else "no design passed the whole-design checks and proofs (see exploration)")
        return None, reason, info
    best = min(winners, key=lambda a: _whole_design_key(a, cfg.goal))
    for a in winners:
        if a is not best:
            a.outcome = PASSED               # proven, but another pool's design is better
    info["winner"] = {"technique": best.info["technique"], "candidate": best.candidate, "genome": best.info.get("genome"),
                      "benchmark_specific": best.info["technique"] in BENCHMARK_SPECIFIC}
    _front_with_champion(info, best, d, acc.exact_res)
    return best, None, info


def _front_with_champion(info: Dict[str, Any], a: Attempt, d: Prepared, e: Dict[str, Any]) -> None:
    """The accepted design is always a design_front point, whatever the front sampling picked."""
    if "design_front" not in info:
        return
    front = info["design_front"]
    for r in front:
        r.setdefault("accepted", False)
    res = a.res
    errs, per = _checked(d, a.measured, a.netcheck)
    out_bits = dict(d.ports["outputs"]).get(d.bench["relax_wire"])
    rec = {"technique": a.info.get("technique"), "describe": a.candidate[:200], "variant": a.variant, "accepted": True,
           "luts": res["total_luts"], "ffs": res["ffs"], "dsps": res["dsps"], "carry4": res["carry4"],
           "muxf": res.get("muxf", 0), "brams": res.get("brams", 0), "depth": res.get("logic_levels"), "saved_luts_pct": _pct_saved(e["total_luts"], res["total_luts"]),
           "wce": errs["wce"], "med": errs["med"], "mred_pct": errs["mred"] * 100.0,
           "wce_pct": round(100.0 * errs["wce"] / ((1 << out_bits) - 1), 6) if out_bits else None,
           "app_value": a.measured.app["value"], "meets_limits": not a.measured.violations,
           "violations": list(a.measured.violations)[:3]}
    if a.netcheck:
        rec.update(wce_sampled=a.measured.errs["wce"], error_check=a.netcheck["check"])
    if res.get("power_mw") is not None:
        rec.update(power_mw=res["power_mw"], saved_power_pct=_pct_saved(e["power_mw"], res["power_mw"]))
    if per:
        rec["signals"] = {k: {"wce": v["wce"], "med": round(v["med"], 4)} for k, v in per.items()}
    same = [r for r in front if r.get("luts") == rec["luts"] and r.get("wce") == rec["wce"] and r.get("carry4") == rec["carry4"]]
    if same:
        same[0]["accepted"] = True
        return
    front.append(rec)
    front.sort(key=lambda r: (r.get("wce") is None, r.get("wce") or 0.0, r.get("luts") or 0))


def _resolve_quality(evaluator: Any, bench: Dict[str, Any]) -> QualitySpec:
    """The constraint set of the run: the evaluator's attribute constraints, else the legacy budget fields."""
    q = getattr(evaluator, "_quality", None)
    if q is None:
        return QualitySpec.legacy(bench["bound"], bench["metric"], bench["med_limit"], bench["mred_limit"])
    if q.wce_bound is not None and q.wce_bound != float(bench["bound"]):
        logger.warning("wce<=%g of axc_quality replaced by the bound %g of the run", q.wce_bound, bench["bound"])
        q = q.with_wce(float(bench["bound"]))
        evaluator._quality = q
    return q


def _quality_evaluator(spec: DesignSpec, bench: Dict[str, Any], meta: Dict[str, Any], ports: Dict[str, Any]):
    """QualityEvaluator from the attributes of the relaxed wire in the cone metadata (plus DesignSpec overrides)."""
    wire = bench["relax_wire"]
    sig = next((s for s in meta.get("relaxed_signals") or [] if s.get("wire") == wire), None) or {}
    width = dict(ports["outputs"]).get(wire)
    if width is None:
        raise ValueError(f"relaxed signal {wire!r} is not an output port of {spec.top}; error statistics need a top output")
    if sig.get("quality"):
        wq = WireQuality.from_dict(sig["quality"])
    else:
        wq = WireQuality(wire=wire, width=width, bound=bench["bound"])
    over = {k: v for k, v in (("stimulus", spec.stimulus), ("plugin", spec.plugin), ("seed", spec.seed)) if v is not None}
    if over:
        wq = dataclasses.replace(wq, **over)
    search = [*spec.search_dirs]
    return make_evaluator(wq, design_id=spec.id, top=spec.top, inputs=ports["inputs"], outputs=ports["outputs"],
                          has_clock=bool(ports["clk"]), base_dir=Path(bench["files"][0]).resolve().parent,
                          search_dirs=search, default_samples=spec.samples, signed=spec.signed,
                          quality=wq.quality)


def _quality_evaluators(spec: DesignSpec, bench: Dict[str, Any], meta: Dict[str, Any], ports: Dict[str, Any],
                        signals: List[Any]) -> Dict[str, Any]:
    """One QualityEvaluator per bounded signal, keyed by name; DesignSpec overrides (stimulus, plugin and its
    application metric) go to the headline signal, the first bounded output port."""
    from axfpga.signals import bounded
    names = [s.name for s in signals]
    head = _headline(signals)
    out: Dict[str, Any] = {}
    for s in bounded(signals):
        wq = WireQuality.from_dict(s.quality) if s.quality else WireQuality(wire=s.name, width=s.width, bound=s.bound)
        over = {k: v for k, v in (("stimulus", spec.stimulus), ("plugin", spec.plugin), ("seed", spec.seed))
                if v is not None and s.name == head}
        if over:
            wq = dataclasses.replace(wq, **over)
        out[s.name] = make_evaluator(wq, design_id=spec.id, top=spec.top, inputs=ports["inputs"], outputs=ports["outputs"],
                                     has_clock=bool(ports["clk"]), base_dir=Path(bench["files"][0]).resolve().parent,
                                     search_dirs=[*spec.search_dirs], default_samples=spec.samples, signed=spec.signed,
                                     quality=wq.quality, signals=names)
        if out[s.name]._quality is None:
            out[s.name]._quality = QualitySpec.legacy(s.bound, s.metric, None, None)
    return out


def stimulus_owner(evaluators: Dict[str, Any]) -> Any:
    """The evaluator whose stimulus drives the design: the first that declares one; different declarations raise."""
    def declared(ev: Any) -> Optional[Tuple[Any, ...]]:
        wq = ev.wq
        own = (wq.stimulus, wq.seed if wq.seed != 1 else None, wq.samples,
               wq.plugin if ev.plugin is not None and ev.plugin.has_stimulus() else None)
        return own if any(v is not None for v in own) else None
    decl = [(n, ev, declared(ev)) for n, ev in evaluators.items() if declared(ev) is not None]
    for n, _, d in decl[1:]:
        if d != decl[0][2]:
            raise ValueError(f"signals {decl[0][0]} and {n} declare different stimulus settings")
    return decl[0][1] if decl else next(iter(evaluators.values()))


def _heldout(evaluator: Any, quality: QualitySpec, bench_id: str, wire: str, skip: int, tuning_vectors, exact_out,
             approx_out, exact_norm: Path, approx_top: Path, top_mod: str, sim_kw: Dict[str, Any],
             cache: Optional[Dict[str, Any]] = None, tag: str = "heldout") -> Optional[Dict[str, Any]]:
    """Exact and accepted-approximate simulation on the held-out stream; error statistics, constraints, application metric."""
    cache = cache if cache is not None else {}
    lock = cache.setdefault("_lock", threading.Lock())      # the explore check gates techniques in parallel threads
    with lock:
        if "built" not in cache:
            cache["built"] = evaluator.build_heldout(bench_id)
    built = cache["built"]
    if built is None:
        return None
    hv, hctx = built
    if hv == tuning_vectors:                       # same stream (e.g. an exhaustive table): reuse the tuning outputs
        h_exact, h_approx = exact_out, approx_out
    else:
        with lock:
            if "exact" not in cache:
                cache["exact"] = run_vector_sim([exact_norm], vectors=hv, tag="heldout_exact", **sim_kw)["outputs"]
        h_exact = cache["exact"]
        norm = _normalize_rtl(approx_top, top_mod, Path(sim_kw["work_dir"]) / f"{tag}_approx_norm.v")
        h_approx = run_vector_sim([norm], vectors=hv, tag=f"{tag}_approx", **sim_kw)["outputs"]
    errs = evaluator.error_stats(bench_id, h_exact, h_approx, wire, skip)
    app = evaluator.app_metrics_for("heldout", hv, h_exact, h_approx, skip)
    fails, recs = quality.evaluate(errs, None, app)
    app["note"], app["samples"] = hctx.get("note", ""), len(hv)
    return {"samples": len(hv), "note": hctx.get("note", ""),
            "errors": {"wce": errs["wce"], "med": round(errs["med"], 4), "mred_pct": round(errs["mred"] * 100.0, 4),
                       "er": round(errs["er"], 4), "bias": round(float(errs.get("bias", 0.0)), 6),
                       "var_ed": round(float(errs.get("var_ed", 0.0)), 6)},
            "quality": recs, "app": app, "within_limits": not fails, "violations": fails}


def _heldout_multi(d: Prepared, top_v: Path, sim_out: Any, key: str, cache: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Held-out stream of the stimulus owner, every measured point checked against its own constraints."""
    lock = cache.setdefault("_lock", threading.Lock())
    with lock:
        if "built" not in cache:
            cache["built"] = d.evaluator.build_heldout(d.spec.id)
    built = cache["built"]
    if built is None:
        return None
    hv, hctx = built
    if hv == d.vectors:
        h_exact, h_approx = d.exact_sim["outputs"], sim_out
    else:
        with lock:
            if "exact" not in cache:
                cache["exact"] = run_vector_sim([d.app_dir / "exact_norm.v"], vectors=hv, tag="heldout_exact",
                                                **d.sim_kw)["outputs"]
        h_exact = cache["exact"]
        src = _sim_copy(d.signals, d.meta.get("submodule_module"), d.top, top_v, d.app_dir, f"heldout_{key}")
        norm = _normalize_rtl(src, d.top, d.app_dir / f"heldout_{key}_approx_norm.v")
        h_approx = run_vector_sim([norm], vectors=hv, tag=f"heldout_{key}_approx", **d.sim_kw)["outputs"]
    per, fails, recs, app = _point_errors(d, h_exact, h_approx, "heldout", hv)
    errs = _multi_errs(d, per)
    if app is not None:
        app["note"], app["samples"] = hctx.get("note", ""), len(hv)
    rounded = {n: {"wce": e["wce"], "med": round(e["med"], 4), "mred_pct": round(e["mred"] * 100.0, 4),
                   "er": round(e["er"], 4), "bias": round(float(e.get("bias", 0.0)), 6),
                   "var_ed": round(float(e.get("var_ed", 0.0)), 6)} for n, e in per.items()}
    return {"samples": len(hv), "note": hctx.get("note", ""),
            "errors": rounded[_headline(d.signals)], "signals": rounded, "nerr": errs["nerr"],
            "quality": recs, "app": app, "within_limits": not fails, "violations": fails}


def fmt(v: Any, nd: int = 2) -> str:
    if isinstance(v, float):
        if math.isinf(v):
            return "inf"
        return f"{v:.{nd}f}"
    return str(v)
