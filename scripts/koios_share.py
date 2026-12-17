#!/usr/bin/env python3
"""Arithmetic share of each Koios design (Phase 0 of docs/koios-action-plan.md, no search).

For every Koios spec id: synthesize the full design (spec ``koios_top``) with and without ``-nodsp``,
extract the Cone of the spec ``top`` the way the pipeline does (axfpga.pipeline: _patched_files,
annotate_verilog, ConeExtractor), synthesize the Cone, and count the instances of the Cone module
(spec ``top``) in the full design.

    share                 = cone LUT x instances / total LUT
    required in-cone save = 8% / share      (whole-design saving <= share x in-cone saving)
    reachable             = required in-cone saving <= 50%

Only real FPGA resources are reported (LUT, CARRY4, FF, MUXF, DSP, BRAM).
Usage: scripts/koios_share.py -b koios_conv_layer [-b ...] [--build-dir DIR] [-o OUT] [--modes nodsp,dsp]
Writes OUT/koios_share.json and OUT/koios_share.md.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from axfpga.cone_extractor import ConeExtractor  # noqa: E402
from axfpga.estimator import FpgaEstimator  # noqa: E402
from axfpga.pipeline import FPGA_DEVICE, DesignSpec, _patched_files, annotate_verilog  # noqa: E402

logger = logging.getLogger("koios_share")
TARGET_PCT = 8.0
REACH_PCT = 50.0
RES = (("LUT", "total_luts"), ("CARRY4", "carry4"), ("FF", "ffs"), ("MUXF", "muxf"), ("DSP", "dsps"), ("BRAM", "brams"))
KEYWORDS = {"module", "endmodule", "input", "output", "inout", "wire", "reg", "assign", "always", "begin", "end",
            "if", "else", "case", "endcase", "for", "generate", "endgenerate", "genvar", "integer", "parameter",
            "localparam", "function", "endfunction", "task", "endtask", "initial", "default", "signed", "posedge",
            "negedge", "or", "and", "not", "while", "casez", "casex", "defparam", "real", "time"}


def _run_suite() -> Any:
    spec = importlib.util.spec_from_file_location("run_suite", ROOT / "scripts" / "run_suite.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _strip(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return re.sub(r"`[^\n]*", " ", text)      # preprocessor lines: every `ifdef branch is counted as written


def module_instances(text: str) -> Dict[str, Dict[str, int]]:
    """{module: {child module: instance count}} of plain Verilog (generate loops count once)."""
    text = _strip(text)
    mods: Dict[str, Dict[str, int]] = {}
    for m in re.finditer(r"\bmodule\s+(\w+)(.*?)\bendmodule\b", text, flags=re.S):
        mods[m.group(1)] = {}
        body = m.group(2)
        for i in re.finditer(r"(?:^|;|\bbegin\b|\bend\b|\))\s*(\w+)\s*(#\s*\((?:[^()]|\([^()]*\))*\))?\s*(\w+)\s*\(",
                             body, flags=re.S):
            child, inst = i.group(1), i.group(3)
            if child not in KEYWORDS and inst not in KEYWORDS:
                mods[m.group(1)][child] = mods[m.group(1)].get(child, 0) + 1
    for k in mods:                                  # keep only children that are modules of the design
        mods[k] = {c: n for c, n in mods[k].items() if c in mods}
    return mods


def count_instances(text: str, top: str, target: str) -> int:
    """Instances of module `target` under module `top` (whole hierarchy)."""
    mods = module_instances(text)
    memo: Dict[str, int] = {}

    def walk(m: str, seen: tuple) -> int:
        if m == target:
            return 1
        if m in memo:
            return memo[m]
        if m in seen or m not in mods:
            return 0
        memo[m] = sum(n * walk(c, seen + (m,)) for c, n in mods[m].items())
        return memo[m]

    return walk(top, ())


def resources(res: Dict[str, Any]) -> Dict[str, int]:
    return {k: int(res.get(f, 0) or 0) for k, f in RES}


def share_figures(total_lut: int, cone_lut: int, instances: int) -> Dict[str, Any]:
    share = cone_lut * instances / total_lut if total_lut else 0.0
    req = TARGET_PCT / share if share else float("inf")
    return {"share_pct": round(100 * share, 2), "required_in_cone_pct": round(req, 2) if share else None,
            "reachable": bool(share) and req <= REACH_PCT}


def extract_cone(spec: DesignSpec, bench: Dict[str, Any], files: List[Path], work: Path) -> Dict[str, Any]:
    """Cone of spec.top, extracted like axfpga.pipeline._prepare."""
    adir = work / "annotated_rtl"
    adir.mkdir(parents=True, exist_ok=True)
    annotated = annotate_verilog(
        input_files=files, output_dir=adir, top_module=spec.top, relax_wire=bench["relax_wire"],
        precise_signals=bench["precise_signals"], bound=bench["bound"], metric=bench["metric"],
        attrs=bench["quality_attrs"], clock=bench["clock"], reset=bench["reset"],
        reset_active_low=bench["reset_active_low"], internal=bench.get("relax_internal") or (),
        dont_care=bench.get("dont_care") or (), precise_internal=bench.get("precise_internal") or ())
    cone_v, shell_v, meta_json = work / "extracted_cone.v", work / "top_shell.v", work / "cone_meta.json"
    tag = f"{spec.top}_axc_cone_0"
    meta = ConeExtractor(annotated, top_module=spec.top, through_registers=bool(spec.through_registers),
                         fold_resets=bool(bench.get("relax_internal"))).extract_safe_cone(
        submod_tag=tag, out_submod_path=cone_v, out_top_path=shell_v, out_meta_path=meta_json)
    ok = cone_v.exists() and len(meta.get("safe_cells", [])) > 0
    if ok:                                          # the extractor prefixes the tag: take the module it wrote
        names = re.findall(r"^\s*module\s+\\?(\S+?)\s*[(#;]", cone_v.read_text(errors="ignore"), flags=re.M)
        tag = next((n for n in names if n.endswith(tag)), names[-1] if names else tag)
    return {"cone_v": cone_v if ok else None, "module": tag, "status": meta.get("status"),
            "safe_cells": len(meta.get("safe_cells", []))}


def measure(bench: Dict[str, Any], build: Path, modes: List[str]) -> Dict[str, Any]:
    spec = DesignSpec.from_dict(bench)
    koios_top = bench.get("koios_top") or spec.top
    work = build.resolve() / spec.id
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    files = _patched_files(spec, work)
    full_v = work / "full.v"
    full_v.write_text("\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in files), encoding="utf-8")
    instances = count_instances(full_v.read_text(), koios_top, spec.top)
    cone = extract_cone(spec, bench, files, work / "cone")
    row: Dict[str, Any] = {"id": spec.id, "name": spec.name, "koios_top": koios_top, "cone_top": spec.top,
                           "instances": instances, "cone_status": cone["status"], "safe_cells": cone["safe_cells"],
                           "modes": {}}
    device = bench.get("device", FPGA_DEVICE)
    for mode in modes:
        est = FpgaEstimator(family="xc7", device=device, nodsp=(mode == "nodsp"))
        mdir = work / mode
        for sub in ("full", "top", "cone"):
            (mdir / sub).mkdir(parents=True)
        logger.info("%s [%s]: full design %s", spec.id, mode, koios_top)
        full = est.evaluate_netlist(full_v, top_module=koios_top, work_dir=mdir / "full")
        logger.info("%s [%s]: one %s", spec.id, mode, spec.top)
        one = est.evaluate_netlist(full_v, top_module=spec.top, work_dir=mdir / "top")
        cres = (est.evaluate_netlist(cone["cone_v"], top_module=cone["module"], work_dir=mdir / "cone")
                if cone["cone_v"] else {})
        cap = full.get("device_capacity") or est.device_capacity
        tot = resources(full)
        fits = tot["LUT"] <= cap["luts"] and tot["FF"] <= cap["ffs"] and tot["DSP"] <= cap["dsps"] \
            and tot["BRAM"] <= cap["bram36"]
        m = {"device": device, "fits": fits, "total": tot, "cone_top": resources(one), "cone": resources(cres)}
        m.update(share_figures(tot["LUT"], m["cone"]["LUT"], instances))
        row["modes"][mode] = m
        logger.info("%s [%s]: total LUT %d, cone LUT %d x %d, share %.2f%%", spec.id, mode, tot["LUT"],
                    m["cone"]["LUT"], instances, m["share_pct"])
    return row


def markdown(rows: List[Dict[str, Any]], pending: Optional[List[str]] = None) -> str:
    out = ["| Design | Mode | Device (fits) | Total LUT | CARRY4 | FF | MUXF | DSP | BRAM | Cone LUT | Instances "
           "| Share | Required in-cone saving | Reachable |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        for mode, m in r["modes"].items():
            t = m["total"]
            req = f"{m['required_in_cone_pct']:.1f}%" if m["required_in_cone_pct"] is not None else "n/a"
            out.append(f"| {r['id']} | {mode} | {m['device']} ({'yes' if m['fits'] else 'no'}) | {t['LUT']:,} "
                       f"| {t['CARRY4']:,} | {t['FF']:,} | {t['MUXF']:,} | {t['DSP']} | {t['BRAM']} "
                       f"| {m['cone']['LUT']:,} | {r['instances']} | {m['share_pct']:.1f}% | {req} "
                       f"| {'yes' if m['reachable'] else 'no'} |")
    for p in pending or []:
        out.append(f"| {p} | | pending skylla | | | | | | | | | | | |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-b", "--benchmark", action="append", required=True, help="Koios spec id (repeatable)")
    ap.add_argument("--build-dir", type=Path, default=ROOT / "build" / "koios_share")
    ap.add_argument("-o", "--out", type=Path, default=ROOT / "reports" / "koios_share")
    ap.add_argument("--modes", default="nodsp,dsp", help="comma list of nodsp, dsp")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    modes = [m for m in args.modes.split(",") if m in ("nodsp", "dsp")]
    suite = {b["id"]: b for b in _run_suite().define_benchmark_suite() if b.get("group") == "koios"}
    unknown = [b for b in args.benchmark if b not in suite]
    if unknown:
        ap.error(f"unknown Koios id(s) {unknown}; known: {sorted(suite)}")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [measure(suite[b], args.build_dir, modes) for b in args.benchmark]
    (args.out / "koios_share.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.out / "koios_share.md").write_text(markdown(rows), encoding="utf-8")
    print(markdown(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
