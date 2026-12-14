#!/usr/bin/env python3
"""Approach 1 for Koios: put approximate qmult multipliers from a standalone AxFPGA run into every MAC of a design.

The design is prepared exactly as run_suite does (patches, top, stimulus, --nodsp), the qmult module of the exact
top is replaced by each candidate (the standalone champion and every point of its fronts), and each result is
synthesized and simulated on the design stimulus and the held-out stream against the design's own limits.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_suite  # noqa: E402

from axfpga.config import RunConfig  # noqa: E402
from axfpga.estimator import FpgaEstimator  # noqa: E402
from axfpga.pipeline import FPGA_DEVICE, DesignSpec, _prepare, _tools  # noqa: E402

logger = logging.getLogger("koios_mac")
MODULE = "qmult"
CONE = "qmult_qmult_axc_cone_0"


def _module_span(text: str, name: str) -> Tuple[int, int]:
    m = re.search(rf"^\s*module\s+{name}\s*[(#]", text, re.M)
    if not m:
        raise SystemExit(f"module {name} not found")
    end = text.index("endmodule", m.start()) + len("endmodule")
    return m.start(), end


def candidates(mac_run: Path) -> List[Dict[str, Any]]:
    """Champion and front points of a standalone qmult run, each as a module named qmult."""
    r = json.loads((mac_run / "result.json").read_text())
    r = r[0] if isinstance(r, list) else r
    out = [{"name": "champion", "text": (mac_run / "work" / "final_approx_top.v").read_text(),
            "mac": {"luts": r["approx"]["luts"], "carry4": r["approx"]["carry4"], "wce": r["errors"]["wce"],
                    "mred_pct": r["errors"]["mred_pct"]}}]
    seen = set()
    for t in r["exploration"]["techniques"]:
        for f in t.get("front", []):
            p = Path(f["path"])
            if p in seen or not p.exists():
                continue
            seen.add(p)
            text = p.read_text()
            if re.search(rf"^\s*module\s+{CONE}\b", text, re.M):
                text = re.sub(rf"\bmodule\s+{CONE}\b", f"module {MODULE}", text)
            elif not re.search(rf"^\s*module\s+{MODULE}\b", text, re.M):
                logger.warning("skip %s: no %s or %s module", p, CONE, MODULE)
                continue
            e = f.get("errors", {})
            out.append({"name": f"{t['technique']}_{p.stem}", "text": text,
                        "mac": {"luts": f.get("luts"), "carry4": f.get("carry4"), "wce": e.get("wce"),
                                "mred_pct": None if e.get("mred") is None else 100 * e["mred"]}})
    return out


def util(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: res.get(src) for k, src in (("luts", "total_luts"), ("carry4", "carry4"), ("muxf", "muxf"),
                                           ("ffs", "ffs"), ("dsps", "dsps"), ("lcs", "estimated_lcs"))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-b", "--benchmark", required=True, help="Koios suite id, e.g. koios_tpu_small_os")
    ap.add_argument("--mac-run", required=True, type=Path, help="Output directory of the standalone qmult run")
    ap.add_argument("-o", "--out", required=True, type=Path)
    ap.add_argument("-j", "--jobs", type=int, default=4)
    args = ap.parse_args()
    args.out = args.out.resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    bench = run_suite.select_suite([args.benchmark])[0]
    est = FpgaEstimator(family="xc7", device=bench.get("device", FPGA_DEVICE), nodsp=True)
    cfg = RunConfig.from_env(jobs=args.jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    d = _prepare(DesignSpec.from_dict(bench), est, cfg, args.out / "work", None)
    tools = _tools(d, est, cfg)
    exact = d.exact_top_v.read_text()
    a, b = _module_span(exact, MODULE)
    cands = candidates(args.mac_run.resolve())
    logger.info("%d qmult candidate(s) from %s", len(cands), args.mac_run)

    def one(i_c: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        i, c = i_c
        top_v = args.out / f"cand_{i:03d}_{c['name']}.v"
        top_v.write_text(exact[:a] + c["text"] + exact[b:])
        row = {"name": c["name"], "mac": c["mac"]}
        try:
            res = tools.synth(top_v, args.out / f"cand_{i:03d}_map.v", args.out / f"cand_{i:03d}_map.json")
            m = tools.measure(top_v, f"mac{i:03d}")
            ho, ho_reason = tools.heldout(top_v, m.outputs, f"mac{i:03d}")
            row.update(design=util(res), errors=m.errs, app=m.app, violations=m.violations,
                       heldout=ho, heldout_reason=ho_reason,
                       meets=not m.violations and (ho is None or not ho.get("violations")))
        except Exception as exc:
            logger.warning("%s failed: %s", c["name"], exc)
            row.update(error=str(exc)[:300], meets=False)
        return row

    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        rows = list(pool.map(one, enumerate(cands)))
    ok = [r for r in rows if r.get("meets") and r.get("design")]
    best = min(ok, key=lambda r: (r["design"]["lcs"], r["design"]["luts"])) if ok else None
    summary = {"benchmark": args.benchmark, "mac_run": str(args.mac_run), "limits": d.quality and str(d.quality),
               "exact": util(d.exact_res), "champion": rows[0], "best_meeting_limits": best, "rows": rows}
    (args.out / "koios_mac.json").write_text(json.dumps(summary, indent=2, default=str))
    e = summary["exact"]
    logger.info("exact: LUT %s CARRY4 %s MUXF %s FF %s DSP %s", e["luts"], e["carry4"], e["muxf"], e["ffs"], e["dsps"])
    for r in rows:
        if r.get("design"):
            u = r["design"]
            logger.info("%-28s mac WCE %-8s design LUT %s CARRY4 %s MUXF %s FF %s | WCE %s MRED %s | meets %s", r["name"],
                        r["mac"]["wce"], u["luts"], u["carry4"], u["muxf"], u["ffs"], r["errors"].get("wce"),
                        r["errors"].get("mred"), r["meets"])
    logger.info("best meeting the design limits: %s", best["name"] if best else "none")


if __name__ == "__main__":
    main()
