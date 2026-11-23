#!/usr/bin/env python3
"""Rewrite the stimulus files of a cluster build (app/app_exact_vectors.hex, power/pwr_exact_vectors.hex).

The cluster jobs copy back netlists and result.json only; scripts/vivado_edif.py also needs the stimulus, which is
deterministic (fixed seeds). The files are built the way the pipeline builds them.

    regen_vectors.py --run-build build/cluster_<tag>/explore --run-results runs/<run>/explore/results.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-build", required=True)
    ap.add_argument("--run-results", required=True)
    ap.add_argument("--designs", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    from axfpga.pipeline import POWER_CYCLES, DesignSpec, _quality_evaluator, _top_ports, _with_meta_ports
    from axfpga.quality import power_cap
    import run_pyals_yosys_suite as suite

    benches = {b["id"]: b for b in suite.define_benchmark_suite()}
    results = {r["id"]: r for r in json.loads(Path(a.run_results).read_text())}
    ids = [d for d in (a.designs.split(",") if a.designs else sorted(results)) if d]
    for d in ids:
        bdir = Path(a.run_build).resolve() / d
        app_f, pwr_f = bdir / "app" / "app_exact_vectors.hex", bdir / "power" / "pwr_exact_vectors.hex"
        if app_f.exists() and pwr_f.exists() and not a.force:
            print(f"{d}: present")
            continue
        b = dict(benches[d])
        spec = DesignSpec.from_dict(b)
        meta_p = bdir / "cone_meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        ports = _top_ports(b["files"], results[d]["top"], b.get("clock"), b.get("reset"), b.get("reset_active_low"))
        ports = _with_meta_ports(ports, meta, b.get("clock"), b.get("reset"), b.get("reset_active_low"))
        ev = _quality_evaluator(spec, b, meta, ports)
        vectors, _ = ev.build_stimulus(spec.id)
        pvecs = power_cap(ev.power_vectors(spec.id, vectors), POWER_CYCLES)
        for f, vs in ((app_f, vectors), (pwr_f, pvecs)):
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("".join(" ".join(f"{v.get(n, 0) & ((1 << w) - 1):x}" for n, w in ports["inputs"]) + "\n" for v in vs))
        print(f"{d}: {len(vectors)} app vectors, {len(pvecs)} power vectors")


if __name__ == "__main__":
    main()
