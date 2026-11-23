#!/usr/bin/env python3
"""Union of the full-design fronts of several seeds, per design.

Reads the results.json of each seed run, takes every design_front point that meets the limits (plus the exact
design at WCE 0), and keeps the non-dominated points on (cost, WCE). Cost is LUTs for lut_wce and dynamic power for
power_wce. Per seed it reports the front size and the hypervolume normalised by the exact cost and the largest WCE
seen in any seed, so the spread shows how much the seeds disagree.
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

COST = {"lut_wce": ("luts", "exact", "luts"), "power_wce": ("power_mw", "exact", "dynamic_power_mw")}


def pareto(points):
    out, best = [], float("inf")
    for p in sorted(points, key=lambda q: (q["wce"], q["cost"])):
        if p["cost"] < best - 1e-12:
            out.append(p)
            best = p["cost"]
    return out


def hypervolume(front, ref_cost, ref_wce):
    """Area dominated by the front inside [0, ref_wce] x [0, ref_cost], both minimised, normalised to 1."""
    if ref_cost <= 0 or ref_wce <= 0:
        return 0.0
    area, prev_cost = 0.0, ref_cost
    for p in sorted(front, key=lambda q: q["wce"]):
        if p["wce"] >= ref_wce or p["cost"] >= prev_cost:
            continue
        area += (ref_wce - p["wce"]) * (prev_cost - p["cost"])
        prev_cost = p["cost"]
    return area / (ref_wce * ref_cost)


def seed_points(entry, goal):
    key, _, exact_key = COST[goal]
    exact_cost = entry["exact"][exact_key]
    pts = [{"cost": float(exact_cost), "wce": 0.0, "technique": "exact", "describe": "exact"}]
    for p in (entry.get("exploration") or {}).get("design_front") or []:
        if not p.get("meets_limits") or p.get(key) is None or p.get("wce") is None:
            continue
        pts.append({"cost": float(p[key]), "wce": float(p["wce"]), "technique": p["technique"], "describe": p["describe"]})
    return exact_cost, pts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goal", choices=sorted(COST), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("results", nargs="+", help="results.json of each seed run, in seed order")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = {}
    for i, path in enumerate(args.results):
        try:
            seeds[i + 1] = {r["id"]: r for r in json.load(open(path))}
        except (OSError, ValueError):
            print(f"skip {path}")
    ids = sorted({d for s in seeds.values() for d in s})
    summary, rows = {}, []
    for d in ids:
        per_seed, exact_cost = {}, None
        for sd, res in seeds.items():
            if d in res and res[d].get("exact"):
                exact_cost, per_seed[sd] = seed_points(res[d], args.goal)
        if not per_seed:
            continue
        union = pareto([dict(p, seed=sd) for sd, pts in per_seed.items() for p in pts])
        ref_wce = max([p["wce"] for pts in per_seed.values() for p in pts] or [0.0])
        hv = {sd: hypervolume(pareto(pts), exact_cost, ref_wce) for sd, pts in per_seed.items()}
        sizes = {sd: len(pareto(pts)) for sd, pts in per_seed.items()}
        vals = list(hv.values())
        summary[d] = {"seeds": len(per_seed), "exact_cost": exact_cost, "ref_wce": ref_wce, "union_size": len(union),
                      "seed_front_sizes": sizes, "hypervolume": hv, "hv_union": hypervolume(union, exact_cost, ref_wce),
                      "hv_mean": statistics.mean(vals), "hv_std": statistics.pstdev(vals), "union": union}
        for p in union:
            rows.append({"design": d, **p})
    json.dump(summary, open(out / "union.json", "w"), indent=1)
    with open(out / "union_front.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["design", "wce", "cost", "seed", "technique", "describe"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    lines = ["| design | seeds | union points | mean seed front | HV union | HV mean | HV std |", "|:--|--:|--:|--:|--:|--:|--:|"]
    for d, s in summary.items():
        fs = list(s["seed_front_sizes"].values())
        lines.append(f"| {d} | {s['seeds']} | {s['union_size']} | {statistics.mean(fs):.1f} | {s['hv_union']:.3f} | "
                     f"{s['hv_mean']:.3f} | {s['hv_std']:.3f} |")
    (out / "union_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    n = len(summary)
    cols = 4
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(4.2 * cols, 3.2 * ((n + cols - 1) // cols)), squeeze=False)
    for ax, (d, s) in zip(axes.flat, summary.items()):
        u = s["union"]
        ax.step([p["wce"] for p in u], [p["cost"] for p in u], where="post", color="C0")
        ax.scatter([p["wce"] for p in u], [p["cost"] for p in u], s=10, color="C0")
        ax.set_xscale("symlog")
        ax.set_title(f"{d} ({s['union_size']} pts)", fontsize=9)
        ax.set_xlabel("WCE", fontsize=8)
        ax.set_ylabel("LUTs" if args.goal == "lut_wce" else "power mW", fontsize=8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "union_fronts.png", dpi=110)


if __name__ == "__main__":
    main()
