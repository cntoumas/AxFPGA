"""AxFPGA front against EvoApproxLib designs at equal WCE: LUTs after the same Yosys synth_xilinx -nodsp flow."""
import argparse, csv, json
from pathlib import Path


def pareto(points):
    """Non-dominated (wce, luts) points: no other point is at most as bad on both and better on one."""
    return [p for p in points if not any(q is not p and q[0] <= p[0] and q[1] <= p[1] and (q[0] < p[0] or q[1] < p[1])
                                         for q in points)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="AxFPGA output dir holding result.json")
    p.add_argument("--lib", required=True, help="CSV from evoapprox_library.py")
    p.add_argument("--name", required=True)
    p.add_argument("-o", "--out", required=True, help="Output prefix")
    p.add_argument("--verified", help="CSV from evoapprox_verify.py: front points with the checked WCE (replaces the run's)")
    a = p.parse_args()
    if a.verified:
        front = [(float(r["wce_checked"]), int(r["luts"]), int(r["lcs"]), int(r["carry4"]), r["point"])
                 for r in csv.DictReader(open(a.verified))]
    else:
        res = json.loads((Path(a.run) / "result.json").read_text())
        res = res[0] if isinstance(res, list) else res
        ex = res["exact"]
        front = [(0.0, ex["luts"], ex["logic_cells"], ex["carry4"], "exact")]
        front += [(r["wce"], r["luts"], r["lcs"], r["carry4"], r["technique"]) for r in res["exploration"]["design_front"]
                  if r.get("wce") is not None and "luts" in r]
    lib = [(float(r["wce"]), int(r["luts"]), int(r["lc"]), r["name"]) for r in csv.DictReader(open(a.lib))]
    top = max(f[0] for f in front)
    rows = []
    for w, luts, lc, name in sorted(lib):
        ok = [f for f in front if f[0] <= w]
        bl = min(ok, key=lambda f: (f[1], f[0]))
        bc = min(ok, key=lambda f: (f[2], f[0]))
        rows.append({"library": name, "wce": w, "lib_luts": luts, "axf_luts": bl[1], "axf_wce_l": bl[0],
                     "lut_delta_pct": round(100.0 * (bl[1] - luts) / luts, 1) if luts else "",
                     "lib_lc": lc, "axf_lc": bc[2], "axf_wce_lc": bc[0], "lc_delta_pct": round(100.0 * (bc[2] - lc) / lc, 1) if lc else "",
                     "technique": bc[4]})
    with open(a.out + ".csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for key, lk, ak in (("LUTs", "lib_luts", "axf_luts"), ("LCs (LUT + 2 CARRY4)", "lib_lc", "axf_lc")):
        wins = sum(r[ak] < r[lk] for r in rows)
        ties = sum(r[ak] == r[lk] for r in rows)
        print(f"{a.name} {key}: {len(rows)} library designs (AxFPGA front up to WCE {top:.0f}); AxFPGA fewer on {wins}, equal on {ties}, more on {len(rows) - wins - ties}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    lp = pareto([(w, l) for w, _, l, _ in lib if w <= top])
    ax.scatter([w for w, _, _, _ in lib if w <= top], [l for w, _, l, _ in lib if w <= top], s=14, c="0.7", label="EvoApproxLib (all)")
    ax.step(*zip(*sorted(lp)), where="post", c="tab:red", label="EvoApproxLib Pareto")
    fp = pareto([(f[0], f[2]) for f in front])
    ax.step(*zip(*sorted(fp)), where="post", c="tab:blue", marker="o", ms=3, label="AxFPGA front")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("WCE (absolute)")
    ax.set_ylabel("Logic Cells (LUT + 2 CARRY4)")
    ax.set_title(a.name)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=150)


if __name__ == "__main__":
    main()
