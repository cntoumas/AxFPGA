"""Summary table of the EvoApproxLib comparison: per family, how many library designs AxFPGA matches at equal WCE."""
import argparse, csv, statistics
from pathlib import Path

from evoapprox_library import FAMILIES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, help="run directory holding cmp_<family>.csv and verify_<family>.csv")
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()
    d = Path(a.dir)
    lines = ["| Family | WCE check | Library designs compared | LC: AxFPGA fewer / equal / more | median LC change | "
             "LUT: fewer / equal / more | exact LC (library / AxFPGA) |",
             "|:--|:--|--:|:--|--:|:--|:--|"]
    for fam in FAMILIES:
        f = d / f"cmp_{fam}.csv"
        if not f.exists():
            lines.append(f"| {fam} | | no result | | | | |")
            continue
        rows = list(csv.DictReader(open(f)))
        v = d / f"verify_{fam}.csv"
        check = next(csv.DictReader(open(v)))["check"] if v.exists() else "run's own (sampled above 16 bits)"
        lc = [(int(r["axf_lc"]), int(r["lib_lc"])) for r in rows]
        lu = [(int(r["axf_luts"]), int(r["lib_luts"])) for r in rows]
        cnt = lambda xs: f"{sum(x < y for x, y in xs)} / {sum(x == y for x, y in xs)} / {sum(x > y for x, y in xs)}"
        med = statistics.median(float(r["lc_delta_pct"]) for r in rows if r["lc_delta_pct"] != "") if rows else 0.0
        ex = [r for r in rows if float(r["wce"]) == 0.0]
        exs = f"{ex[0]['lib_lc']} / {ex[0]['axf_lc']}" if ex else "no exact in library"
        lines.append(f"| {fam} | {check} | {len(rows)} | {cnt(lc)} | {med:+.1f}% | {cnt(lu)} | {exs} |")
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
