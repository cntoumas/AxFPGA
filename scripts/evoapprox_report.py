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
    lines = ["| Family | WCE check | Library designs compared | LUT: AxFPGA fewer / equal / more | median LUT change | "
             "CARRY4: fewer / equal / more | exact LUT (library / AxFPGA) |",
             "|:--|:--|--:|:--|--:|:--|:--|"]
    for fam in FAMILIES:
        f = d / f"cmp_{fam}.csv"
        if not f.exists():
            lines.append(f"| {fam} | | no result | | | | |")
            continue
        rows = list(csv.DictReader(open(f)))
        v = d / f"verify_{fam}.csv"
        check = next(csv.DictReader(open(v)))["check"] if v.exists() else "run's own (sampled above 16 bits)"
        c4 = [(int(r["axf_carry4"]), int(r["lib_carry4"])) for r in rows]
        lu = [(int(r["axf_luts"]), int(r["lib_luts"])) for r in rows]
        cnt = lambda xs: f"{sum(x < y for x, y in xs)} / {sum(x == y for x, y in xs)} / {sum(x > y for x, y in xs)}"
        med = statistics.median(float(r["lut_delta_pct"]) for r in rows if r["lut_delta_pct"] != "") if rows else 0.0
        ex = [r for r in rows if float(r["wce"]) == 0.0]
        exs = f"{ex[0]['lib_luts']} / {ex[0]['axf_luts']}" if ex else "no exact in library"
        lines.append(f"| {fam} | {check} | {len(rows)} | {cnt(lu)} | {med:+.1f}% | {cnt(c4)} | {exs} |")
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
