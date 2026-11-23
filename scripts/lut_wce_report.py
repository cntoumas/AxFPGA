#!/usr/bin/env python3
"""Full-design LUT (or power) vs WCE report of a lut_wce or power_wce run: the champion per design and the front points."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path, help="results.json of the run")
    ap.add_argument("--out", type=Path, default=None, help="output directory (default: next to results.json)")
    args = ap.parse_args()
    out = args.out or args.results.parent
    out.mkdir(parents=True, exist_ok=True)
    recs = json.loads(args.results.read_text())
    power = any((r.get("exploration") or {}).get("goal") == "power_wce" for r in recs)
    name, tag = ("Power", "power_wce") if power else ("LUT", "lut_wce")

    md = [f"# {name} vs WCE: full-design results after Yosys", "",
          f"Search: NSGA-II on the Cone over ({'activity power' if power else 'LUTs'}, primary error), errors up to 4x the limits.",
          "Each front point is put back into the design and synthesized (`synth_xilinx`); errors are measured on the",
          "application stimulus" + (", power by gate-level activity simulation of the mapped design on the power stimulus." if power else "."),
          f"The champion is the design with the {'lowest power' if power else 'fewest LUTs'} that passes the simulation checks (no formal proofs).",
          "WCE = 0 points are exact rewrites.", "",
          "## Champions", "",
          "| Design | Method | Power mW | saved | LUT | saved | FF | DSP | CARRY4 | WCE | WCE % FS | WCE limit |",
          "|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    rows = []
    for r in recs:
        e, a, er = r["exact"], r["approx"], r["errors"]
        md.append(f"| {r['id']} | `{r['method'][:60]}` | {fmt(e.get('dynamic_power_mw'), 4)} -> {fmt(a.get('dynamic_power_mw'), 4)} | "
                  f"{fmt(r['savings_pct'].get('dynamic_power_mw'), 1)}% | {e['luts']} -> {a['luts']} | {fmt(r['savings_pct']['luts'], 1)}% | "
                  f"{e['ffs']} -> {a['ffs']} | {e['dsps']} -> {a['dsps']} | {e['carry4']} -> {a['carry4']} | "
                  f"{fmt(er['wce'], 1)} | {fmt(er.get('wce_pct'), 4)} | {fmt(r['limits'].get('wce'), 1)} |")
    md += ["", "## Full-design fronts", ""]
    for r in recs:
        front = (r.get("exploration") or {}).get("design_front") or []
        if not front:
            continue
        md += [f"### {r['id']} (exact {r['exact']['luts']} LUT, WCE limit {fmt(r['limits'].get('wce'), 1)})", "",
               "| Technique | search metric | search err | power mW | saved | LUT | saved | DSP | WCE | WCE % FS | MED | app | meets limits |",
               "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|"]
        for p in front:
            if "error" in p:
                md.append(f"| {p['technique']} | {fmt(p.get('search_metric', p['cone_luts']), 4)} | {fmt(p['cone_error'], 1)} | failed: {p['error'][:60]} |||||||||")
                continue
            md.append(f"| {p['technique']} | {fmt(p.get('search_metric', p['cone_luts']), 4)} | {fmt(p['cone_error'], 1)} | "
                      f"{fmt(p.get('power_mw'), 4)} | {fmt(p.get('saved_power_pct'), 1)}% | {p['luts']} | "
                      f"{fmt(p['saved_luts_pct'], 1)}% | {p['dsps']} | {fmt(p['wce'], 1)} | {fmt(p['wce_pct'], 4)} | "
                      f"{fmt(p['med'], 3)} | {fmt(p['app_value'], 3)} | {'exact rewrite' if p['wce'] == 0 else 'yes' if p['meets_limits'] else 'no'} |")
            rows.append({"design": r["id"], "exact_luts": r["exact"]["luts"], **{k: p.get(k) for k in (
                "technique", "search_metric", "cone_luts", "cone_error", "power_mw", "saved_power_pct", "luts", "saved_luts_pct", "ffs", "dsps", "carry4", "wce",
                "wce_pct", "med", "mred_pct", "app_value", "meets_limits", "describe")}, "exact_rewrite": p.get("wce") == 0})
        md.append("")
    (out / f"{tag}_report.md").write_text("\n".join(md) + "\n")
    if rows:
        with open(out / f"{tag}_front.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(out / f"{tag}_report.md")


if __name__ == "__main__":
    main()
