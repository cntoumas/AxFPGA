#!/usr/bin/env python3
"""Collect the results of a run tag (designs x configs, scripts/skylla/run_matrix.sh) into one table.

Usage: scripts/koios_report.py RUN_DIR [RUN_DIR ...] [-o PREFIX]
  RUN_DIR: runs/koios_sites_<tag> with <design>_<config>/{out,build} and <design>_<config>.log per run.
  Writes PREFIX.md and PREFIX.csv (default: <first RUN_DIR>/report) and prints the markdown.

Area is reported only as FPGA resources (LUT, CARRY4, FF, MUXF, DSP, BRAM). A run without a result is marked
running or failed from its log. Per design, a second table splits the LUT saving into precision scaling (the
msbonly config) and approximation on top (full minus msbonly, and the nomsb config on its own).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

CONFIGS = ("full", "nomsb", "msbonly", "dsp", "dspnomsb", "share", "twostage")
RES = (("luts", "LUT"), ("carry4", "CARRY4"), ("ffs", "FF"), ("muxf", "MUXF"), ("dsps", "DSP"), ("brams", "BRAM"))
FAIL_RE = re.compile(r"^(Traceback|[\w.]*(Error|Exception): |Killed|== .* exit \d+)|\bout of memory\b")


def split_name(name: str) -> tuple:
    """<design>_<config> -> (design, config); a name without a known config suffix is its own design."""
    for c in sorted(CONFIGS + ("output", "balanced", "mul", "loose"), key=len, reverse=True):
        if name.endswith("_" + c):
            return name[: -len(c) - 1], c
    return name, ""


def _find(o: Any, key: str) -> Any:
    """First value of `key` anywhere in a nested dict/list (depth-first)."""
    if isinstance(o, dict):
        if key in o:
            return o[key]
        o = list(o.values())
    if isinstance(o, list):
        for v in o:
            r = _find(v, key)
            if r is not None:
                return r
    return None


def _sqnr(app: Optional[dict]) -> Optional[float]:
    if not app:
        return None
    x = (app.get("extra") or {}).get("SQNR_dB")
    if x is None and ("sqnr" in str(app.get("name", "")).lower() or app.get("unit") == "dB"):
        x = app.get("value")
    return x


def load_result(run: Path) -> Optional[dict]:
    """The design result of one run: out/results.json (list or dict), else build/*/result.json."""
    p = run / "out" / "results.json"
    if p.exists():
        try:
            r = json.loads(p.read_text())
            return r[0] if isinstance(r, list) and r else (r if isinstance(r, dict) else None)
        except (json.JSONDecodeError, OSError):
            pass
    for f in sorted(glob.glob(str(run / "build" / "*" / "result.json"))):
        try:
            return json.loads(Path(f).read_text())
        except (json.JSONDecodeError, OSError):
            continue
    return None


def run_status(run: Path, res: Optional[dict]) -> tuple:
    """(status, note): done, fallback, running or failed (last error line of the log)."""
    if res is not None:
        return ("fallback" if res.get("fell_back") else "done"), (res.get("fallback_reason") or "")
    log = run.parent / (run.name + ".log")
    lines = log.read_text(errors="ignore").splitlines() if log.exists() else []
    err = [ln for ln in lines if FAIL_RE.search(ln.strip())]
    if err:
        return "failed", err[-1].strip()[:160]
    if not lines and not run.exists():
        return "queued", ""
    return "running", (lines[-1].strip()[:160] if lines else "")


def genome_summary(res: dict, width: int = 120) -> str:
    w = (res.get("exploration") or {}).get("winner") or {}
    g = w.get("genome") or res.get("applied") or res.get("genome")
    if isinstance(g, dict) and g:
        parts = []
        for site, v in g.items():
            sites = site.split("+")
            short = sites[0].split("@")[-1].split("|")[0].split(".")[-1]
            tag = f"{short}x{len(sites)}" if len(sites) > 1 else short
            if isinstance(v, dict):
                parts.append(f"{tag}:{v.get('op')}{'' if v.get('k') is None else ' k=' + str(v.get('k'))}"
                             f"{'' if v.get('comp') in (None, 'zero') else '/' + str(v.get('comp'))}")
            else:
                parts.append(f"{tag}:{v}")
        s = ", ".join(parts)
    else:
        s = str(res.get("method") or w.get("candidate") or "")
    return s if len(s) <= width else s[: width - 3] + "..."


def row_of(run: Path) -> Dict[str, Any]:
    design, config = split_name(run.name)
    share = run / "out" / "share.json"
    if share.exists():                                   # koios_share.py run: no search, share numbers only
        sh = json.loads(share.read_text())
        recs = sh if isinstance(sh, list) else [sh]
        note = "; ".join(f"{'dsp' if r.get('dsp') else 'nodsp'}: total {r.get('total_LUT')} LUT, cone "
                         f"{r.get('cone_LUT_all')} LUT, share {fmt(r.get('share_pct'), 1)}%, need "
                         f"{fmt(r.get('required_in_cone_pct'), 1)}% in cone" for r in recs)
        return {"tag": run.parent.name.replace("koios_sites_", ""), "design": design, "config": config,
                "status": "share", "note": note}
    res = load_result(run)
    status, note = run_status(run, res)
    row: Dict[str, Any] = {"tag": run.parent.name.replace("koios_sites_", ""), "design": design,
                           "config": config, "status": status, "note": note}
    if res is None:
        return row
    e, a, s = res.get("exact") or {}, res.get("approx") or {}, res.get("savings_pct") or {}
    for k, lab in RES:
        row[f"exact_{lab}"], row[f"approx_{lab}"] = e.get(k), a.get(k)
    row["saving_LUT_pct"] = s.get("luts")
    row["saving_CARRY4_pct"] = s.get("carry4")
    row["saving_FF_pct"] = s.get("ffs")
    x, h = res.get("errors") or {}, res.get("heldout") or {}
    he, full = h.get("errors") or {}, res.get("errors_full") or {}
    row.update(sqnr_db=_sqnr(res.get("app")), mred_pct=x.get("mred_pct"), wce=x.get("wce"),
               ho_sqnr_db=_sqnr(h.get("app")), ho_mred_pct=he.get("mred_pct"), ho_wce=he.get("wce"),
               ho_ok=h.get("within_limits"), bias=full.get("bias", x.get("bias")),
               var_ed=full.get("var_ed", x.get("var_ed")), dsp_inference=res.get("dsp_inference"),
               operand_bits=res.get("operand_bits"))
    stats = run / "out" / "run_stats.json"
    if stats.exists():
        try:
            row["wall_s"] = json.loads(stats.read_text()).get("wall_s")
        except (json.JSONDecodeError, OSError):
            pass
    ms = res.get("msb_stage") or {}
    if ms.get("trimmed"):                                # two-stage run: the exact msb stage before the search
        for k, lab in RES:
            row[f"msb_{lab}"] = ms["trimmed"].get(k)
        row.update(msb_bits=ms.get("bits"), msb_given_back=ms.get("bits_given_back"), msb_result=ms.get("result"),
                   msb_s=ms.get("time_s"))
    elif ms:
        row["msb_result"] = ms.get("result")
    row["evaluations"] = _find(res.get("exploration") or {}, "evaluations")
    row["genome"] = genome_summary(res)
    return row


def collect(run_dirs: Iterable[str]) -> List[Dict[str, Any]]:
    rows = []
    for rd in run_dirs:
        for d in sorted(Path(rd).iterdir()):
            if d.is_dir():
                rows.append(row_of(d))
        for log in sorted(Path(rd).glob("*.log")):         # a run whose directory is not there yet
            if not (log.parent / log.stem).exists():
                rows.append(row_of(log.parent / log.stem))
    return rows


def split_columns(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per (tag, design): precision scaling = msbonly saving, approximation = full - msbonly, and nomsb."""
    by: Dict[tuple, Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        by.setdefault((r["tag"], r["design"]), {})[r["config"]] = r
    out = []
    for (tag, design), cs in by.items():
        if set(cs) <= {"share"}:
            continue
        g = {c: cs[c].get("saving_LUT_pct") if c in cs else None for c in ("full", "msbonly", "nomsb", "dsp")}
        if all(v is None for v in g.values()):
            continue
        approx = g["full"] - g["msbonly"] if g["full"] is not None and g["msbonly"] is not None else None
        ob = next((c.get("operand_bits") for c in cs.values() if c.get("operand_bits") is not None), None)
        out.append({"tag": tag, "design": design, "operand_bits": ob, "full": g["full"], "precision_scaling": g["msbonly"],
                    "approx_on_top": approx, "nomsb": g["nomsb"], "dsp": g["dsp"],
                    "dsp_count": (cs.get("dsp") or {}).get("approx_DSP")})
    return out


def fmt(v: Any, nd: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return str(v)
        return f"{v:.{nd}f}"
    return str(v)


def _pct(v: Any) -> str:
    return "-" if v is None else f"{v:+.2f}%"


def markdown(rows: List[Dict[str, Any]], split: List[Dict[str, Any]]) -> str:
    hdr = ["tag", "design", "config", "status", "LUT exact->approx", "LUT saved", "CARRY4", "FF", "MUXF", "DSP",
           "BRAM", "SQNR dB", "MRED %", "WCE", "HO SQNR dB", "HO MRED %", "HO WCE", "HO ok", "bias", "var_ed",
           "wall s", "evals", "winner"]
    L = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        if r["status"] in ("running", "failed", "queued", "share"):
            L.append(f"| {r['tag']} | {r['design']} | {r['config']} | **{r['status']}** |"
                     + " |" * (len(hdr) - 5) + f" {r['note'].replace('|', '/')} |")
            continue
        pair = lambda lab: f"{fmt(r.get('exact_' + lab))}->{fmt(r.get('approx_' + lab))}"
        L.append("| " + " | ".join([
            r["tag"], r["design"], r["config"], r["status"], pair("LUT"), _pct(r.get("saving_LUT_pct")),
            pair("CARRY4"), pair("FF"), pair("MUXF"), pair("DSP"), pair("BRAM"), fmt(r.get("sqnr_db"), 1),
            fmt(r.get("mred_pct"), 3), fmt(r.get("wce")), fmt(r.get("ho_sqnr_db"), 1), fmt(r.get("ho_mred_pct"), 3),
            fmt(r.get("ho_wce")), fmt(r.get("ho_ok")), fmt(r.get("bias"), 3), fmt(r.get("var_ed"), 3),
            fmt(r.get("wall_s"), 0), fmt(r.get("evaluations")), str(r.get("genome", "")).replace("|", "/")]) + " |")
    L += ["", "LUT saving split (precision scaling = `msbonly`; approximation on top = `full` - `msbonly`):", "",
          "| tag | design | full | precision scaling | approximation on top | nomsb | dsp (DSP count) | operand bits |",
          "|---|---|---|---|---|---|---|---|"]
    for s in split:
        ap = s["approx_on_top"]
        L.append(f"| {s['tag']} | {s['design']} | {_pct(s['full'])} | {_pct(s['precision_scaling'])} | "
                 f"{'-' if ap is None else f'{ap:+.2f} pp'} | "
                 f"{_pct(s['nomsb'])} | {_pct(s['dsp'])} ({fmt(s['dsp_count'])}) | {fmt(s.get('operand_bits'))} |")
    two = [r for r in rows if r.get("msb_result") is not None]
    if two:
        L += ["", "Two-stage runs (exact msb stage, then approximation on the trimmed design): original -> msb -> final;"
              " savings vs the original design.", "",
              "| tag | design | config | " + " | ".join(f"{lab} orig->msb->final" for _, lab in RES)
              + " | LUT msb | LUT final | approx on top of msb | msb bits (given back) | SQNR dB | MRED % | HO SQNR dB | msb stage |",
              "|" + "---|" * (len(RES) + 11)]
        for r in two:
            trio = lambda lab: f"{fmt(r.get('exact_' + lab))}->{fmt(r.get('msb_' + lab))}->{fmt(r.get('approx_' + lab))}"
            e, m, a = r.get("exact_LUT"), r.get("msb_LUT"), r.get("approx_LUT")
            pm = None if not (e and m is not None) else 100.0 * (e - m) / e
            pa = None if not (m and a is not None) else 100.0 * (m - a) / m
            L.append(f"| {r['tag']} | {r['design']} | {r['config']} | " + " | ".join(trio(lab) for _, lab in RES)
                     + f" | {_pct(pm)} | {_pct(r.get('saving_LUT_pct'))} | {_pct(pa)} | {fmt(r.get('msb_bits'))} "
                     f"({fmt(r.get('msb_given_back'))}) | {fmt(r.get('sqnr_db'), 1)} | {fmt(r.get('mred_pct'), 3)} | "
                     f"{fmt(r.get('ho_sqnr_db'), 1)} | {str(r.get('msb_result')).replace('|', '/')} |")
    return "\n".join(L) + "\n"


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    keys: List[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("-o", "--out", default=None, help="output prefix (writes PREFIX.md and PREFIX.csv)")
    a = ap.parse_args(argv)
    rows = collect(a.run_dirs)
    split = split_columns(rows)
    md = markdown(rows, split)
    prefix = Path(a.out) if a.out else Path(a.run_dirs[0]) / "report"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(str(prefix) + ".md").write_text(md)
    write_csv(rows, Path(str(prefix) + ".csv"))
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
