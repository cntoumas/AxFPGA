"""EvoApproxLib families: write the exact word-level designs, and synthesize every library design of a family with the
AxFPGA flow (LUT-only) to tabulate LUTs against the library's WCE."""
import argparse, csv, re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

# name: (library folder, A bits, B bits, O bits, signed, op)
FAMILIES = {
    "add8u": ("adders/8_unsigned", 8, 8, 9, False, "+"),
    "add8s": ("adders/8_signed", 8, 8, 8, True, "+"),
    "add8se": ("adders/8_signed_extended", 8, 8, 9, True, "+"),
    "add9se": ("adders/9_signed_extended", 9, 9, 10, True, "+"),
    "add12u": ("adders/12_unsigned", 12, 12, 13, False, "+"),
    "add12se": ("adders/12_signed_extended", 12, 12, 13, True, "+"),
    "add16u": ("adders/16_unsigned", 16, 16, 17, False, "+"),
    "add16se": ("adders/16_signed_extended", 16, 16, 17, True, "+"),
    "mul7u": ("multiplers/7x7_unsigned", 7, 7, 14, False, "*"),
    "mul8x2u": ("multiplers/8x2_unsigned", 8, 2, 10, False, "*"),
    "mul8x3u": ("multiplers/8x3_unsigned", 8, 3, 11, False, "*"),
    "mul8x4u": ("multiplers/8x4_unsigned", 8, 4, 12, False, "*"),
    "mul8x5u": ("multiplers/8x5_unsigned", 8, 5, 13, False, "*"),
    "mul8x6u": ("multiplers/8x6_unsigned", 8, 6, 14, False, "*"),
    "mul8x7u": ("multiplers/8x7_unsigned", 8, 7, 15, False, "*"),
    "mul8u": ("multiplers/8x8_unsigned", 8, 8, 16, False, "*"),
    "mul8s": ("multiplers/8x8_signed", 8, 8, 16, True, "*"),
    "mul11u": ("multiplers/11x11_unsigned", 11, 11, 22, False, "*"),
    "mul12u": ("multiplers/12x12_unsigned", 12, 12, 24, False, "*"),
    "mul12s": ("multiplers/12x12_signed", 12, 12, 24, True, "*"),
    "mul16u": ("multiplers/16x16_unsigned", 16, 16, 32, False, "*"),
    "mul16s": ("multiplers/16x16_signed", 16, 16, 32, True, "*"),
}


def wraps(family: str) -> bool:
    """A signed adder whose output has the width of its operands wraps on overflow (EvoApproxLib's add8s)."""
    _, a, b, o, signed, op = FAMILIES[family]
    return signed and op == "+" and o == a


def fmt_of(family: str) -> str:
    _, a, b, o, signed, op = FAMILIES[family]
    return f"{'s' if signed else 'u'}{o}{'w' if wraps(family) else ''}"


def header(path: Path) -> dict:
    return {k: float(v) for k, v in re.findall(r"^// (WCE|MAE|EP%|MRE%) = ([\d.]+)", path.read_text(), re.M)}


def library(lib: str, family: str) -> dict:
    """Library design name -> Verilog file (PDK45 netlists left out)."""
    return {f.stem: f for f in sorted((Path(lib) / FAMILIES[family][0]).glob("*/*.v")) if "_pdk45" not in f.stem}


def exact_rtl(family: str, bound: float) -> str:
    _, a, b, o, signed, op = FAMILIES[family]
    s = "signed " if signed else ""
    fmt = fmt_of(family)
    return (f"// Exact {family} (EvoApproxLib family {FAMILIES[family][0]}); the bound is the family's largest library WCE.\n"
            f"module {family}_exact (\n"
            f"    input  {s}[{a - 1}:0] A,\n"
            f"    input  {s}[{b - 1}:0] B,\n"
            f"    (* axc_relax, axc_format=\"{fmt}\", axc_quality=\"wce<={bound:.0f}\" *)\n"
            f"    output {s}[{o - 1}:0] O\n"
            f");\n"
            f"    assign O = A {op} B;\n"
            f"endmodule\n")


def exact_design(lib: str, family: str) -> Optional[Path]:
    """The family's exact library circuit (WCE 0), if there is one."""
    for f in library(lib, family).values():
        if header(f).get("WCE") == 0.0:
            return f
    return None


def gate_rtl(path: Path, family: str, bound: float) -> str:
    """The library's gate netlist with its output annotated like the word-level exact design."""
    _, a, b, o, signed, op = FAMILIES[family]
    fmt = fmt_of(family)
    attr = f'(* axc_relax, axc_format="{fmt}", axc_quality="wce<={bound:.0f}" *) '
    text = path.read_text()
    top = re.search(rf"^\s*module\s+{re.escape(path.stem)}\b", text, re.M)
    if top is None:
        raise ValueError(f"{path}: module {path.stem} not found")
    body, n = re.subn(r"^(\s*)(output\b[^;]*\b(?:O|Z)\s*[;,)])", lambda m: m.group(1) + attr + m.group(2),
                      text[top.start():], count=1, flags=re.M)
    text = text[:top.start()] + body
    if not n:
        raise ValueError(f"{path}: output port declaration not found")
    return text


def one(args):
    path, top = args
    from axfpga.estimator import FpgaEstimator
    r = FpgaEstimator(nodsp=True).evaluate_netlist(path, top, verify=False)
    h = header(Path(path))
    return {"name": top, "wce": h.get("WCE"), "mae": h.get("MAE"),
            "luts": r["total_luts"], "carry4": r["carry4"], "lc": r["estimated_lcs"], "depth": r["logic_levels"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lib", required=True, help="EvoApproxLib checkout")
    p.add_argument("--family", choices=FAMILIES, action="append", help="default: every family")
    p.add_argument("--exact", metavar="DIR", help="write <family>_exact.v into DIR instead of synthesizing")
    p.add_argument("--gate", metavar="DIR", help="write the annotated exact library netlist <family>_gate.v into DIR")
    p.add_argument("-o", "--out", default=".", help="directory of the lib_<family>.csv tables")
    p.add_argument("-j", type=int, default=8)
    a = p.parse_args()
    for fam in a.family or list(FAMILIES):
        files = library(a.lib, fam)
        if a.gate:
            src = exact_design(a.lib, fam)
            if src is None:
                print(f"{fam}: no exact library design")
                continue
            bound = max(header(f).get("WCE", 0.0) for f in files.values())
            (Path(a.gate) / f"{fam}_gate.v").write_text(gate_rtl(src, fam, bound))
            print(f"{fam}: {src.stem}, bound {bound:g}")
            continue
        if a.exact:
            bound = max(header(f).get("WCE", 0.0) for f in files.values())
            (Path(a.exact) / f"{fam}_exact.v").write_text(exact_rtl(fam, bound))
            print(f"{fam}: {len(files)} library designs, bound {bound:g}")
            continue
        with ProcessPoolExecutor(a.j) as ex:
            rows = list(ex.map(one, [(str(f), n) for n, f in files.items()]))
        rows.sort(key=lambda r: (r["wce"], r["luts"]))
        out = Path(a.out) / f"lib_{fam}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{fam}: {len(rows)} designs -> {out}")


if __name__ == "__main__":
    main()
