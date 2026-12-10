"""WCE of the synthesized design-front points of an EvoApproxLib family run, independent of the run's own sampling.

Each p*/approx_mapped.json (xc7 primitives after synth_xilinx) is evaluated bit-parallel over every input combination
(up to 24 input bits; 2^24 seeded random inputs above) and compared with the exact operation, decoded in the output's
number format."""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evoapprox_library import FAMILIES, wraps  # noqa: E402

CHUNK = 1 << 18


def _lut(ins, init):
    idx = np.zeros_like(ins[0], dtype=np.uint8)
    for k, x in enumerate(ins):
        idx |= x << k
    table = np.array([(init >> i) & 1 for i in range(1 << len(ins))], dtype=np.uint8)
    return table[idx]


def _carry4(ci, cyinit, di, s):
    c = ci | cyinit
    o, co = [], []
    for k in range(4):
        o.append(s[k] ^ c)
        c = np.where(s[k] == 1, c, di[k])
        co.append(c)
    return o, co


class Netlist:
    def __init__(self, path: Path, top: str):
        mods = json.loads(path.read_text())["modules"]
        m = mods[top]
        self.ports = {n: p["bits"] for n, p in m["ports"].items()}
        self.inputs = [n for n, p in m["ports"].items() if p["direction"] == "input"]
        self.cells = [c for c in m["cells"].values() if not c["type"].startswith(("$specify", "$specrule", "$scopeinfo"))]
        self.luts = sum(1 for c in self.cells if c["type"].startswith("LUT"))
        self.carry4 = sum(1 for c in self.cells if c["type"] == "CARRY4")

    def run(self, inputs):
        n = len(next(iter(inputs.values())))
        val = {}
        for name, bits in self.ports.items():
            if name in inputs:
                for k, b in enumerate(bits):
                    val[b] = ((inputs[name] >> k) & 1).astype(np.uint8)
        zero, one = np.zeros(n, np.uint8), np.ones(n, np.uint8)

        def get(b):
            if b in ("0", "x", "z"):
                return zero
            if b == "1":
                return one
            return val.get(b)

        todo = list(self.cells)
        while todo:
            left = []
            for c in todo:
                t, con = c["type"], c["connections"]
                ins = {p: [get(b) for b in bits] for p, bits in con.items() if c["port_directions"].get(p) == "input"}
                if any(x is None for v in ins.values() for x in v):
                    left.append(c)
                    continue
                if t.startswith("LUT"):
                    k = int(t[3:])
                    out = {"O": [_lut([ins[f"I{i}"][0] for i in range(k)], int(c["parameters"]["INIT"], 2))]}
                elif t == "CARRY4":
                    o, co = _carry4(ins["CI"][0], ins["CYINIT"][0], ins["DI"], ins["S"])
                    out = {"O": o, "CO": co}
                elif t == "INV":
                    out = {"O": [1 - ins["I"][0]]}
                elif t in ("MUXF7", "MUXF8"):
                    out = {"O": [np.where(ins["S"][0] == 1, ins["I1"][0], ins["I0"][0])]}
                elif t == "$buf":
                    out = {"Y": ins["A"]}
                elif t in ("GND", "VCC"):
                    out = {"G" if t == "GND" else "P": [zero if t == "GND" else one]}
                else:
                    raise ValueError(f"unsupported cell type {t}")
                for p, xs in out.items():
                    for b, x in zip(con[p], xs):
                        if not isinstance(b, str):
                            val[b] = x
            if len(left) == len(todo):
                raise ValueError("combinational loop or undriven input")
            todo = left
        return {name: bits for name, bits in self.ports.items() if name not in inputs}, val, get


def decode(x, w, signed):
    return np.where(x >= (1 << (w - 1)), x - (1 << w), x) if signed else x


EXHAUSTIVE_BITS = 24


def wce(net: Netlist, family: str) -> int:
    """Exhaustive up to EXHAUSTIVE_BITS input bits, otherwise over 2^EXHAUSTIVE_BITS seeded random inputs."""
    _, a, b, o, signed, op = FAMILIES[family]
    worst, total = 0, 1 << min(a + b, EXHAUSTIVE_BITS)
    rng = np.random.default_rng(1)
    for start in range(0, total, CHUNK):
        n = min(CHUNK, total - start)
        x = (np.arange(start, start + n, dtype=np.int64) if a + b <= EXHAUSTIVE_BITS
             else rng.integers(0, 1 << (a + b), n, dtype=np.int64))
        A, B = x & ((1 << a) - 1), x >> a
        outs, val, get = net.run({"A": A, "B": B})
        got = np.zeros(len(x), np.int64)
        for k, bit in enumerate(outs["O" if "O" in outs else "Z"]):
            got |= get(bit).astype(np.int64) << k
        sa, sb = decode(A, a, signed), decode(B, b, signed)
        ref = (sa + sb if op == "+" else sa * sb) & ((1 << o) - 1)
        err = np.abs(decode(ref, o, signed) - decode(got, o, signed))
        if wraps(family):
            err = np.minimum(err, (1 << o) - err)        # modular word: circular distance, as the library's own WCE
        worst = max(worst, int(err.max()))
    return worst


def wce_against(net: Netlist, ref: Netlist, out: str, width: int, signed: bool, samples: int = 1 << EXHAUSTIVE_BITS) -> int:
    """WCE of net against the exact netlist ref over seeded random inputs (any design)."""
    rng = np.random.default_rng(1)
    worst = 0
    for start in range(0, samples, CHUNK):
        n = min(CHUNK, samples - start)
        ins = {p: rng.integers(0, 1 << len(ref.ports[p]), n, dtype=np.int64) for p in ref.inputs}
        words = []
        for nl in (ref, net):
            outs, val, get = nl.run(ins)
            w = np.zeros(n, np.int64)
            for k, bit in enumerate(outs[out]):
                w |= get(bit).astype(np.int64) << k
            words.append(decode(w, width, signed))
        worst = max(worst, int(np.abs(words[0] - words[1]).max()))
    return worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="AxFPGA output dir of one family")
    p.add_argument("--family", choices=FAMILIES, help="EvoApproxLib family: reference is the exact operation")
    p.add_argument("--top", help="top module (default <family>_exact); without --family the reference is the run's exact netlist")
    p.add_argument("--output", default="Y", help="without --family: relaxed output port")
    p.add_argument("--fmt", default="u16", help="without --family: output format, u<w> or s<w>")
    p.add_argument("-o", "--out", required=True, help="CSV of the verified front points")
    a = p.parse_args()
    top = a.top or f"{a.family}_exact"
    work = Path(a.run) / "work"
    rows = []
    ref = Netlist(work / "exact_mapped.json", top)
    bits = FAMILIES[a.family][1] + FAMILIES[a.family][2] if a.family else None
    for f in sorted([work / "exact_mapped.json"] + list((work / "design_front").glob("p*/approx_mapped.json"))):
        net = Netlist(f, top)
        if a.family:
            w, check = wce(net, a.family), "exhaustive" if bits <= EXHAUSTIVE_BITS else f"random 2^{EXHAUSTIVE_BITS}"
        else:
            w, check = wce_against(net, ref, a.output, int(a.fmt[1:]), a.fmt[0] == "s"), f"random 2^{EXHAUSTIVE_BITS} vs exact netlist"
        rows.append({"point": f.parent.name if f.parent.name.startswith("p") else "exact", "luts": net.luts,
                     "carry4": net.carry4, "lcs": net.luts + 2 * net.carry4, "wce_checked": w, "check": check})
        print(rows[-1], flush=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
