"""LUT input removal (after Wu et al., ASP-DAC 2017): the cone mapped to LUT6, then k LUT inputs replaced by the
constant that flips the fewest truth-table minterms (weighted by the input probabilities), chosen greedily by flipped
minterms per LUT saved. The LUTs are re-optimised so dependent LUTs merge, and the cone is written back as Xilinx
LUT1..LUT6 primitives (INIT = truth table), which the flow simulates with cells_sim.v and synth_xilinx keeps as they are:
a generic netlist would be re-mapped by abc9 and lose the saving in its noise."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

LUT_K = 6
SITE = "lut@cone"
MAX_K = 64


def _ys():
    from pyosys import libyosys as ys
    return ys


def enabled() -> bool:
    techs = {t.strip() for t in os.environ.get("AXFPGA_TECHNIQUES", "").split(",") if t.strip()}
    return "lir" in techs


def _sel(module) -> str:
    return module.name.str().lstrip("\\")


def map_luts(design, module) -> None:
    """The cone's logic mapped to $lut cells of at most LUT_K inputs."""
    s = _sel(module)
    _ys().run_pass(f"techmap {s}; opt -full {s}; abc -lut {LUT_K}:{LUT_K} {s}; opt_clean {s}", design)


def lut_count(module) -> int:
    return sum(1 for c in module.cells_.values() if c.type.str() == "$lut")


Key = Tuple[str, int]


def _key(bit) -> Optional[Key]:
    return None if bit.wire is None else (bit.wire.name.str(), bit.offset)


class _Net:
    """$lut cells of a module: tables (index bit i = input i), canonical input bits, fanout and signal probability."""

    def __init__(self, module):
        ys = _ys()
        self.ys, self.module = ys, module
        alias: Dict[Key, Any] = {}
        for lhs, rhs in module.connections():
            for lb, rb in zip(lhs.bits(), rhs.bits()):
                if lb.wire is not None:
                    alias[_key(lb)] = rb
        self.alias = alias
        self.luts: Dict[str, Dict[str, Any]] = {}
        self.driver: Dict[Key, str] = {}
        self.fanout: Dict[Key, int] = {}
        for name, c in module.cells_.items():
            if c.type.str() != "$lut":
                for p, sig in c.connections_.items():
                    if c.input(p):
                        for b in sig.bits():
                            self._use(b)
                continue
            w = c.getParam(ys.IdString("\\WIDTH")).as_int()
            table = [int(ch) if ch in "01" else 0 for ch in reversed(c.getParam(ys.IdString("\\LUT")).as_string())]
            table = (table + [0] * (1 << w))[: 1 << w]
            ins = [self.canon(b) for b in c.getPort(ys.IdString("\\A")).bits()]
            y = c.getPort(ys.IdString("\\Y")).bits()[0]
            self.luts[name.str()] = {"cell": c, "table": table, "ins": ins, "y": y}
            self.driver[_key(y)] = name.str()
            for b in ins:
                self._use(b)
        for w in module.wires_.values():
            if w.port_output:
                for b in self.ys.SigSpec(w).bits():
                    self._use(b, 2)          # a module output always counts as an extra reader
        self.prob: Dict[Key, float] = {}
        self.out_weight: Dict[Key, float] = {}
        for w in module.wires_.values():
            if w.port_output:
                for i, b in enumerate(self.ys.SigSpec(w).bits()):
                    c = self.canon(b)
                    if c.wire is not None:
                        self.out_weight[_key(c)] = self.out_weight.get(_key(c), 0.0) + float(1 << i)
        self.sig: Dict[str, float] = {}

    def canon(self, bit):
        seen = 0
        while bit.wire is not None and _key(bit) in self.alias and seen < 64:
            bit, seen = self.alias[_key(bit)], seen + 1
        return bit

    def _use(self, bit, n: int = 1) -> None:
        b = self.canon(bit)
        if b.wire is not None:
            self.fanout[_key(b)] = self.fanout.get(_key(b), 0) + n

    def p(self, bit) -> float:
        """Probability that a bit is 1: primary inputs uniform, LUT outputs propagated assuming independence."""
        if bit.wire is None:
            return 1.0 if bit.data == self.ys.State.S1 else 0.0
        k = _key(bit)
        if k in self.prob:
            return self.prob[k]
        self.prob[k] = 0.5
        d = self.driver.get(k)
        if d is not None:
            lut = self.luts[d]
            ps = [self.p(b) for b in lut["ins"]]
            self.prob[k] = sum(_weight(x, ps) for x, v in enumerate(lut["table"]) if v)
        return self.prob[k]

    def significance(self, name: str) -> float:
        """Output weight a flip of this LUT can reach: its own output bits plus, summed, those of its readers."""
        if name in self.sig:
            return self.sig[name]
        self.sig[name] = 0.0
        y = _key(self.luts[name]["y"])
        self.sig[name] = self.out_weight.get(y, 0.0) + sum(self.significance(r) for r in self.readers(name))
        return self.sig[name]

    def readers(self, name: str) -> List[str]:
        y = _key(self.luts[name]["y"])
        return [n for n, l in self.luts.items() if any(_key(b) == y for b in l["ins"])]


def _weight(x: int, ps: List[float]) -> float:
    w = 1.0
    for i, p in enumerate(ps):
        w *= p if (x >> i) & 1 else 1.0 - p
    return w


def _flips(table: List[int], ps: List[float], i: int, c: int) -> float:
    """Minterms flipped by tying input i to c, weighted by probability and scaled so uniform inputs give a count."""
    n = 1 << len(ps)
    return n * sum(_weight(x, ps) for x in range(n) if ((x >> i) & 1) != c and table[x] != table[x ^ (1 << i)])


def _saved(net: _Net, name: str, i: int) -> int:
    """Rough number of LUTs saved by removing input i of a LUT: an unshared driver dies, a LUT left with one input
    disappears, or the narrower LUT fits into its single reader."""
    lut = net.luts[name]
    s = 0
    b = lut["ins"][i]
    d = net.driver.get(_key(b)) if b.wire is not None else None
    if d is not None and net.fanout.get(_key(b), 0) <= 1 and sum(1 for x in lut["ins"] if _key(x) == _key(b)) == 1:
        s += 1
    w = len(lut["ins"]) - 1
    if w <= 1:
        s += 1
    else:
        rd = net.readers(name)
        yk = _key(lut["y"])
        if len(rd) == 1 and net.fanout.get(yk, 0) == 1 and len(net.luts[rd[0]]["ins"]) - 1 + w <= LUT_K:
            s += 1
    return s


def candidates(net: _Net) -> List[Tuple[float, float, str, int, int]]:
    """(cost per LUT saved, flips, lut, input, constant), best first. The cost of a removal is its flipped
    minterms times the output weight the LUT reaches; inputs the LUT ignores already (no flip) are left to opt."""
    out = []
    for name, lut in net.luts.items():
        ps = [net.p(b) for b in lut["ins"]]
        sig = max(net.significance(name), 1.0)
        for i in range(len(ps)):
            f, c = min((_flips(lut["table"], ps, i, c), c) for c in (0, 1))
            if f <= 0:
                continue
            s = _saved(net, name, i)
            cost = f * sig
            out.append((cost / s if s else cost * 4, f, name, i, c))
    out.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    return out


def _remove(net: _Net, name: str, i: int, c: int) -> None:
    ys, module, lut = net.ys, net.module, net.luts[name]
    cell, table, ins = lut["cell"], lut["table"], lut["ins"]
    w = len(ins)
    lo = (1 << i) - 1
    new = [table[(x & lo) | (c << i) | ((x & ~lo) << 1)] for x in range(1 << (w - 1))]
    ins = ins[:i] + ins[i + 1:]
    if not ins:
        y = cell.getPort(ys.IdString("\\Y"))
        module.remove(cell)
        module.connect(y, ys.SigSpec([ys.SigBit(ys.State.S1 if new[0] else ys.State.S0)]))
        return
    cell.setPort(ys.IdString("\\A"), ys.SigSpec(list(ins)))
    cell.setParam(ys.IdString("\\WIDTH"), ys.Const(len(ins), 32))
    cell.setParam(ys.IdString("\\LUT"), ys.Const.from_string("".join(str(v) for v in reversed(new))))


def apply(design, module, k: int) -> List[Dict[str, Any]]:
    """k LUT inputs removed greedily (each choice on the netlist the one before left), the LUTs re-optimised and
    written as LUT primitives. Returns the removals."""
    map_luts(design, module)
    done = []
    for _ in range(max(0, k)):
        net = _Net(module)
        cand = candidates(net)
        if not cand:
            break
        score, f, name, i, c = cand[0]
        done.append({"lut": name, "input": i, "const": c, "flips": f, "score": score})
        _remove(net, name, i, c)
    s = _sel(module)
    ys = _ys()
    if done:
        ys.run_pass(f"opt -full {s}; abc -lut {LUT_K}:{LUT_K} {s}; opt_clean {s}", design)
    ys.run_pass(f"techmap -D LUT_WIDTH={LUT_K} -map +/xilinx/lut_map.v {s}; opt_clean {s}", design)   # LUT1..LUT6 primitives
    return done


def sites(design, module) -> List[Dict[str, Any]]:
    """The one LUT site of a cone (only when AXFPGA_TECHNIQUES lists lir): depth k = inputs removed."""
    if not enabled():
        return []
    map_luts(design, module)
    n = lut_count(module)
    if n == 0:
        return []
    inputs = sum(c.getPort(_ys().IdString("\\A")).size() for c in module.cells_.values() if c.type.str() == "$lut")
    mk = min(MAX_K, inputs)
    return [{"id": SITE, "kind": "lut", "ops": ["lir"], "max_lir": mk, "max_k": mk, "y_width": None, "a": None,
             "b": None, "weight": n, "luts": n}]
