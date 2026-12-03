"""Bit-parallel simulation of combinational xc7 netlists (Yosys JSON after synth_xilinx) and their errors over every
input combination, or over many seeded random inputs when there are too many."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from axfpga.quality.formats import NumberFormat

CHUNK = 1 << 16
SKIP = ("$specify", "$specrule", "$scopeinfo")
SUPPORTED = {f"LUT{k}" for k in range(1, 7)} | {"CARRY4", "MUXF7", "MUXF8", "INV", "$buf", "BUF", "GND", "VCC"}
MAX_WORD = 62


class Unsupported(Exception):
    """The netlist holds cells or ports this simulator does not model."""


@dataclass(eq=False)
class _Cell:
    kind: str
    ins: Dict[str, List[object]]
    outs: Dict[str, List[object]]
    table: Optional[np.ndarray] = None


class MappedNetlist:
    """One combinational module of a mapped netlist, simulated on numpy bit vectors."""

    def __init__(self, path: Path, top: str):
        mods = json.loads(Path(path).read_text())["modules"]
        if top not in mods:
            raise Unsupported(f"module {top} not in {path}")
        m = mods[top]
        self.inputs: List[Tuple[str, int]] = []
        self.outputs: Dict[str, List[object]] = {}
        self._in_bits: Dict[str, List[object]] = {}
        for name, p in m["ports"].items():
            if p["direction"] == "input":
                self.inputs.append((name, len(p["bits"])))
                self._in_bits[name] = p["bits"]
            elif p["direction"] == "output":
                self.outputs[name] = p["bits"]
            else:
                raise Unsupported(f"inout port {name}")
        if any(w > MAX_WORD for _, w in self.inputs):
            raise Unsupported(f"input wider than {MAX_WORD} bits")
        cells = []
        for c in m["cells"].values():
            t = c["type"]
            if t.startswith(SKIP):
                continue
            if t not in SUPPORTED:
                raise Unsupported(f"cell type {t}")
            dirs = c.get("port_directions") or {}
            ins = {p: b for p, b in c["connections"].items() if dirs.get(p) == "input"}
            outs = {p: b for p, b in c["connections"].items() if dirs.get(p) == "output"}
            table = None
            if t.startswith("LUT"):
                k, init = int(t[3:]), int(str(c["parameters"]["INIT"]), 2)
                table = np.array([(init >> i) & 1 for i in range(1 << k)], dtype=np.uint8)
            cells.append(_Cell(t, ins, outs, table))
        self.cells = self._order(cells)
        self.uses = Counter(b for c in self.cells for bits in c.ins.values() for b in bits if not isinstance(b, str))
        for bits in self.outputs.values():
            self.uses.update(b for b in bits if not isinstance(b, str))
        self.luts = sum(1 for c in self.cells if c.kind.startswith("LUT"))
        self.carry4 = sum(1 for c in self.cells if c.kind == "CARRY4")

    def _order(self, cells: List[_Cell]) -> List[_Cell]:
        known = {b for bits in self._in_bits.values() for b in bits}
        out, todo = [], cells
        while todo:
            ready = [all(isinstance(b, str) or b in known for bits in c.ins.values() for b in bits) for c in todo]
            if not any(ready):
                raise Unsupported("combinational loop or undriven cell input")
            for c, r in zip(todo, ready):
                if r:
                    out.append(c)
                    known.update(b for bits in c.outs.values() for b in bits if not isinstance(b, str))
            todo = [c for c, r in zip(todo, ready) if not r]
        return out

    @property
    def in_bits(self) -> int:
        return sum(w for _, w in self.inputs)

    def run(self, words: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Output words (int64) for input words (int64 arrays of one length)."""
        n = len(next(iter(words.values())))
        zero, one = np.zeros(n, np.uint8), np.ones(n, np.uint8)
        val: Dict[object, np.ndarray] = {}
        for name, bits in self._in_bits.items():
            w = words[name]
            for k, b in enumerate(bits):
                if not isinstance(b, str):
                    val[b] = ((w >> k) & 1).astype(np.uint8)
        left = Counter(self.uses)

        def get(b):
            if isinstance(b, str):
                return one if b == "1" else zero
            return val[b]

        def done(bits):
            for b in bits:
                if isinstance(b, str):
                    continue
                left[b] -= 1
                if left[b] <= 0:
                    val.pop(b, None)

        for c in self.cells:
            i = {p: [get(b) for b in bits] for p, bits in c.ins.items()}
            t = c.kind
            if c.table is not None:
                idx = np.zeros(n, np.uint8)
                for k in range(int(t[3:])):
                    idx |= i[f"I{k}"][0] << k
                res = {"O": [c.table[idx]]}
            elif t == "CARRY4":
                cy = i["CI"][0] | i["CYINIT"][0]
                o, co = [], []
                for k in range(4):
                    s = i["S"][k]
                    o.append(s ^ cy)
                    cy = np.where(s == 1, cy, i["DI"][k])
                    co.append(cy)
                res = {"O": o, "CO": co}
            elif t in ("MUXF7", "MUXF8"):
                res = {"O": [np.where(i["S"][0] == 1, i["I1"][0], i["I0"][0])]}
            elif t == "INV":
                res = {"O": [1 - i["I"][0]]}
            elif t in ("$buf", "BUF"):
                res = {p: i["A" if "A" in i else "I"] for p in c.outs}
            else:
                res = {p: [zero if t == "GND" else one] * len(bits) for p, bits in c.outs.items()}
            for p, xs in res.items():
                for b, x in zip(c.outs.get(p, []), xs):
                    if not isinstance(b, str) and left[b] > 0:
                        val[b] = x
            for bits in c.ins.values():
                done(bits)
        out = {}
        for name, bits in self.outputs.items():
            w = np.zeros(n, np.int64)
            for k, b in enumerate(bits[:MAX_WORD]):
                w |= get(b).astype(np.int64) << k
            out[name] = w
        return out


@dataclass(frozen=True)
class OutputSpec:
    """A checked output: its number format, or the legacy modular distance of words of ``width`` bits."""
    name: str
    fmt: NumberFormat
    modular: bool = False
    signed: bool = False


def _decode(fmt: NumberFormat, w: np.ndarray) -> np.ndarray:
    """Decoded lanes as a (lanes, n) int64 array."""
    width, lanes = fmt.width, max(1, fmt.lanes)
    mask = (1 << width) - 1
    out = []
    for k in range(lanes):
        x = (w >> (k * width)) & mask if lanes > 1 or fmt.kind != "u" else w
        if fmt.kind == "s":
            x = np.where(x >> (width - 1), x - (1 << width), x)
        elif fmt.kind == "sm":
            mag = x & ((1 << (width - 1)) - 1)
            x = np.where((x >> (width - 1)) & 1, -mag, mag)
        out.append(x)
    return np.stack(out)


def _stimulus(inputs: Sequence[Tuple[str, int]], max_bits: int, samples: int, seed: int
              ) -> Tuple[Iterator[Dict[str, np.ndarray]], int, bool]:
    bits = sum(w for _, w in inputs)
    exhaustive = bits <= max_bits
    total = (1 << bits) if exhaustive else samples
    rng = np.random.default_rng(seed)

    def gen():
        for start in range(0, total, CHUNK):
            n = min(CHUNK, total - start)
            if exhaustive:
                x = np.arange(start, start + n, dtype=np.int64)
                words, sh = {}, 0
                for name, w in inputs:
                    words[name] = (x >> sh) & ((1 << w) - 1)
                    sh += w
            else:
                words = {name: rng.integers(0, 1 << w, n, dtype=np.int64) for name, w in inputs}
            yield words
    return gen(), total, exhaustive


def check_errors(exact: MappedNetlist, approx: MappedNetlist, outputs: Sequence[OutputSpec], max_bits: int = 24,
                 samples: int = 1 << 24, seed: int = 1) -> Dict[str, Dict[str, object]]:
    """WCE, MED, MRED and ER of each output of approx against exact: every input combination up to max_bits input
    bits, otherwise ``samples`` seeded random inputs."""
    if [n for n, _ in exact.inputs] != [n for n, _ in approx.inputs] or exact.inputs != approx.inputs:
        raise Unsupported("the two netlists have different inputs")
    for o in outputs:
        if o.name not in exact.outputs or o.name not in approx.outputs:
            raise Unsupported(f"output {o.name} missing from a netlist")
        if (o.fmt.width or 0) * max(1, o.fmt.lanes) > MAX_WORD:
            raise Unsupported(f"output {o.name} wider than {MAX_WORD} bits")
    stream, total, exhaustive = _stimulus(exact.inputs, max_bits, samples, seed)
    acc = {o.name: [0.0, 0.0, 0.0, 0, 0, 0] for o in outputs}       # wce, sum d, sum d/|e|, nonzero e, d>0, count
    for words in stream:
        e_out, a_out = exact.run(words), approx.run(words)
        for o in outputs:
            if o.modular:
                w = o.fmt.width
                mod, half = 1 << w, 1 << (w - 1)
                e, a = e_out[o.name] % mod, a_out[o.name] % mod
                d = (e - a) % mod
                d = np.minimum(d, mod - d).astype(np.float64)
                ref = np.abs(np.where(e >= half, e - mod, e) if o.signed else e).astype(np.float64)
            else:
                e, a = _decode(o.fmt, e_out[o.name]).ravel(), _decode(o.fmt, a_out[o.name]).ravel()
                d = np.abs(e - a).astype(np.float64)
                ref = np.abs(e).astype(np.float64)
            r = acc[o.name]
            nz = ref != 0
            r[0] = max(r[0], float(d.max()) if d.size else 0.0)
            r[1] += float(d.sum())
            r[2] += float((d[nz] / ref[nz]).sum())
            r[3] += int(nz.sum())
            r[4] += int((d > 0).sum())
            r[5] += int(d.size)
    check = f"exhaustive 2^{exact.in_bits}" if exhaustive else f"random {total}"
    return {name: {"wce": r[0], "med": r[1] / r[5] if r[5] else 0.0, "mred": r[2] / r[3] if r[3] else 0.0,
                   "er": r[4] / r[5] if r[5] else 0.0, "samples": total, "exhaustive": exhaustive, "check": check}
            for name, r in acc.items()}
