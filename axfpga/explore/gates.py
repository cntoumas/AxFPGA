"""Column weights of a gate-level arithmetic netlist (partial products, adder sums and carries) and the operators that
approximate it by weight: partial-product pruning, column truncation, lower-part OR and carry cuts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

GATE_OPS = ("gppg", "gtrunc", "gloa", "gcut")
MIN_GATES = 8                 # fewer weighted gates: not an arithmetic gate netlist
CUT = 4                       # carry cuts at every CUT columns
ONE_BIT = {"$_AND_", "$_NAND_", "$_OR_", "$_NOR_", "$_XOR_", "$_XNOR_", "$_NOT_", "$_BUF_"}


def _ys():
    from pyosys import libyosys as ys
    return ys


def to_gates(design) -> None:
    """One-bit gate cells for the logic of a cone; word-level arithmetic cells are left as they are."""
    _ys().run_pass("simplemap; opt_clean", design)


Key = Tuple[str, int]


def _key(bit) -> Optional[Key]:
    return None if bit.wire is None else (bit.wire.name.str(), bit.offset)


@dataclass
class GateView:
    """Weights of the cone's gate nets and the role of every weighted gate."""
    mode: str                                                     # "mul" or "add"
    weight: Dict[Key, int]
    pps: List[Tuple[str, int, int, int]] = field(default_factory=list)   # (cell, weight, i, j), weight order
    carries: List[Tuple[str, int]] = field(default_factory=list)         # (cell, output weight)
    sums: List[Tuple[str, int]] = field(default_factory=list)            # (cell, weight)
    gates: int = 0
    weighted: int = 0
    top: int = 0                                                   # largest weight

    def record(self) -> Dict[str, Any]:
        return {"mode": self.mode, "pps": len(self.pps), "carries": len(self.carries), "sums": len(self.sums),
                "gates": self.gates, "weighted": self.weighted, "top": self.top}


def analyze(module) -> Optional[GateView]:
    """Column weight of each gate output, from the cone's input words (bit i of a word: weight i). A partial product
    A[i]&B[j] of two different words weighs i+j; a gate over inputs of one weight w keeps w (sum logic), except an
    AND of two inputs of weight w, the carry generate, which weighs w+1. None when the cone holds too few such gates."""
    ys = _ys()
    alias: Dict[Key, Any] = {}
    for lhs, rhs in module.connections():
        for lb, rb in zip(lhs.bits(), rhs.bits()):
            if lb.wire is not None:
                alias[_key(lb)] = rb

    def canon(bit):
        seen = 0
        while bit.wire is not None and _key(bit) in alias and seen < 64:
            bit, seen = alias[_key(bit)], seen + 1
        return bit

    word: Dict[Key, Tuple[str, int]] = {}
    for name, w in module.wires_.items():
        if w.port_input:
            for i in range(w.width):
                word[(name.str(), i)] = (name.str(), i)
    cells = []
    for name, c in module.cells_.items():
        t = c.type.str()
        if t not in ONE_BIT:
            continue
        ins = [canon(b) for p in ("\\A", "\\B") if c.hasPort(ys.IdString(p)) for b in c.getPort(ys.IdString(p)).bits()]
        outs = [b for b in c.getPort(ys.IdString("\\Y")).bits()]
        cells.append((name.str(), t, ins, outs))
    cross = any(t in ("$_AND_", "$_NAND_") and len(ins) == 2 and all(_key(b) in word for b in ins)
                and word[_key(ins[0])][0] != word[_key(ins[1])][0] and word[_key(ins[0])][1] != word[_key(ins[1])][1]
                for _, t, ins, _ in cells)
    view = GateView("mul" if cross else "add", {k: i for k, (_, i) in word.items()})
    weight = view.weight
    drivers = {}
    for c in cells:
        for b in c[3]:
            if b.wire is not None:
                drivers[_key(b)] = c
    done = set()
    order = []

    def visit(c, depth=0):
        stack = [(c, False)]
        while stack:
            cur, expanded = stack.pop()
            if cur[0] in done:
                continue
            if expanded:
                done.add(cur[0])
                order.append(cur)
                continue
            stack.append((cur, True))
            for b in cur[2]:
                d = drivers.get(_key(b)) if b.wire is not None else None
                if d is not None and d[0] not in done:
                    stack.append((d, False))
    for c in cells:
        visit(c)
    for name, t, ins, outs in order:
        ws = [weight.get(_key(b)) if b.wire is not None else None for b in ins]
        w: Optional[int] = None
        if t in ("$_NOT_", "$_BUF_"):
            w = ws[0]
        elif t in ("$_AND_", "$_NAND_"):
            ks = [_key(b) for b in ins]
            if cross and all(k in word for k in ks) and word[ks[0]][0] != word[ks[1]][0]:
                w = word[ks[0]][1] + word[ks[1]][1]
                view.pps.append((name, w, word[ks[0]][1], word[ks[1]][1]))
            elif None not in ws and ws[0] == ws[1]:
                w = ws[0] + 1
                view.carries.append((name, w))
        elif None not in ws and ws[0] == ws[1]:
            w = ws[0]
            if t in ("$_XOR_", "$_XNOR_"):
                view.sums.append((name, w))
        if w is not None:
            for b in outs:
                if b.wire is not None:
                    weight[_key(b)] = w
    for name, w in module.wires_.items():        # output bit i weighs i: anchors for the gates the rules leave open
        if w.port_output and w.width > 1:
            for i in range(w.width):
                b = canon(ys.SigBit(w, i))
                if b.wire is not None and _key(b) not in weight:
                    weight[_key(b)] = i
    _fill(order, weight, view)
    view.gates = len(order)
    view.weighted = sum(1 for _, _, _, outs in order if any(_key(b) in weight for b in outs if b.wire is not None))
    if view.weighted < MIN_GATES or (not view.sums and not view.pps):
        return None
    view.pps.sort(key=lambda p: (p[1], p[2], p[0]))
    view.top = max([w for _, w in view.sums] + [w for _, w in view.carries] + [p[1] for p in view.pps] + [0])
    return view


def _fill(order, weight: Dict[Key, int], view: GateView, rounds: int = 8) -> None:
    """Weights of gates the strict rules leave open (optimized netlists rewrite adder logic): a sum gate takes the
    weight of its weighted input, an AND with one weighted input w is a carry of weight w+1, and an open net read by a
    sum gate of weight w, or by a carry of weight w+1, weighs w."""
    def wt(b):
        return weight.get(_key(b)) if b.wire is not None else None

    for _ in range(rounds):
        changed = False
        carry = {n for n, _ in view.carries}
        for name, t, ins, outs in reversed(order):
            y = [_key(b) for b in outs if b.wire is not None]
            if not y or y[0] not in weight:
                continue
            w = weight[y[0]] - (1 if name in carry else 0)
            for b in ins:
                if b.wire is not None and _key(b) not in weight and t not in ("$_NOT_", "$_BUF_"):
                    weight[_key(b)] = w
                    changed = True
        for name, t, ins, outs in order:
            y = [_key(b) for b in outs if b.wire is not None]
            if not y or y[0] in weight:
                continue
            ws = [w for w in (wt(b) for b in ins) if w is not None]
            if not ws:
                continue
            if t in ("$_AND_", "$_NAND_"):
                w = max(ws) + 1
                view.carries.append((name, w))
            elif t in ("$_NOT_", "$_BUF_"):
                w = ws[0]
            else:
                w = max(ws)
                if t in ("$_XOR_", "$_XNOR_"):
                    view.sums.append((name, w))
            for k in y:
                weight[k] = w
            changed = True
        if not changed:
            return


def sites(view: GateView) -> List[Dict[str, Any]]:
    """Gate sites: the partial products in weight order, and the columns 1 .. the largest weight."""
    out = []
    top = max(1, view.top)
    if view.pps:
        out.append({"id": "gate@pp", "kind": "gate", "ops": ["gppg"], "max_gppg": len(view.pps), "max_k": len(view.pps),
                    "y_width": top + 1, "a": None, "b": None, "weight": len(view.pps) * 4, "gates": view.record(),
                    "pp_weights": [p[1] for p in view.pps]})
    out.append({"id": "gate@col", "kind": "gate", "ops": ["gtrunc", "gloa", "gcut"], "max_gtrunc": top,
                "max_gloa": top, "max_gcut": max(0, top // CUT), "max_k": top, "y_width": top + 1, "a": None,
                "b": None, "weight": top * 8, "gates": view.record()})
    return out


def _tie(module, cells: Dict[str, Any], names: List[str], value: int = 0) -> None:
    """Outputs of the named cells replaced by a constant (the cells are removed)."""
    ys = _ys()
    c = ys.State.S1 if value else ys.State.S0
    for n in names:
        cell = cells.get(n)
        if cell is None:
            continue
        y = cell.getPort(ys.IdString("\\Y"))
        module.remove(cell)
        module.connect(y, ys.SigSpec(ys.SigBit(c), y.size()))


def _retype(module, cells: Dict[str, Any], names: List[str], new_type: str) -> None:
    ys = _ys()
    for n in names:
        cell = cells.get(n)
        if cell is None:
            continue
        a, b, y = (cell.getPort(ys.IdString(p)) for p in ("\\A", "\\B", "\\Y"))
        module.remove(cell)
        g = module.addCell(module.uniquify(ys.IdString("\\axc_g")), ys.IdString(new_type))
        g.setPort(ys.IdString("\\A"), a)
        g.setPort(ys.IdString("\\B"), b)
        g.setPort(ys.IdString("\\Y"), y)


def apply(module, view: GateView, op: str, k: int) -> None:
    """One gate operator at level k:
    gppg   the k partial products of lowest weight tied to 0 (whole anti-diagonals, then part of the next);
    gtrunc every weighted gate below column k tied to 0;
    gloa   below column k, sums become OR and carries 0, except the carry out of column k-1;
    gcut   the carries into columns CUT, 2*CUT, ..., k*CUT tied to 0."""
    if k <= 0:
        return
    cells = {n.str(): c for n, c in module.cells_.items()}
    ys = _ys()
    if op == "gppg":
        _tie(module, cells, [p[0] for p in view.pps[:k]])
    elif op == "gtrunc":
        names = [p[0] for p in view.pps if p[1] < k] + [n for n, w in view.sums if w < k] + \
                [n for n, w in view.carries if w < k]
        for n, c in cells.items():
            if n in names or c.type.str() not in ONE_BIT:
                continue
            y = [_key(b) for b in c.getPort(ys.IdString("\\Y")).bits()]
            if y and all(view.weight.get(q, k) < k for q in y):
                names.append(n)
        _tie(module, cells, names)
    elif op == "gloa":
        _tie(module, cells, [n for n, w in view.carries if w < k])
        _retype(module, cells, [n for n, w in view.sums if w < k and n in cells and cells[n].type.str() == "$_XOR_"],
                "$_OR_")
        _retype(module, cells, [n for n, w in view.sums if w < k and n in cells and cells[n].type.str() == "$_XNOR_"],
                "$_NOR_")
    elif op == "gcut":
        cols = {CUT * s for s in range(1, k + 1)}
        _tie(module, cells, [n for n, w in view.carries if w in cols])
    else:
        raise ValueError(f"unknown gate operator {op!r}")
