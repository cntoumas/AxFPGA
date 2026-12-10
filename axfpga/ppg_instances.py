"""Per-instance pruning of AxBench array multipliers (UB1BPPG_i_j cells).

A multiplier instance is the highest module instance on a path from the top whose subtree holds each UB1BPPG_i_j
type at most once. Pruning an instance clones the modules on its path, so other instances keep their cells.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

Cell = Tuple[int, int]

_MODULE = re.compile(r"\bmodule\s+([A-Za-z_]\w*)\b.*?\bendmodule\b", re.S)
_INST = re.compile(r"\b([A-Za-z_]\w*)\s*(?:#\s*\((?:[^()]|\([^()]*\))*\)\s*)?([A-Za-z_]\w*)\s*\(")
_PPG = re.compile(r"UB1BPPG_(\d+)_(\d+)$")
ZERO, ONE = "AXC_PPG_ZERO", "AXC_PPG_ONE"
_CONST = "\n".join(f"module {n}(O, IN1, IN2);\n  output O;\n  input IN1;\n  input IN2;\n  assign O = 1'b{v};\nendmodule\n"
                   for n, v in ((ZERO, 0), (ONE, 1)))


def _mask(code: str) -> str:
    """The code with comments blanked out, same length."""
    return re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), code, flags=re.S)


def _tag(path: str) -> str:
    return re.sub(r"\W", "_", path)


class Hierarchy:
    """Modules, instances and UB1BPPG cells of a Verilog source."""

    def __init__(self, code: str):
        self.code = code
        masked = _mask(code)
        self.span: Dict[str, Tuple[int, int]] = {}
        for m in _MODULE.finditer(masked):
            self.span.setdefault(m.group(1), (m.start(), m.end()))
        self.insts: Dict[str, List[Tuple[str, str, Tuple[int, int]]]] = {}
        for name, (s, e) in self.span.items():
            body = masked[s:e]
            head = re.match(r"\s*module\s+\w+", body).end()
            self.insts[name] = [(m.group(1), m.group(2), (s + m.start(1), s + m.end(1)))
                                for m in _INST.finditer(body, head)
                                if m.group(1) in self.span and m.group(1) != name]
        self.cells_of = lru_cache(maxsize=None)(self._cells)

    def _cells(self, mod: str) -> Counter:
        c: Counter = Counter()
        for t, _, _ in self.insts.get(mod, ()):
            m = _PPG.match(t)
            if m:
                c[(int(m.group(1)), int(m.group(2)))] += 1
            else:
                c.update(self.cells_of(t))
        return c

    def multipliers(self, top: str) -> Dict[str, str]:
        """Multiplier instance path ("" for the top itself) -> its module."""
        out: Dict[str, str] = {}

        def walk(mod: str, path: str) -> None:
            cells = self.cells_of(mod)
            if not cells:
                return
            if max(cells.values()) <= 1:
                out[path] = mod
                return
            for t, n, _ in self.insts[mod]:
                walk(t, f"{path}.{n}" if path else n)

        walk(top, "")
        return out

    def matrix(self, mod: str) -> List[Cell]:
        """UB1BPPG cells of a multiplier module, lowest weight first (anti-diagonal, then j)."""
        return sorted(self.cells_of(mod), key=lambda c: (c[0] + c[1], c[1], c[0]))


def diagonal_cells(cells: Sequence[Cell], depth: int) -> int:
    """Number of cells of the whole anti-diagonals below ``depth``."""
    return sum(1 for i, j in cells if i + j < depth)


def compensation(dropped: Sequence[Cell]) -> Set[Cell]:
    """Dropped cells tied to 1 whose weights sum closest to a quarter of the dropped weight (largest first)."""
    target = sum(1 << (i + j) for i, j in dropped) / 4.0
    ones: Set[Cell] = set()
    acc = 0
    for c in sorted(dropped, key=lambda c: (-(c[0] + c[1]), c[1])):
        w = 1 << (c[0] + c[1])
        if abs(acc + w - target) < abs(acc - target):
            ones.add(c)
            acc += w
    return ones


def prune_instances(code: str, top: str, plan: Dict[str, Dict[Cell, int]], h: Optional[Hierarchy] = None) -> str:
    """Code with the cells of each multiplier instance in ``plan`` (path -> {cell: 0 or 1}) tied to constants."""
    h = h or Hierarchy(code)
    mults = h.multipliers(top)
    plan = {p: v for p, v in plan.items() if v}
    unknown = set(plan) - set(mults)
    if unknown:
        raise KeyError(f"not multiplier instances of {top}: {sorted(unknown)}")
    clones: List[Tuple[str, str]] = []
    done: Dict[Tuple[str, str], str] = {}

    def needs(mod: str, path: str, inside: Optional[str]) -> bool:
        if inside is not None:
            return any(c in plan[inside] for c in h.cells_of(mod))
        return path == "" or any(p == path or p.startswith(path + ".") for p in plan)

    def emit(mod: str, path: str, inside: Optional[str]) -> str:
        key = (mod, path)
        if key in done:
            return done[key]
        if inside is None and path in plan:
            inside = path
        s, e = h.span[mod]
        text = h.code[s:e]
        subs = []
        for t, n, (ts, te) in h.insts[mod]:
            child = f"{path}.{n}" if path else n
            m = _PPG.match(t)
            if m:
                if inside is not None:
                    v = plan[inside].get((int(m.group(1)), int(m.group(2))))
                    if v is not None:
                        subs.append((ts - s, te - s, ONE if v else ZERO))
            elif h.cells_of(t) and needs(t, child, inside):
                new = emit(t, child, inside)
                if new != t:
                    subs.append((ts - s, te - s, new))
        if not subs:
            done[key] = mod
            return mod
        for a, b, new in sorted(subs, reverse=True):
            text = text[:a] + new + text[b:]
        if path == "" and mod == top:
            done[key] = mod
            clones.append(("__top__", text))
            return mod
        name = f"{mod}__axu_{_tag(path)}"
        text = re.sub(r"\bmodule\s+" + re.escape(mod) + r"\b", "module " + name, text, count=1)
        clones.append((name, text))
        done[key] = name
        return name

    emit(top, "", None)
    out = code
    extra = []
    for name, text in clones:
        if name == "__top__":
            s, e = h.span[top]
            out = out[:s] + text + out[e:]
        else:
            extra.append(text)
    return out + "\n" + "\n".join(extra) + "\n" + _CONST


class _SigMap:
    """Bits mapped through the module's connections (lhs <- rhs) to their canonical driver bit."""

    def __init__(self, module):
        self.mapping = {}
        for conn in module.connections():
            for lhs, rhs in zip(conn[0].to_sigbit_vector(), conn[1].to_sigbit_vector()):
                self.mapping[lhs] = rhs

    def __call__(self, sig):
        from pyosys import libyosys as ys
        out = ys.SigSpec()
        for bit in ys.SigSpec(sig).to_sigbit_vector():
            while bit in self.mapping:
                bit = self.mapping[bit]
            out.append(bit)
        return out


def fanin_instances(files: Sequence[str], top: str, targets: Iterable[str], paths: Iterable[str]) -> Set[str]:
    """Multiplier instance paths with a cell in the transitive fan-in (through registers) of the target wires."""
    from pyosys import libyosys as ys
    paths = [p for p in paths]
    if "" in paths:
        return {""}
    d = ys.Design()
    ys.run_pass("read_verilog -sv " + " ".join(str(f) for f in files) + f"; hierarchy -top {top}; proc; flatten", d)
    m = d.module(ys.IdString("\\" + top))
    sigmap = _SigMap(m)
    driver: Dict[Tuple[str, int], object] = {}
    for cell in m.cells_.values():
        for pid, sig in cell.connections().items():
            if cell.output(pid):
                for b in sigmap(sig).bits():
                    if b.wire is not None:
                        driver[(b.wire.name.str(), b.offset)] = cell
    todo = []
    for t in targets:
        w = m.wire(ys.IdString("\\" + t))
        if w is None:
            raise KeyError(f"relaxed signal {t!r} not in the flattened {top}")
        todo += [(b.wire.name.str(), b.offset) for b in sigmap(ys.SigSpec(w)).bits() if b.wire is not None]
    seen_bits, seen_cells = set(todo), set()
    while todo:
        cell = driver.get(todo.pop())
        if cell is None or cell.name.str() in seen_cells:
            continue
        seen_cells.add(cell.name.str())
        for pid, sig in cell.connections().items():
            if cell.input(pid):
                for b in sigmap(sig).bits():
                    k = (b.wire.name.str(), b.offset) if b.wire is not None else None
                    if k is not None and k not in seen_bits:
                        seen_bits.add(k)
                        todo.append(k)
    names = {n.replace("$flatten", "").replace("\\", "") for n in seen_cells}
    return {p for p in paths if any(n.startswith(p + ".") for n in names)}
