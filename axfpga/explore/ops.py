"""Per-site RTL operators on a word-level cone netlist (pyosys), for the design-space exploration."""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from axfpga.explore import gates, lir
from axfpga.explore.techniques import STACK
from axfpga.operators import core

OPS = ("trunc", "wire", "msb", "out", "loa", "lpa", "nibble", "ppg", "ppl", "csd") + gates.GATE_OPS + ("lir",)
COMPS = ("zero", "mid")
MAX_WIRE_SITES = 16


def _ys():
    from pyosys import libyosys as ys
    return ys


def _id(name: str):
    return _ys().IdString(name)


def _param_int(cell, name: str, default: int = 0) -> int:
    p = cell.parameters.get(_id(name))
    if p is None:
        return default
    try:
        return int(p.as_int())
    except Exception:
        return default


def _extended(cell, port: str, width: int):
    sig = cell.getPort(_id("\\" + port))
    signed = bool(_param_int(cell, f"\\{port}_SIGNED"))
    s = _ys().SigSpec(sig)
    s.extend_u0(width, signed)
    return s


def _wire_driven_bits(module) -> set:
    """(wire name, offset) of every bit driven by a cell output or a connection."""
    out = set()
    for _, cell in module.cells_.items():
        for pid, sig in cell.connections().items():
            if cell.output(pid):
                for b in sig.bits():
                    if b.wire is not None:
                        out.add((b.wire.name.str(), b.offset))
    for lhs, _ in module.connections():
        for b in lhs.bits():
            if b.wire is not None:
                out.add((b.wire.name.str(), b.offset))
    return out


def _exact_wires(module) -> set:
    """Cone wire names (with the backslash) listed in AXFPGA_EXACT_WIRES: exact name or hierarchical suffix."""
    names = [x.strip().lstrip("\\") for x in os.environ.get("AXFPGA_EXACT_WIRES", "").split(",") if x.strip()]
    out = set()
    for name, _w in module.wires_.items():
        n = name.str().lstrip("\\")
        if any(n == x or n.endswith("." + x) for x in names):
            out.add(name.str())
    return out


def _drives(module, cell) -> list:
    """Bits the cell output Y reaches through plain connections (the named wires it drives)."""
    ys = _ys()
    y = cell.getPort(_id("\\Y")).to_sigbit_vector()
    seen, todo = list(y), list(y)
    rev = {}
    for lhs, rhs in module.connections():
        for lb, rb in zip(lhs.to_sigbit_vector(), rhs.to_sigbit_vector()):
            rev.setdefault(rb, []).append(lb)
    while todo:
        b = todo.pop()
        for nb in rev.get(b, []):
            if nb not in seen:
                seen.append(nb)
                todo.append(nb)
    return seen


def list_sites(module, out_wire: Optional[str] = None, max_wire_sites: int = MAX_WIRE_SITES) -> List[Dict[str, Any]]:
    """Arithmetic, wire and output sites of the cone."""
    exact = _exact_wires(module)
    kinds = {x.strip() for x in os.environ.get("AXFPGA_EXACT_KINDS", "").split(",") if x.strip()}
    held = {sid for sid, cell, k in core._site_cells(module)
            if k in kinds or any(b.wire is not None and b.wire.name.str() in exact for b in _drives(module, cell))}
    sites = []
    for s in core.list_sites(module, out_wire):
        if s["id"] in held:                              # an exact_wires adder / multiplier stays exact
            continue
        s = dict(s)
        if s["kind"] == "out":
            s["ops"] = ["out"]
        else:
            ops = ["trunc"]
            if s["kind"] == "add":
                ops += ["loa", "lpa", "nibble"]
            if s["kind"] == "mul" and not (s["a"]["const"] or s["b"]["const"]):
                ops += ["ppg", "ppl"]
            var = [o for o in (s["a"], s["b"]) if o is not None and not o["const"]]
            s["max_loa"] = s["max_k"]
            s["max_lpa"] = s["max_k"]
            if s["kind"] == "mul" and not (s["a"]["const"] or s["b"]["const"]):
                s["max_ppl"] = len(_ppl_units(s["a"]["eff_width"], s["b"]["eff_width"]))
            csd = _const_csd(module, s["id"]) if s["kind"] == "mul" and len(var) == 1 else None
            if csd and len(csd) > 1:
                ops.append("csd")
                s["max_csd"] = len(csd) - 1          # at least one digit stays
            s["ops"] = ops
            s["max_nibble"] = max(0, (min(o["eff_width"] for o in var) - 1) // 4) if var else 0
            s["max_ppg"] = (s["a"]["eff_width"] + s["b"]["eff_width"] - 2) if s["kind"] == "mul" else 0
        sites.append(s)
    out_name = (out_wire or "").lstrip("\\")
    wires = []
    for name, w in module.wires_.items():
        n = name.str()
        if n.startswith("$") or w.width < 2 or n.lstrip("\\") == out_name or w.port_output:
            continue
        # effective width: drop constant MSBs is not known per wire; use the declared width
        fan = 0
        for _, cell in module.cells_.items():
            for pid, sig in cell.connections().items():
                if not cell.output(pid) and any(b.wire is not None and b.wire.name == name for b in sig.bits()):
                    fan += 1
        if fan == 0:
            continue
        # an axc_precise wire (a Cone input cut at an exact signal) keeps its value: only the exact range trim
        precise = w.has_attribute(_id("\\axc_precise")) or n in exact
        wires.append({"id": f"wire@{n.lstrip(chr(92))}", "kind": "wire", "y_width": w.width, "a": None, "b": None,
                      "max_k": w.width - 1, "max_msb": w.width - 1, "weight": w.width * fan, "fanout": fan,
                      "port": bool(w.port_input), "ops": ["msb"] if precise else ["wire", "msb"]})
    wires.sort(key=lambda s: (-s["weight"], s["id"]))
    return sites + wires[:max_wire_sites]


def _subst_reads(module, wire, k: int, value: int, lo: int = 0) -> None:
    """Every read of wire[lo:lo+k] (cell inputs, connection right-hand sides) sees the constant ``value`` instead."""
    ys = _ys()
    const_bits = [ys.State.S1 if (value >> i) & 1 else ys.State.S0 for i in range(k)]

    def fix(sig):
        changed = False
        bits = []
        for b in sig.bits():
            if b.wire is not None and b.wire.name == wire.name and lo <= b.offset < lo + k:
                bits.append(ys.SigBit(const_bits[b.offset - lo]))
                changed = True
            else:
                bits.append(b)
        return ys.SigSpec(bits) if changed else None

    for _, cell in module.cells_.items():
        for pid, sig in list(cell.connections().items()):
            if not cell.output(pid):
                new = fix(sig)
                if new is not None:
                    cell.setPort(pid, new)
    conns = []
    for lhs, rhs in module.connections():
        new = fix(rhs)
        conns.append((lhs, new if new is not None else rhs))
    module.new_connections(conns)


def _apply_wire(module, name: str, k: int, comp: str) -> None:
    ys = _ys()
    w = module.wire(_id("\\" + name))
    if w is None:
        raise KeyError(f"wire {name} not in the cone")
    k = min(k, w.width - 1)
    if k <= 0:
        return
    if w.port_output:
        core._apply_out(module, name, k, comp)
        return
    _subst_reads(module, w, k, core._comp_value(comp, k))


def _apply_msb(module, name: str, k: int) -> None:
    """Range trimming: every read of the k most-significant bits of the wire sees 0 (exact while the values the
    design sees stay below 2^(width-k); the stimulus and held-out checks decide)."""
    w = module.wire(_id("\\" + name))
    if w is None:
        raise KeyError(f"wire {name} not in the cone")
    k = min(k, w.width - 1)
    if k > 0 and not w.port_output:
        _subst_reads(module, w, k, 0, lo=w.width - k)


def _uniq(module, base: str):
    return module.uniquify(_id("\\" + base))


def _apply_loa(module, cell, k: int):
    """Lower k bits ORed, the upper adder (returned) fed the AND of bit k-1 as carry."""
    ys = _ys()
    y = cell.getPort(_id("\\Y"))
    yw = y.size()
    k = min(k, yw - 1)
    if k <= 0:
        return cell
    a, b = _extended(cell, "A", yw), _extended(cell, "B", yw)
    lo = module.addWire(_uniq(module, "axc_loa_lo"), k)
    module.addOr(_uniq(module, "axc_loa_or"), a.extract(0, k), b.extract(0, k), ys.SigSpec(lo))
    hi_w = yw - k
    cin = module.addWire(_uniq(module, "axc_loa_c"), 1)
    module.addAnd(_uniq(module, "axc_loa_and"), a.extract(k - 1, 1), b.extract(k - 1, 1), ys.SigSpec(cin))
    s1 = module.addWire(_uniq(module, "axc_loa_s1"), hi_w)
    upper = module.addAdd(_uniq(module, "axc_loa_add"), a.extract(k, hi_w), b.extract(k, hi_w), ys.SigSpec(s1))
    cin_ext = ys.SigSpec(cin)
    cin_ext.extend_u0(hi_w, False)
    hi = module.addWire(_uniq(module, "axc_loa_hi"), hi_w)
    module.addAdd(_uniq(module, "axc_loa_addc"), ys.SigSpec(s1), cin_ext, ys.SigSpec(hi))
    new_y = ys.SigSpec(lo)
    new_y.append(ys.SigSpec(hi))
    module.remove(cell)
    module.connect(y, new_y)
    return upper


def _apply_lpa(module, cell, k: int):
    """LUT-predicted adder: low bit i = a_i ^ b_i ^ c_i with the carry c_i predicted from bits i-1 and i-2
    (c_i = g_{i-1} | p_{i-1} g_{i-2}), six inputs per bit (one LUT6); the upper adder (returned) gets c_k as carry."""
    ys = _ys()
    y = cell.getPort(_id("\\Y"))
    yw = y.size()
    k = min(k, yw - 1)
    if k <= 0:
        return cell
    a, b = _extended(cell, "A", yw), _extended(cell, "B", yw)

    def shifted(x, d):
        """bits j - d of x for j = 0..k (constant 0 below bit 0)."""
        out = ys.SigSpec(ys.Const(0, d))
        out.append(x.extract(0, k + 1 - d))
        return out

    def gate(kind, x, z, w):
        o = ys.SigSpec(module.addWire(_uniq(module, f"axc_lpa_{kind}"), w))
        getattr(module, {"and": "addAnd", "or": "addOr", "xor": "addXor"}[kind])(_uniq(module, f"axc_lpa_{kind}_c"), x, z, o)
        return o

    a1, b1, a2, b2 = shifted(a, 1), shifted(b, 1), shifted(a, 2), shifted(b, 2)
    c = gate("or", gate("and", a1, b1, k + 1), gate("and", gate("xor", a1, b1, k + 1), gate("and", a2, b2, k + 1), k + 1), k + 1)
    lo = gate("xor", gate("xor", a.extract(0, k), b.extract(0, k), k), c.extract(0, k), k)
    hi_w = yw - k
    s1 = module.addWire(_uniq(module, "axc_lpa_s1"), hi_w)
    upper = module.addAdd(_uniq(module, "axc_lpa_add"), a.extract(k, hi_w), b.extract(k, hi_w), ys.SigSpec(s1))
    cin = c.extract(k, 1)
    cin.extend_u0(hi_w, False)
    hi = module.addWire(_uniq(module, "axc_lpa_hi"), hi_w)
    module.addAdd(_uniq(module, "axc_lpa_addc"), ys.SigSpec(s1), cin, ys.SigSpec(hi))
    new_y = ys.SigSpec(lo)
    new_y.append(ys.SigSpec(hi))
    module.remove(cell)
    module.connect(y, new_y)
    return upper


def _apply_nibble(module, cell, k: int):
    """Carries into bits 4, 8, .., 4k cut; the cell when nothing is cut, else None."""
    ys = _ys()
    y = cell.getPort(_id("\\Y"))
    yw = y.size()
    k = min(k, (yw - 1) // 4)
    if k <= 0:
        return cell
    a, b = _extended(cell, "A", yw), _extended(cell, "B", yw)
    parts = []
    for s in range(k):
        seg = module.addWire(_uniq(module, "axc_nib"), 4)
        module.addAdd(_uniq(module, "axc_nib_add"), a.extract(4 * s, 4), b.extract(4 * s, 4), ys.SigSpec(seg))
        parts.append(ys.SigSpec(seg))
    hi_w = yw - 4 * k
    hi = module.addWire(_uniq(module, "axc_nib_hi"), hi_w)
    module.addAdd(_uniq(module, "axc_nib_add_hi"), a.extract(4 * k, hi_w), b.extract(4 * k, hi_w), ys.SigSpec(hi))
    new_y = ys.SigSpec()
    for p in parts:
        new_y.append(p)
    new_y.append(ys.SigSpec(hi))
    module.remove(cell)
    module.connect(y, new_y)


def _apply_ppg(module, cell, k: int) -> None:
    """Replace a multiplier by its partial-product array without the products of weight below 2^k."""
    ys = _ys()
    y = cell.getPort(_id("\\Y"))
    yw = y.size()
    if k <= 0:
        return
    sa, sb = bool(_param_int(cell, "\\A_SIGNED")), bool(_param_int(cell, "\\B_SIGNED"))
    a_sig, b_sig = cell.getPort(_id("\\A")), cell.getPort(_id("\\B"))
    n = min(core._effective_width(a_sig), yw)
    m = min(core._effective_width(b_sig), yw)
    signed = sa and sb
    if (sa or sb) and not signed:            # mixed signedness: treat both as signed on one extra bit
        n, m, signed = min(n + 1, yw), min(m + 1, yw), True
    a = ys.SigSpec(a_sig)
    a.extend_u0(max(n, a_sig.size()), sa)
    b = ys.SigSpec(b_sig)
    b.extend_u0(max(m, b_sig.size()), sb)
    a_bits, b_bits = list(a.bits())[:n], list(b.bits())[:m]
    zero = ys.SigBit(ys.State.S0)

    def row(bits_x, bit_y, shift, keep) -> Optional[Any]:
        """(x & {bit_y}) << shift on yw bits, the terms with keep(i) False removed; None when empty."""
        xs = [bits_x[i] if keep(i) else zero for i in range(len(bits_x))]
        if all(x == zero for x in xs) or shift >= yw:
            return None
        width = min(len(xs), yw - shift)
        xs = xs[:width]
        t = module.addWire(_uniq(module, "axc_pp"), width)
        module.addAnd(_uniq(module, "axc_pp_and"), ys.SigSpec(xs), ys.SigSpec(bit_y, width), ys.SigSpec(t))
        out = ys.SigSpec(ys.Const(0, shift)) if shift else ys.SigSpec()
        out.append(ys.SigSpec(t))
        if out.size() < yw:
            out.append(ys.SigSpec(ys.Const(0, yw - out.size())))
        return out

    pos: List[Any] = []
    neg: List[Any] = []
    if not signed:
        for j in range(m):
            r = row(a_bits, b_bits[j], j, lambda i, j=j: i + j >= k)
            if r is not None:
                pos.append(r)
    else:
        for j in range(m - 1):
            r = row(a_bits[:n - 1], b_bits[j], j, lambda i, j=j: i + j >= k)
            if r is not None:
                pos.append(r)
        if n + m - 2 >= k:
            r = row([a_bits[n - 1]], b_bits[m - 1], n + m - 2, lambda i: True)
            if r is not None:
                pos.append(r)
        r = row(b_bits[:m - 1], a_bits[n - 1], n - 1, lambda j: n - 1 + j >= k)
        if r is not None:
            neg.append(r)
        r = row(a_bits[:n - 1], b_bits[m - 1], m - 1, lambda i: i + m - 1 >= k)
        if r is not None:
            neg.append(r)

    def total(terms: List[Any]) -> Any:
        if not terms:
            return ys.SigSpec(ys.Const(0, yw))
        acc = terms[0]
        for t in terms[1:]:
            w = module.addWire(_uniq(module, "axc_pp_sum"), yw)
            module.addAdd(_uniq(module, "axc_pp_add"), acc, t, ys.SigSpec(w))
            acc = ys.SigSpec(w)
        return acc

    p, q = total(pos), total(neg)
    module.remove(cell)
    if neg:
        module.addSub(_uniq(module, "axc_pp_sub"), p, q, y)
    else:
        module.connect(y, p)


def _ppl_units(n: int, m: int) -> List[Tuple[int, int]]:
    """LUT units of an n x m unsigned array multiplier with rows fused in pairs (one LUT6 adds a_i b_2p and
    a_{i-1} b_2p+1 of a column): (pair, column), in weight order; the most-significant pair is never pruned."""
    pairs = (m + 1) // 2
    units = [(p, c) for p in range(max(0, pairs - 1)) for c in range(2 * p, 2 * p + n + 1)]
    return sorted(units, key=lambda u: (u[1], u[0]))


def _apply_ppl(module, cell, k: int, comp: str = "zero") -> None:
    """LUT-granular partial-product pruning (unsigned): the multiplier rebuilt as fused row pairs, the k
    lowest-weight (pair, column) LUT units removed, the most-significant row pair kept exact. comp "mid" adds the
    expected value of the removed terms under uniform operand bits (each a_i b_j is 1 with probability 1/4)."""
    ys = _ys()
    y = cell.getPort(_id("\\Y"))
    yw = y.size()
    if k <= 0:
        return
    a_sig, b_sig = cell.getPort(_id("\\A")), cell.getPort(_id("\\B"))
    n, m = min(core._effective_width(a_sig), yw), min(core._effective_width(b_sig), yw)
    a_bits, b_bits = list(a_sig.bits())[:n], list(b_sig.bits())[:m]
    dropped = set(_ppl_units(n, m)[:k])
    zero = ys.SigBit(ys.State.S0)
    lost = sum(1 << (i + j) for j in range(min(m, yw)) for i in range(n)
               if i + j < yw and (j // 2, i + 2 * (j // 2) + (j % 2)) in dropped)
    bias = (lost + 2) // 4 if comp == "mid" else 0

    def row(j: int, p: int) -> Optional[Any]:
        """(a & {b_j}) << j on yw bits without the terms of dropped units."""
        if j >= m or j >= yw:
            return None
        xs = [a_bits[i] if (p, i + 2 * p + (1 if j % 2 else 0)) not in dropped else zero for i in range(n)]
        xs = xs[:yw - j]
        if all(x == zero for x in xs):
            return None
        t = module.addWire(_uniq(module, "axc_ppl"), len(xs))
        module.addAnd(_uniq(module, "axc_ppl_and"), ys.SigSpec(xs), ys.SigSpec(b_bits[j], len(xs)), ys.SigSpec(t))
        out = ys.SigSpec(ys.Const(0, j)) if j else ys.SigSpec()
        out.append(ys.SigSpec(t))
        if out.size() < yw:
            out.append(ys.SigSpec(ys.Const(0, yw - out.size())))
        return out

    def add(x, z, tag):
        w = module.addWire(_uniq(module, tag), yw)
        module.addAdd(_uniq(module, tag + "_c"), x, z, ys.SigSpec(w))
        return ys.SigSpec(w)

    sums = []
    for p in range((m + 1) // 2):
        rs = [r for r in (row(2 * p, p), row(2 * p + 1, p)) if r is not None]
        if rs:
            sums.append(rs[0] if len(rs) == 1 else add(rs[0], rs[1], "axc_ppl_pair"))
    module.remove(cell)
    if not sums:
        module.connect(y, ys.SigSpec(ys.Const(0, yw)))
        return
    acc = sums[0]
    for t in sums[1:]:
        acc = add(acc, t, "axc_ppl_sum")
    if bias:
        # the constant only when both operands are non-zero, so x*0 = 0*y = 0 stays exact
        nz = module.addWire(_uniq(module, "axc_ppl_nz"), 1)
        na = module.addWire(_uniq(module, "axc_ppl_na"), 1)
        nb = module.addWire(_uniq(module, "axc_ppl_nb"), 1)
        module.addReduceOr(_uniq(module, "axc_ppl_ra"), ys.SigSpec(a_bits), ys.SigSpec(na))
        module.addReduceOr(_uniq(module, "axc_ppl_rb"), ys.SigSpec(b_bits), ys.SigSpec(nb))
        module.addAnd(_uniq(module, "axc_ppl_and_nz"), ys.SigSpec(na), ys.SigSpec(nb), ys.SigSpec(nz))
        const = module.addWire(_uniq(module, "axc_ppl_bias_v"), yw)
        module.addAnd(_uniq(module, "axc_ppl_bias_g"), ys.SigSpec(ys.Const(bias, yw)), ys.SigSpec(ys.SigBit(nz), yw),
                      ys.SigSpec(const))
        acc = add(acc, ys.SigSpec(const), "axc_ppl_bias")
    module.connect(y, acc)


def _csd(v: int) -> List[Tuple[int, int]]:
    """Canonical signed digits of v: (position, +1 / -1), least significant first."""
    out, i = [], 0
    while v:
        if v & 1:
            d = 2 - (v & 3)          # +1 when v = 1 mod 4, -1 when v = 3 mod 4
            out.append((i, d))
            v -= d
        v >>= 1
        i += 1
    return out


def _const_operand(cell) -> Optional[Tuple[str, int]]:
    """(variable port, signed constant value) of a multiplier with exactly one constant operand."""
    signed = bool(_param_int(cell, "\\A_SIGNED")) and bool(_param_int(cell, "\\B_SIGNED"))
    for cport, vport in (("A", "B"), ("B", "A")):
        sig = cell.getPort(_id("\\" + cport))
        if core._is_const(sig) and not core._is_const(cell.getPort(_id("\\" + vport))):
            bits = [1 if b.data == _ys().State.S1 else 0 for b in sig.bits()]
            v = sum(x << i for i, x in enumerate(bits))
            if signed and bits and bits[-1]:
                v -= 1 << len(bits)
            return vport, v
    return None


def _const_csd(module, sid: str) -> Optional[List[Tuple[int, int]]]:
    for s, cell, kind in core._site_cells(module):
        if s == sid and kind == "mul":
            co = _const_operand(cell)
            return _csd(co[1]) if co else None
    return None


def _apply_csd(module, cell, k: int) -> None:
    """Constant multiplier as shift-and-add of the constant's canonical signed digits, the k least-significant
    nonzero digits dropped (each one an adder less)."""
    ys = _ys()
    y = cell.getPort(_id("\\Y"))
    yw = y.size()
    co = _const_operand(cell)
    if co is None or k <= 0:
        return
    vport, value = co
    digits = _csd(value)
    keep = digits[min(k, len(digits) - 1):]
    signed = bool(_param_int(cell, "\\A_SIGNED")) and bool(_param_int(cell, "\\B_SIGNED"))
    x = ys.SigSpec(cell.getPort(_id("\\" + vport)))
    x.extend_u0(yw, signed)

    def term(pos: int) -> Any:
        t = ys.SigSpec(ys.Const(0, pos)) if pos else ys.SigSpec()
        t.append(x.extract(0, yw - pos))
        return t

    pos_t = [term(p) for p, d in keep if d > 0 and p < yw]
    neg_t = [term(p) for p, d in keep if d < 0 and p < yw]

    def total(ts):
        if not ts:
            return ys.SigSpec(ys.Const(0, yw))
        acc = ts[0]
        for t in ts[1:]:
            w = module.addWire(_uniq(module, "axc_csd_sum"), yw)
            module.addAdd(_uniq(module, "axc_csd_add"), acc, t, ys.SigSpec(w))
            acc = ys.SigSpec(w)
        return acc

    p, q = total(pos_t), total(neg_t)
    module.remove(cell)
    if neg_t:
        module.addSub(_uniq(module, "axc_csd_sub"), p, q, y)
    else:
        module.connect(y, p)


def gate_sites(cone: str, module: Optional[str], out_wire: Optional[str], when: str = "auto") -> List[Dict[str, Any]]:
    """Sites of a gate-level arithmetic cone: partial products and columns. when: "auto" only for a cone without
    word-level arithmetic cells, "on" also beside them, "off" never. The LUT site of lir (kind "lut") is listed
    whenever AXFPGA_TECHNIQUES contains lir."""
    extra: List[Dict[str, Any]] = []
    if lir.enabled():
        extra = lir.sites(*core.load(cone, module))
    if when == "off":
        return extra
    d, m = core.load(cone, module)
    if when == "auto" and core._site_cells(m):
        return extra
    gates.to_gates(d)
    view = gates.analyze(m)
    if view is None:
        return extra
    return gates.sites(view) + extra


ORDER = ("out", "wire", "msb", "trunc", "csd", "ppg", "ppl", "loa", "lpa", "nibble", "gppg", "gcut", "gloa", "gtrunc", "lir")


def _per_site(genome: Dict[str, Dict[str, Any]]) -> Dict[str, List[Tuple[str, Dict[str, Any]]]]:
    """Genes by site, in operator order (a stacked gene "<site>|<operator>" joins its site), depth 0 left out."""
    per: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for key, g in genome.items():
        if int(g.get("k", 0)) <= 0:
            continue
        sid, _, op = key.partition(STACK)
        op = op or g.get("op", "trunc")
        if op not in OPS:
            raise ValueError(f"unknown operator {op!r} for site {sid}")
        per.setdefault(sid, []).append((key, dict(g, op=op)))
    for v in per.values():
        v.sort(key=lambda e: ORDER.index(e[1]["op"]))
    return per


def _apply_gates(design, module, per: Dict[str, List[Tuple[str, Dict[str, Any]]]]) -> List[str]:
    """Gate genes, on the cone mapped to one-bit gates: partial products first, then the columns."""
    todo = [e for sid in sorted(per, key=lambda s: s != "gate@pp") if sid.startswith("gate@") for e in per[sid]]
    if not todo:
        return []
    if design is None:
        raise ValueError("gate operators need the design")
    gates.to_gates(design)
    view = gates.analyze(module)
    if view is None:
        raise ValueError("the cone is not a gate-level arithmetic netlist")
    for key, g in todo:
        if g["op"] not in gates.GATE_OPS:
            raise ValueError(f"operator {g['op']!r} on a gate site")
        gates.apply(module, view, g["op"], int(g["k"]))
    return [key for key, _ in todo]


def apply_genome(module, genome: Dict[str, Dict[str, Any]], out_wire: Optional[str] = None, design=None) -> List[str]:
    """Apply a genome in place (genes with k = 0 are skipped); returns the applied genes. The operators of one site
    apply in ORDER, each to what the one before left: truncation keeps the cell, a lower-part OR hands its upper
    adder to the carry cut."""
    per = _per_site(untie(genome))
    luts = [e for sid in sorted(per) if sid.startswith("lut@") for e in per.pop(sid)]
    done = _apply_gates(design, module, per)
    cells = {sid: (cell, kind) for sid, cell, kind in core._site_cells(module)}
    for sid in sorted(per):
        if sid.startswith("gate@"):
            continue
        cell, kind = cells.get(sid, (None, None))
        for key, g in per[sid]:
            op, k, comp = g["op"], int(g["k"]), g.get("comp", "zero")
            if op == "out":
                if out_wire is None:
                    raise ValueError("output site without an output wire")
                core._apply_out(module, out_wire, k, comp)
            elif op == "wire":
                _apply_wire(module, sid.split("@", 1)[1], k, comp)
            elif op == "msb":
                _apply_msb(module, sid.split("@", 1)[1], k)
            elif cell is None:
                if sid not in cells:
                    raise KeyError(f"site {sid} not found in the cone")
                continue                       # an earlier operator replaced the cell by logic this one cannot take
            elif op == "trunc":
                core._apply_trunc(module, cell, kind, k, comp)
            elif op == "loa":
                cell = _apply_loa(module, cell, k)
            elif op == "lpa":
                cell = _apply_lpa(module, cell, k)
            elif op == "ppl":
                _apply_ppl(module, cell, k, comp)
                cell = None
            elif op == "csd":
                _apply_csd(module, cell, k)
                cell = None
            elif op == "nibble":
                cell = _apply_nibble(module, cell, k)
            elif op == "ppg":
                _apply_ppg(module, cell, k)
                cell = None
            else:
                raise ValueError(f"operator {op!r} on a word-level site")
            done.append(key)
    for key, g in luts:                        # netlist operator: last, on what the word and gate operators left
        if g["op"] != "lir":
            raise ValueError(f"operator {g['op']!r} on a LUT site")
        if design is None:
            raise ValueError("lir needs the design")
        lir.apply(design, module, int(g["k"]))
        done.append(key)
    return done


TIE_SEP = "+"


def tie_key(site_id: str) -> str:
    """Class of a site: copies of one RTL operation (a "#n" suffix) and wires of sibling instances
    (an index in a hierarchy segment, e.g. pe01 or gen[3]) share a class."""
    sid = re.sub(r"#\d+$", "", site_id)
    kind, _, rest = sid.partition("@")
    if kind != "wire":
        return sid
    segs = rest.split(".")
    segs = [re.sub(r"\d+", "*", x) if i < len(segs) - 1 else x for i, x in enumerate(segs)]
    return f"{kind}@" + ".".join(segs)


def tie_sites(sites: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge the sites of a class into one site whose gene drives every member (the most restrictive depths kept)."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for s in sites:
        key = s["id"] if s["kind"] in ("out",) or s["id"].startswith("gate@") else tie_key(s["id"])
        groups.setdefault(key, []).append(s)
    out = []
    for key, mem in groups.items():
        if len(mem) == 1:
            out.append(mem[0])
            continue
        t = dict(mem[0], id=TIE_SEP.join(m["id"] for m in mem), members=[m["id"] for m in mem], tie=key)
        t["ops"] = [o for o in mem[0]["ops"] if all(o in m["ops"] for m in mem)]
        for k in [k for k in t if k.startswith("max_")]:
            t[k] = min(int(m.get(k, 0)) for m in mem)
        t["weight"] = sum(m.get("weight", 1) for m in mem)
        out.append(t)
    return out


def tie_enabled() -> bool:
    return os.environ.get("AXFPGA_TIE", "").strip().lower() in ("1", "true", "yes", "on")


def untie(genome: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """A gene on a tied site (ids joined by TIE_SEP) becomes one gene per member."""
    out: Dict[str, Dict[str, Any]] = {}
    for key, g in genome.items():
        sid, sep, op = key.partition(STACK)
        for m in sid.split(TIE_SEP):
            out[m + sep + op] = g
    return out


def run_batch(spec: Dict[str, Any]) -> Dict[str, Any]:
    """spec: {"cone", "module"?, "out_wire"?, "list_sites"?, "genomes": {name: genome}, "out_dir"}."""
    result: Dict[str, Any] = {"sites": [], "written": {}, "errors": {}}
    if spec.get("list_sites"):
        _, m = core.load(spec["cone"], spec.get("module"))
        result["sites"] = list_sites(m, spec.get("out_wire"), int(spec.get("max_wire_sites", MAX_WIRE_SITES)))
        result["sites"] += gate_sites(spec["cone"], spec.get("module"), spec.get("out_wire"), spec.get("gate_sites", "auto"))
        if tie_enabled():
            result["sites"] = tie_sites(result["sites"])
    for name, genome in spec.get("genomes", {}).items():
        try:
            d, m = core.load(spec["cone"], spec.get("module"))
            apply_genome(m, genome, spec.get("out_wire"), d)
            path = os.path.join(spec["out_dir"], f"{name}.v")
            core.write(d, path)
            result["written"][name] = path
        except Exception as exc:
            result["errors"][name] = f"{type(exc).__name__}: {exc}"
    return result


def main(argv: Optional[List[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    spec = json.loads(open(argv[0]).read())
    res = run_batch(spec)
    open(argv[1], "w").write(json.dumps(res))


if __name__ == "__main__":
    main()
