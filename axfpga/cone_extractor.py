"""RTLIL Relaxability Inference and Submodule Extractor using Pyosys."""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from pyosys import libyosys as ys


logger = logging.getLogger("cone_extractor")


def decode_attr(attr_val: Any, default: Any = None) -> Any:
    """Decode a Yosys RTLIL Const attribute into a Python primitive."""
    if attr_val is None:
        return default
    flags = getattr(attr_val, "flags", None)
    if isinstance(flags, int) and not flags & 1 and hasattr(attr_val, "as_int"):
        try:
            return attr_val.as_int()
        except Exception:
            pass
    try:
        s = attr_val.decode_string()
        if s and all(c.isprintable() for c in s):
            return s
    except Exception:
        pass
    if hasattr(attr_val, "as_int"):
        try:
            return attr_val.as_int()
        except Exception:
            pass
    try:
        return attr_val.as_string()
    except Exception:
        return default


class DSU:
    """Disjoint Set Union for wire bit alias resolution."""

    def __init__(self) -> None:
        self.parent: Dict[Tuple[str, int], Tuple[str, int]] = {}

    def find(self, item: Tuple[str, int]) -> Tuple[str, int]:
        if item not in self.parent:
            self.parent[item] = item
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, a: Tuple[str, int], b: Tuple[str, int]) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[ra] = rb


class ConeExtractor:
    """Extracts safe approximate combinational cones from annotated Verilog."""

    def __init__(
        self,
        verilog_path: str | Path | List[str | Path],
        top_module: Optional[str] = None,
        decompose_operators: bool = False,
        through_registers: bool = False,
        fold_resets: bool = False,
    ):
        if isinstance(verilog_path, (list, tuple)):
            self.verilog_paths = [Path(p).resolve() for p in verilog_path]
            self.verilog_path = self.verilog_paths[0]
        else:
            self.verilog_path = Path(verilog_path).resolve()
            self.verilog_paths = [self.verilog_path]
        self.top_module_name = top_module
        self.decompose_operators = decompose_operators
        self.through_registers = through_registers      # also report the arithmetic behind internal registers (see below)
        self.fold_resets = fold_resets      # opt_dff: reset/enable muxes into the flip-flops, so their D is the data net
        self.design = ys.Design()

    def elaborate(self) -> ys.Module:
        """Elaborate behavioral blocks into RTLIL netlist, protecting memory primitives."""
        top_cmd = f"hierarchy -check -top {self.top_module_name}" if self.top_module_name else "hierarchy -check -auto-top"
        decomp_cmd = "; alumacc; techmap; opt_clean" if self.decompose_operators else ""
        read_cmd = " ".join(f"read_verilog -sv {p};" for p in self.verilog_paths)
        
        # Step 1: Read files and elaborate behavioral processes with unmapped memories
        pre_cmd = f"{read_cmd} {top_cmd}; proc; memory -nomap;"
        logger.info("Executing Pyosys elaboration frontend: %s", pre_cmd)
        ys.run_pass(pre_cmd, self.design)

        for mod_name, mod in self.design.modules_.items():
            name_str = mod_name.str().lstrip("\\").lower()
            has_mem = len(mod.memories) > 0
            if not has_mem:
                for _, cell in mod.cells_.items():
                    c_type = cell.type.str().lower()
                    if "mem" in c_type:
                        has_mem = True
                        break
            if has_mem or any(tag in name_str for tag in ("_lut", "_rom", "_ram", "_table", "sin", "cos")):
                mod.attributes[ys.IdString("\\keep_hierarchy")] = ys.Const(1)
                logger.info("Preserving memory/lookup hierarchy for module: %s", mod_name.str())

        # Step 3: Flatten combinational/arithmetic logic (preserving protected memory modules)
        fold = "; opt_dff" if self.fold_resets else ""
        post_cmd = f"setattr -set keep_hierarchy 1 t:*_lut t:*_rom t:*_ram t:*mem* t:*_table; flatten; opt_expr{fold}{decomp_cmd}; opt_clean"
        logger.info("Executing Pyosys selective flattening: %s", post_cmd)
        ys.run_pass(post_cmd, self.design)

        # Clear keep_hierarchy so top_shell.v does not bake keep_hierarchy into Verilog AST
        ys.run_pass("setattr -unset keep_hierarchy;", self.design)
        for _, mod in self.design.modules_.items():
            if ys.IdString("\\keep_hierarchy") in mod.attributes:
                del mod.attributes[ys.IdString("\\keep_hierarchy")]

        top = self.design.top_module()
        if top is None:
            raise RuntimeError(f"Could not find top module in {self.verilog_path}")

        self.top_module_name = top.name.str().lstrip("\\")
        return top

    @staticmethod
    def is_sequential_cell(cell: ys.Cell) -> bool:
        """Check if cell is a sequential element (FF, Latch, or Memory)."""
        if cell.is_builtin_ff() or cell.is_mem_cell():
            return True
        cell_type = cell.type.str()
        seq_prefixes = (
            "$dff", "$adff", "$sdff", "$aldff", "$sdffe", "$sdffce",
            "$dlatch", "$sr", "$ff", "$mem", "$_DFF", "$_DLATCH"
        )
        return cell_type.startswith(seq_prefixes)

    def extract_safe_cone(
        self,
        submod_tag: str = "axc_cone_0",
        out_submod_path: Optional[str | Path] = None,
        out_top_path: Optional[str | Path] = None,
        out_meta_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Perform relaxability analysis and partition the safe cone."""
        top = self.elaborate()
        modules_before = set(m.str() for m in self.design.modules_.keys())

        dsu = DSU()

        # 1. Resolve wire-to-wire aliases from top.connections()
        for conn in top.connections():
            lhs, rhs = conn[0], conn[1]
            for b_l, b_r in zip(lhs, rhs):
                if b_l.wire and b_r.wire:
                    dsu.union(
                        (b_l.wire.name.str(), b_l.offset),
                        (b_r.wire.name.str(), b_r.offset)
                    )

        # 2. Build cell adjacency maps
        bit_drivers: Dict[Tuple[str, int], str] = {}
        cell_inputs: Dict[str, Set[Tuple[str, int]]] = {}
        cell_outputs: Dict[str, Set[Tuple[str, int]]] = {}
        seq_cells: Set[str] = set()

        for cname_id, cell in top.cells_.items():
            cname = cname_id.str()
            if cell.type.str() == "$scopeinfo":
                continue
            is_seq = self.is_sequential_cell(cell)
            is_hier = cell.type.str().startswith("\\") or (cell.type in self.design.modules_)
            is_mem = any(tag in cell.type.str().lower() for tag in ("_lut", "_rom", "_ram", "_table", "mem"))
            if is_seq:
                seq_cells.add(cname)
            cell_inputs[cname] = set()
            cell_outputs[cname] = set()

            for pname, sig in cell.connections().items():
                is_out = cell.output(pname)
                is_in = cell.input(pname)
                for b in sig:
                    if b.wire:
                        c_b = dsu.find((b.wire.name.str(), b.offset))
                        if is_out:
                            cell_outputs[cname].add(c_b)
                            if not is_seq and not is_hier and not is_mem:
                                bit_drivers[c_b] = cname
                        if is_in:
                            cell_inputs[cname].add(c_b)

        # 3. Collect relaxed and precise seed signals
        relax_seeds: Set[Tuple[str, int]] = set()
        precise_seeds: Set[Tuple[str, int]] = set()
        relaxed_signals_meta: List[Dict[str, Any]] = []

        attr_relax_id = ys.IdString(r"\axc_relax")
        attr_precise_id = ys.IdString(r"\axc_precise")
        attr_metric_id = ys.IdString(r"\axc_metric")
        attr_bound_id = ys.IdString(r"\axc_bound")
        attr_lsb_id = ys.IdString(r"\axc_lsb_width")

        port_meta: Dict[str, Any] = {}
        default_precise: Dict[str, Set[Tuple[str, int]]] = {}
        for wname_id, wire in top.wires_.items():
            wname = wname_id.str()
            raw_attrs = self._collect_axc_attrs(wire)
            if "axc_clock" in raw_attrs or "axc_reset" in raw_attrs:
                if not wire.port_input:
                    raise ValueError(f"axc_clock/axc_reset on '{wname.lstrip(chr(92))}': "
                                     f"only input ports can be clock or reset")
                self._record_port_roles(port_meta, wname.lstrip("\\"), raw_attrs)
            has_relax = wire.has_attribute(attr_relax_id)
            has_precise = wire.has_attribute(attr_precise_id)

            if has_relax:
                metric = "WCE"   # same default as flow.py: axc_bound is a worst-case bound unless axc_metric says otherwise
                if wire.has_attribute(attr_metric_id):
                    metric = str(decode_attr(wire.attributes[attr_metric_id], "WCE"))

                # No default: a missing bound used to become 0.05, i.e. an integer WCE bound of 0.
                bound: Optional[float] = None
                if wire.has_attribute(attr_bound_id):
                    bound_val = decode_attr(wire.attributes[attr_bound_id], None)
                    try:
                        bound = float(bound_val)
                    except (ValueError, TypeError):
                        raise ValueError(f"axc_bound of '{wname.lstrip(chr(92))}' is not a number: {bound_val!r}")
                elif "wce" not in str(raw_attrs.get("axc_quality", "")).lower() and "axc_internal" not in raw_attrs:
                    logger.warning("(* axc_relax *) wire '%s' has no axc_bound; a bound must be given "
                                   "(attribute or override) before approximation", wname.lstrip("\\"))

                lsb_w = wire.width
                if wire.has_attribute(attr_lsb_id):
                    lsb_w_val = decode_attr(wire.attributes[attr_lsb_id], wire.width)
                    try:
                        lsb_w = int(lsb_w_val)
                    except (ValueError, TypeError):
                        lsb_w = wire.width

                lsb_w = max(0, min(lsb_w, wire.width))

                sig_meta: Dict[str, Any] = {
                    "wire": wname.lstrip("\\"),
                    "width": wire.width,
                    "metric": metric,
                    "bound": bound,
                    "lsb_width": lsb_w,
                }
                if "axc_internal" in raw_attrs or not (wire.port_output or wire.port_input):
                    sig_meta["internal"] = True     # error measured on another relaxed wire
                from axfpga.quality.attrs import has_phase2_attrs, parse_wire_attrs
                if has_phase2_attrs(raw_attrs):
                    wq = parse_wire_attrs(raw_attrs, sig_meta["wire"], wire.width)
                    sig_meta["quality"] = wq.to_dict()
                    sig_meta["reserved"] = dict(wq.reserved)
                    if wq.wce_bound is not None:
                        sig_meta["bound"] = wq.wce_bound
                if sig_meta.get("internal"):
                    sig_meta["kind"] = "internal" if sig_meta.get("bound") is not None else "region"
                else:
                    sig_meta["kind"] = "output"
                sig_meta["instances"] = [sig_meta["wire"]]
                relaxed_signals_meta.append(sig_meta)

                if self.decompose_operators and lsb_w < wire.width:
                    for i in range(lsb_w):
                        relax_seeds.add(dsu.find((wname, i)))
                    for i in range(lsb_w, wire.width):
                        precise_seeds.add(dsu.find((wname, i)))
                else:
                    if lsb_w < wire.width:
                        logger.warning(
                            "[AxSYS:WARN] Signal '%s' specifies axc_lsb_width=%d < %d on word-level operators. Slicing requires decompose_operators=True (or --decompose); treating full word as candidate cone.",
                            wname.lstrip("\\"), lsb_w, wire.width
                        )
                    for i in range(wire.width):
                        relax_seeds.add(dsu.find((wname, i)))

            if has_precise:
                for i in range(wire.width):
                    precise_seeds.add(dsu.find((wname, i)))
            elif wire.port_output and not has_relax and "axc_dont_care" in raw_attrs:
                port_meta.setdefault("dont_care", []).append(wname.lstrip("\\"))
            elif wire.port_output and not has_relax:
                # Unannotated primary outputs default to precise
                default_precise[wname] = {dsu.find((wname, i)) for i in range(wire.width)}
                for i in range(wire.width):
                    precise_seeds.add(dsu.find((wname, i)))

        fallback_seeds, fallback_stop = self._fallback_outputs(top, dsu, cell_inputs, cell_outputs, relaxed_signals_meta,
                                                               default_precise, precise_seeds)

        changed = True
        while changed:
            old_len = len(relax_seeds)

            # 4a. Propagate relax_seeds across protected memory / hierarchical lookup blocks
            for cname_id, cell in top.cells_.items():
                cname = cname_id.str()
                is_hier = cell.type.str().startswith("\\") or (cell.type in self.design.modules_)
                is_mem = any(tag in cell.type.str().lower() for tag in ("_lut", "_rom", "_ram", "_table", "mem"))
                if is_hier or is_mem:
                    if any(b in relax_seeds for b in cell_outputs[cname]):
                        for in_b in cell_inputs[cname]:
                            relax_seeds.add(in_b)

            # 4b. Propagate relax_seeds across sequential flip-flops (Q -> D)
            for cname in seq_cells:
                cell = top.cell(ys.IdString(cname))
                relaxed_q_indices: Set[int] = set()
                for pname, sig in cell.connections().items():
                    if cell.output(pname):
                        for idx, b in enumerate(sig):
                            if b.wire and dsu.find((b.wire.name.str(), b.offset)) in relax_seeds:
                                relaxed_q_indices.add(idx)

                for pname, sig in cell.connections().items():
                    if cell.input(pname):
                        pname_str = pname.str().upper()
                        is_data_in = pname_str in (r"\D", r"\DATA")
                        for idx, b in enumerate(sig):
                            if b.wire:
                                canon_b = dsu.find((b.wire.name.str(), b.offset))
                                if is_data_in and idx in relaxed_q_indices:
                                    relax_seeds.add(canon_b)

            changed = (len(relax_seeds) > old_len)

        precise_annotated = set(precise_seeds)           # before 4c: used by the through-registers analysis

        # 4c. Collect precise seeds from unrelaxed sequential cell inputs and control pins
        for cname in seq_cells:
            cell = top.cell(ys.IdString(cname))
            relaxed_q_indices = set()
            for pname, sig in cell.connections().items():
                if cell.output(pname):
                    for idx, b in enumerate(sig):
                        if b.wire and dsu.find((b.wire.name.str(), b.offset)) in relax_seeds:
                            relaxed_q_indices.add(idx)

            for pname, sig in cell.connections().items():
                if cell.input(pname):
                    pname_str = pname.str().upper()
                    is_data_in = pname_str in (r"\D", r"\DATA")
                    for idx, b in enumerate(sig):
                        if b.wire:
                            canon_b = dsu.find((b.wire.name.str(), b.offset))
                            if not (is_data_in and idx in relaxed_q_indices) and canon_b not in relax_seeds:
                                precise_seeds.add(canon_b)

        if not relax_seeds:
            logger.warning("No (* axc_relax *) signals found in design %s.", self.top_module_name)
            return {
                "top_module": self.top_module_name,
                "status": "NO_RELAX_SIGNALS",
                **port_meta,
                "safe_cells": [],
                "relaxed_signals": [],
            }

        # 5. Backward BFS for C_precise; from fallback outputs it stops at the bounded internal wires
        c_precise: Set[str] = set()
        for seeds, stop in ((precise_seeds, set()), (fallback_seeds, fallback_stop)):
            queue = deque(b for b in seeds if b not in stop)
            visited = set(queue)
            while queue:
                b = queue.popleft()
                if b in stop or b not in bit_drivers:
                    continue
                cell_name = bit_drivers[b]
                if cell_name not in c_precise:
                    c_precise.add(cell_name)
                    for in_b in cell_inputs[cell_name]:
                        if in_b not in visited:
                            visited.add(in_b)
                            queue.append(in_b)

        # 6. Backward BFS for C_relax
        c_relax: Set[str] = set()
        queue = deque(relax_seeds)
        visited = set(queue)
        while queue:
            b = queue.popleft()
            if b in bit_drivers:
                cell_name = bit_drivers[b]
                if cell_name not in c_relax:
                    c_relax.add(cell_name)
                    for in_b in cell_inputs[cell_name]:
                        if in_b not in visited:
                            visited.add(in_b)
                            queue.append(in_b)

        # 7. Safe candidate set
        c_safe = c_relax - c_precise
        logger.info(
            "Cone analysis complete: |C_relax|=%d, |C_precise|=%d, |C_safe|=%d",
            len(c_relax), len(c_precise), len(c_safe)
        )

        through = None
        if self.through_registers:
            through = self._through_registers(top, dsu, bit_drivers, cell_inputs, seq_cells, relax_seeds, precise_annotated, c_safe)

        if not c_safe:
            logger.warning("Safe cell set is empty. Candidate logic was entirely tainted by precise signals.")
            empty = {
                "top_module": self.top_module_name,
                "status": "TAINTED_EMPTY_SAFE_SET",
                **port_meta,
                "safe_cells": [],
                "relaxed_signals": relaxed_signals_meta,
            }
            if through is not None:
                empty["through_registers"] = through
            if out_meta_path:
                Path(out_meta_path).resolve().parent.mkdir(parents=True, exist_ok=True)
                Path(out_meta_path).write_text(json.dumps(empty, indent=2), encoding="utf-8")
            return empty

        # Count cell types
        cell_types = Counter()
        for cname in c_safe:
            cell = top.cell(ys.IdString(cname))
            if cell:
                cell_types[cell.type.str()] += 1

        # 8. Partition c_safe into disjoint connected components (Gap 2)
        components = self._find_connected_components(
            c_safe=c_safe,
            cell_inputs=cell_inputs,
            cell_outputs=cell_outputs,
            dsu=dsu,
            relaxed_signals_meta=relaxed_signals_meta,
        )
        parts = len(components)
        merged = parts > 1
        if merged:
            components = [set(c_safe)]          # every relaxed signal is measured: one Cone holds every part
        logger.info(
            "Partitioned %d safe cells into %d disjoint connected component(s)",
            len(c_safe), len(components)
        )

        # 9. Tag cells with \submod attribute per component
        submod_attr_id = ys.IdString(r"\submod")
        component_tags: List[str] = []
        for idx, comp in enumerate(components):
            tag = submod_tag if len(components) == 1 else f"{submod_tag}_{idx}"
            component_tags.append(tag)
            for cname in comp:
                cell = top.cell(ys.IdString(cname))
                if cell:
                    cell.set_string_attribute(submod_attr_id, tag)

        # 10. Check for sequential feedback loops (Gap 4)
        has_any_feedback = False
        all_feedback_regs: List[str] = []
        cone_feedback_info: Dict[str, Dict[str, Any]] = {}

        accumulating = {"$add", "$sub", "$mul", "$macc", "$alu", "$neg", "$div", "$mod"}

        def through_arith(comp: Set[str], q: Set[Tuple[str, int]], d: Set[Tuple[str, int]]) -> bool:
            """A path from Q to D inside the component passes an arithmetic cell (a hold mux alone does not)."""
            readers: Dict[Tuple[str, int], List[str]] = {}
            for c in comp:
                for b in cell_inputs[c]:
                    readers.setdefault(b, []).append(c)
            seen: Set[Tuple[str, bool]] = set()
            stack = [(c, False) for b in q for c in readers.get(b, [])]
            while stack:
                c, arith = stack.pop()
                cell = top.cell(ys.IdString(c))
                arith = arith or (cell is not None and cell.type.str() in accumulating)
                if (c, arith) in seen:
                    continue
                seen.add((c, arith))
                if arith and cell_outputs[c] & d:
                    return True
                stack += [(n, arith) for b in cell_outputs[c] for n in readers.get(b, [])]
            return False

        for tag, comp in zip(component_tags, components):
            comp_inputs: Set[Tuple[str, int]] = set().union(*(cell_inputs[c] for c in comp))
            comp_outputs: Set[Tuple[str, int]] = set().union(*(cell_outputs[c] for c in comp))
            comp_feedback_regs: List[str] = []

            for cname in seq_cells:
                cell = top.cell(ys.IdString(cname))
                if not cell:
                    continue
                q_bits: Set[Tuple[str, int]] = set()
                d_bits: Set[Tuple[str, int]] = set()
                for pname, sig in cell.connections().items():
                    if cell.output(pname):
                        for b in sig:
                            if b.wire:
                                q_bits.add(dsu.find((b.wire.name.str(), b.offset)))
                    if cell.input(pname):
                        pname_str = pname.str().upper()
                        if pname_str in (r"\D", r"\DATA"):
                            for b in sig:
                                if b.wire:
                                    d_bits.add(dsu.find((b.wire.name.str(), b.offset)))

                if (q_bits & comp_inputs) and (d_bits & comp_outputs) and through_arith(comp, q_bits, d_bits):
                    clean_reg = cname.lstrip("\\")
                    q_wire_names = []
                    for pname, sig in cell.connections().items():
                        if cell.output(pname):
                            for b in sig:
                                if b.wire:
                                    q_wire_names.append(b.wire.name.str().lstrip("\\"))
                    reg_desc = f"{clean_reg} ({', '.join(sorted(list(set(q_wire_names))))})" if q_wire_names else clean_reg
                    comp_feedback_regs.append(reg_desc)
                    (logger.debug if merged else logger.warning)(
                        "[AxSYS:WARN] Sequential feedback loop detected on register '%s' with cone '%s'. DC bias error drift can accumulate over time.",
                        reg_desc, tag
                    )

            if merged and comp_feedback_regs:
                logger.info("Cone '%s': %d register(s) both read and fed by the merged Cone (pipelines and accumulators)",
                            tag, len(comp_feedback_regs))
            has_fb = len(comp_feedback_regs) > 0
            if has_fb:
                has_any_feedback = True
                all_feedback_regs.extend(comp_feedback_regs)

            cone_feedback_info[tag] = {
                "has_sequential_feedback": has_fb,
                "feedback_registers": comp_feedback_regs,
            }

        # 11. Partition via submod pass; a measured internal wire is forced to a Cone port by a temporary top output
        measured = []
        for m in relaxed_signals_meta:
            if m.get("kind") != "internal":
                continue
            m["cone_ports"] = []                 # empty: not driven by the Cone, measured by its name in the shell
            if any(bit_drivers.get(dsu.find(("\\" + m["wire"], i))) in c_safe for i in range(m["width"])):
                measured.append(m)
        tmp_ports = []
        for m in measured:
            w = top.wire(ys.IdString("\\" + m["wire"]))
            if w is None:
                continue
            t = top.addWire(top.uniquify(ys.IdString("\\axc_meas")), w.width)
            t.port_output = True
            top.connect(ys.SigSpec(t), ys.SigSpec(w))
            tmp_ports.append(t.name.str())
            for i in range(w.width):
                dsu.union((t.name.str(), i), (w.name.str(), i))
        if tmp_ports:
            top.fixup_ports()
        ys.run_pass("submod", self.design)
        if tmp_ports:
            top = self.design.top_module()
            for n in tmp_ports:
                top.wire(ys.IdString(n)).port_output = False
            top.fixup_ports()
        ys.run_pass("opt_clean", self.design)

        modules_after = set(m.str() for m in self.design.modules_.keys())
        new_modules = modules_after - modules_before
        if not new_modules:
            raise RuntimeError("Yosys submod pass failed to create a new submodule module.")

        created_submod_modules = sorted(list(new_modules))
        first_submod_module = created_submod_modules[0]
        first_submod_name = first_submod_module.lstrip("\\")

        # Find instance in top module
        top = self.design.top_module()
        created_instances: List[str] = []
        for cell in top.cells_.values():
            if cell.type.str() in new_modules:
                created_instances.append(cell.name.str().lstrip("\\"))
        first_instance_name = created_instances[0] if created_instances else submod_tag

        # Inspect ports of all created submodules
        cones_meta: List[Dict[str, Any]] = []
        for tag, comp in zip(component_tags, components):
            matched_module_name = None
            for m_str in created_submod_modules:
                clean_m = m_str.lstrip("\\")
                if tag in clean_m:
                    matched_module_name = clean_m
                    break
            if matched_module_name is None:
                matched_module_name = first_submod_name if len(created_submod_modules) == 1 else tag

            submod = self.design.module(ys.IdString("\\" + matched_module_name))
            in_ports = []
            out_ports = []
            if submod:
                for wname_id, wire in submod.wires_.items():
                    if wire.port_input:
                        in_ports.append({"name": wname_id.str().lstrip("\\"), "width": wire.width})
                    if wire.port_output:
                        out_ports.append({"name": wname_id.str().lstrip("\\"), "width": wire.width})

            in_ports.sort(key=lambda p: p["name"])
            out_ports.sort(key=lambda p: p["name"])
            comp_cell_types = Counter()
            for cname in comp:
                c = top.cell(ys.IdString(cname))
                if c:
                    comp_cell_types[c.type.str()] += 1

            fb = cone_feedback_info.get(tag, {"has_sequential_feedback": False, "feedback_registers": []})
            cones_meta.append({
                "tag": tag,
                "submodule_module": matched_module_name,
                "num_cells": len(comp),
                "cells": sorted(list(comp)),
                "cell_types": dict(comp_cell_types),
                "submodule_inputs": in_ports,
                "submodule_outputs": out_ports,
                "has_sequential_feedback": fb["has_sequential_feedback"],
                "feedback_registers": fb["feedback_registers"],
            })

        top_wires = {w_id.str(): w for w_id, w in top.wires_.items()}
        for sig_meta in relaxed_signals_meta:
            rw = top_wires.get("\\" + sig_meta["wire"])
            if rw is None:
                continue
            want = {dsu.find((rw.name.str(), i)) for i in range(rw.width)}
            # A registered relaxed wire is the Q of flip-flops: the cone's output port is their D net.
            q_to_d: Dict[Tuple[str, int], Tuple[str, int]] = {}
            for cname in seq_cells:
                fc = top.cell(ys.IdString(cname))
                if fc is None or not (fc.hasPort(ys.IdString("\\Q")) and fc.hasPort(ys.IdString("\\D"))):
                    continue
                for qb, db in zip(fc.getPort(ys.IdString("\\Q")).bits(), fc.getPort(ys.IdString("\\D")).bits()):
                    if qb.wire and db.wire:
                        q_to_d[dsu.find((qb.wire.name.str(), qb.offset))] = dsu.find((db.wire.name.str(), db.offset))
            want = {q_to_d.get(b, b) for b in want}
            for cm in cones_meta:
                comp_out = set().union(*(cell_outputs.get(c, set()) for c in cm["cells"]))
                if not want <= comp_out:
                    continue
                same_width = [p_ for p_ in cm["submodule_outputs"] if p_["width"] == len(want)]
                if len(same_width) == 1:          # an ambiguous cone is left to the verifier's name matching
                    sig_meta.setdefault("cone_output", same_width[0]["name"])
                    break

        for m in measured:
            want = [dsu.find(("\\" + m["wire"], i)) for i in range(m["width"])]
            m["cone_ports"] = []
            for cell in top.cells_.values():
                if cell.type.str() not in new_modules:
                    continue
                for pid, sig in cell.connections().items():
                    got = [dsu.find((b.wire.name.str(), b.offset)) if b.wire else None for b in sig.bits()]
                    if got == want:
                        m["cone_ports"].append(pid.str().lstrip("\\"))
                        break
            if not m["cone_ports"]:
                raise RuntimeError(f"measured wire {m['wire']!r} is not a port of the Cone")

        # 12. Write output files if requested
        result_files: Dict[str, str] = {}

        if out_submod_path:
            out_submod_p = Path(out_submod_path).resolve()
            out_submod_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_submod_p, "w", encoding="utf-8") as out_f:
                for m in created_submod_modules:
                    clean_m = m.lstrip("\\")
                    tmp_v = out_submod_p.parent / f".tmp_{clean_m}.v"
                    ys.run_pass(
                        f"select -module {clean_m}; write_verilog -selected {tmp_v}; select -clear",
                        self.design
                    )
                    if tmp_v.exists():
                        out_f.write(tmp_v.read_text(encoding="utf-8") + "\n")
                        tmp_v.unlink()
            result_files["submodule_verilog"] = str(out_submod_p)

        if out_top_path:
            out_top_p = Path(out_top_path).resolve()
            out_top_p.parent.mkdir(parents=True, exist_ok=True)
            del_cmd = " ".join([m.lstrip("\\") for m in created_submod_modules])
            ys.run_pass(
                f"delete {del_cmd}; write_verilog {out_top_p}",
                self.design
            )
            result_files["top_shell_verilog"] = str(out_top_p)

        meta_result: Dict[str, Any] = {
            "top_module": self.top_module_name,
            "status": "SUCCESS",
            "submodule_module": first_submod_name,
            "submodule_instance": first_instance_name,
            "num_safe_cells": len(c_safe),
            "safe_cells": sorted(list(c_safe)),
            "cell_types": dict(cell_types),
            "relaxed_signals": relaxed_signals_meta,
            "submodule_inputs": cones_meta[0]["submodule_inputs"] if cones_meta else [],
            "submodule_outputs": cones_meta[0]["submodule_outputs"] if cones_meta else [],
            "cones": cones_meta,
            "parts": parts,
            "has_sequential_feedback": has_any_feedback,
            "feedback_registers": sorted(list(set(all_feedback_regs))),
            "files": result_files,
        }

        meta_result.update(port_meta)
        if through is not None:
            meta_result["through_registers"] = through

        if out_meta_path:
            out_meta_p = Path(out_meta_path).resolve()
            out_meta_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_meta_p, "w", encoding="utf-8") as f:
                json.dump(meta_result, f, indent=2)
            result_files["metadata_json"] = str(out_meta_p)

        return meta_result

    def _through_registers(self, top: ys.Module, dsu: DSU, bit_drivers: Dict[Tuple[str, int], str],
                           cell_inputs: Dict[str, Set[Tuple[str, int]]], seq_cells: Set[str],
                           relax_seeds: Set[Tuple[str, int]], precise_annotated: Set[Tuple[str, int]],
                           c_safe: Set[str]) -> Dict[str, Any]:
        """Relaxability behind internal registers."""
        from axfpga.operators.core import _site_cells

        def canon(b: ys.SigBit) -> Optional[Tuple[str, int]]:
            return dsu.find((b.wire.name.str(), b.offset)) if b.wire else None

        ff: Dict[str, Tuple[List[Optional[Tuple[str, int]]], List[Optional[Tuple[str, int]]], Set[Tuple[str, int]]]] = {}
        q_owner: Dict[Tuple[str, int], Tuple[str, int]] = {}
        for cname in sorted(seq_cells):
            cell = top.cell(ys.IdString(cname))
            if cell is None:
                continue
            qs: List[Optional[Tuple[str, int]]] = []
            ds: List[Optional[Tuple[str, int]]] = []
            ctrl: Set[Tuple[str, int]] = set()
            for pname, sig in cell.connections().items():
                if cell.output(pname):
                    qs = [canon(b) for b in sig]
                elif cell.input(pname):
                    if pname.str().upper() in (r"\D", r"\DATA"):
                        ds = [canon(b) for b in sig]
                    else:
                        ctrl |= {c for c in (canon(b) for b in sig) if c}
            ff[cname] = (qs, ds, ctrl)
            for i, q in enumerate(qs):
                if q:
                    q_owner[q] = (cname, i)

        def back(seeds: Set[Tuple[str, int]]) -> Tuple[Set[str], Set[Tuple[str, int]]]:
            """Combinational backward closure: the cells reached and the boundary bits (register outputs, inputs)."""
            cells: Set[str] = set()
            seen = set(seeds)
            stack = list(seeds)
            boundary: Set[Tuple[str, int]] = set()
            while stack:
                b = stack.pop()
                c = bit_drivers.get(b)
                if c is None:
                    boundary.add(b)
                    continue
                if c not in cells:
                    cells.add(c)
                    for ib in cell_inputs[c]:
                        if ib not in seen:
                            seen.add(ib)
                            stack.append(ib)
            return cells, boundary

        relaxed_q: Set[Tuple[str, int]] = {owner for q, owner in q_owner.items() if q in relax_seeds}   # relaxed outputs
        r_seeds: Set[Tuple[str, int]] = set(relax_seeds)
        for cname, i in list(relaxed_q):                  # their D inputs are relaxed too
            d = ff[cname][1][i] if i < len(ff[cname][1]) else None
            if d:
                r_seeds.add(d)
        while True:
            p_seeds = set(precise_annotated)
            for cname, (qs, ds, ctrl) in ff.items():
                if any((cname, i) in relaxed_q for i in range(len(qs))):
                    p_seeds |= ctrl                    # clock, reset and enable of a relaxed register stay exact
            p_regs: Set[str] = set()
            while True:
                p_cells, p_boundary = back(p_seeds)
                grew = False
                for q in p_boundary:
                    if q in q_owner and q_owner[q][0] not in p_regs:
                        cname = q_owner[q][0]
                        p_regs.add(cname)
                        qs, ds, ctrl = ff[cname]
                        p_seeds |= {d for d in ds if d} | ctrl
                        grew = True
                if not grew:
                    break
            r_cells, r_boundary = back(r_seeds)
            changed = False
            for q in sorted(r_boundary):
                if q not in q_owner or q in p_boundary:
                    continue
                cname, i = q_owner[q]
                if cname in p_regs or (cname, i) in relaxed_q:
                    continue
                relaxed_q.add((cname, i))
                d = ff[cname][1][i] if i < len(ff[cname][1]) else None
                if d:
                    r_seeds.add(d)
                changed = True
            if not changed:
                break
        safe = r_cells - p_cells
        by_name = {c.name.str(): (sid, kind) for sid, c, kind in _site_cells(top)}
        sites = sorted(by_name[c][0] for c in safe if c in by_name)
        base_sites = {by_name[c][0] for c in c_safe if c in by_name}
        return {"safe_cells": sorted(safe), "num_safe_cells": len(safe), "num_registers_relaxed": len({c for c, _ in relaxed_q}),
                "sites": sites, "sites_behind_registers": [s for s in sites if s not in base_sites],
                "cone_sites": sorted(base_sites)}

    @staticmethod
    def _collect_axc_attrs(wire: ys.Wire) -> Dict[str, Any]:
        """All ``axc_*`` attributes of a wire, decoded, keyed by their bare name."""
        out: Dict[str, Any] = {}
        for k, v in wire.attributes.items():
            name = k.str().lstrip("\\")
            if name.startswith("axc_"):
                out[name] = decode_attr(v)
        return out

    @staticmethod
    def _record_port_roles(port_meta: Dict[str, Any], name: str, raw: Dict[str, Any]) -> None:
        """Fold axc_clock / axc_reset of one input into the top-level meta keys."""
        from axfpga.quality.attrs import parse_port_attrs
        roles = parse_port_attrs(raw, name)
        if roles["clock"]:
            if "clock" in port_meta:
                raise ValueError(f"two inputs carry axc_clock ('{port_meta['clock']}','{name}')")
            port_meta["clock"] = name
        if roles["reset"]:
            if "reset" in port_meta:
                raise ValueError(f"two inputs carry axc_reset ('{port_meta['reset']}','{name}')")
            port_meta["reset"] = name
            port_meta["reset_active_low"] = roles["reset"] == "low"

    @staticmethod
    def _fallback_outputs(top, dsu, cell_inputs, cell_outputs, relaxed_signals_meta, default_precise, precise_seeds) -> None:
        """Unannotated outputs reached by a bounded internal wire: (their bits, the bounded wires' bits). Their fan-in
        stays precise except behind those wires, so only the wires' own fan-in is relaxed."""
        fallback_seeds: Set[Tuple[str, int]] = set()
        stop: Set[Tuple[str, int]] = set()
        readers: Dict[Tuple[str, int], List[str]] = {}
        for c, ins in cell_inputs.items():
            for b in ins:
                readers.setdefault(b, []).append(c)
        for sig in [s for s in relaxed_signals_meta if s.get("kind") == "internal"]:
            frontier = {dsu.find(("\\" + sig["wire"], i)) for i in range(sig["width"])}
            seen: Set[Tuple[str, int]] = set()
            while frontier:
                b = frontier.pop()
                if b in seen:
                    continue
                seen.add(b)
                for c in readers.get(b, []):
                    frontier |= cell_outputs[c] - seen
            for out, bits in default_precise.items():
                if not bits & seen:
                    continue
                stop |= {dsu.find(("\\" + sig["wire"], i)) for i in range(sig["width"])}
                if not any(s["wire"] == out.lstrip("\\") for s in relaxed_signals_meta):
                    precise_seeds.difference_update(bits)
                    fallback_seeds |= bits
                    relaxed_signals_meta.append({"wire": out.lstrip("\\"), "width": len(bits), "metric": "WCE",
                                                 "bound": None, "lsb_width": len(bits), "kind": "fallback",
                                                 "instances": [out.lstrip("\\")]})
        return fallback_seeds, stop

    def _find_connected_components(
        self,
        c_safe: Set[str],
        cell_inputs: Dict[str, Set[Tuple[str, int]]],
        cell_outputs: Dict[str, Set[Tuple[str, int]]],
        dsu: DSU,
        relaxed_signals_meta: List[Dict[str, Any]],
    ) -> List[Set[str]]:
        """Partition safe cells into disjoint connected components (Gap 2)."""
        if not c_safe:
            return []

        cell_dsu: Dict[str, str] = {c: c for c in c_safe}

        def find_c(x: str) -> str:
            if cell_dsu[x] != x:
                cell_dsu[x] = find_c(cell_dsu[x])
            return cell_dsu[x]

        def union_c(x: str, y: str) -> None:
            rx, ry = find_c(x), find_c(y)
            if rx != ry:
                cell_dsu[rx] = ry

        bit_producers: Dict[Tuple[str, int], List[str]] = {}
        for c in c_safe:
            for b in cell_outputs[c]:
                bit_producers.setdefault(b, []).append(c)

        for c in c_safe:
            for b in cell_inputs[c]:
                if b in bit_producers:
                    for prod_c in bit_producers[b]:
                        if prod_c != c:
                            union_c(c, prod_c)

        for meta in relaxed_signals_meta:
            wname = "\\" + meta["wire"]
            wbits = {dsu.find((wname, i)) for i in range(meta["width"])}
            drivers = [c for c in c_safe if (cell_outputs[c] & wbits)]
            if len(drivers) > 1:
                base = drivers[0]
                for other in drivers[1:]:
                    union_c(base, other)

        comps: Dict[str, Set[str]] = {}
        for c in c_safe:
            root = find_c(c)
            comps.setdefault(root, set()).add(c)

        return sorted(comps.values(), key=lambda s: (-len(s), sorted(list(s))[0]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Pyosys RTLIL Relaxability Cone Extractor")
    parser.add_argument("-i", "--input", required=True, help="Input annotated Verilog file")
    parser.add_argument("-t", "--top", default=None, help="Top module name (optional)")
    parser.add_argument("--submod-tag", default="axc_cone_0", help="Submodule tag prefix (default: axc_cone_0)")
    parser.add_argument("--out-submod", default=None, help="Path for isolated submodule Verilog")
    parser.add_argument("--out-top", default=None, help="Path for top module shell Verilog")
    parser.add_argument("--out-meta", default=None, help="Path for metadata JSON output")
    parser.add_argument("--decompose", action="store_true", help="Decompose coarse-grain arithmetic cells (alumacc + techmap + splitnets)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    extractor = ConeExtractor(verilog_path=args.input, top_module=args.top, decompose_operators=args.decompose)
    result = extractor.extract_safe_cone(
        submod_tag=args.submod_tag,
        out_submod_path=args.out_submod,
        out_top_path=args.out_top,
        out_meta_path=args.out_meta,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
