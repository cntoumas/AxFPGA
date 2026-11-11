"""Arithmetic Carry-Chain Protection and 4-Bit Nibble Splitting for AxFPGA (Plan 1.1)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pyosys import libyosys as ys

from axfpga.config import yosys_cmd

logger = logging.getLogger("axfpga.alu_splitter")


class AluSplitter:
    """Partitions and protects arithmetic carry chains on 4-bit CARRY4 nibble boundaries."""

    def __init__(
        self,
        min_width: int = 8,
        approx_nibble_bits: int = 4,
        constant_ci: bool = False,
    ):
        """Args:"""
        self.min_width = min_width
        self.approx_nibble_bits = approx_nibble_bits
        self.constant_ci = constant_ci
        if self.approx_nibble_bits % 4 != 0:
            raise ValueError(f"approx_nibble_bits must be a multiple of 4 (got {self.approx_nibble_bits})")

    def identify_wide_alus(self, module: ys.Module) -> List[Tuple[ys.Cell, int]]:
        """Identify all $alu cells with bit-width W >= min_width."""
        wide_alus = []
        for cell in module.selected_cells():
            if cell.type.str() in ("$alu", r"\$alu"):
                w_param = cell.getParam(ys.IdString(r"\Y_WIDTH"))
                w = w_param.as_int() if hasattr(w_param, "as_int") else int(w_param.as_string())
                if w >= self.min_width:
                    wide_alus.append((cell, w))
        return wide_alus

    def create_exact_msb_module(
        self,
        design: ys.Design,
        msb_mod_name: str,
        msb_width: int,
        a_signed: int = 0,
        b_signed: int = 0,
        as_blackbox: bool = True,
    ) -> ys.Module:
        """Create a dedicated exact MSB adder module."""
        mod_id = ys.IdString(rf"\{msb_mod_name}")
        if mod_id in design.modules_:
            return design.modules_[mod_id]

        msb_mod = design.addModule(mod_id)
        msb_mod.set_bool_attribute(ys.IdString(r"\keep_hierarchy"), True)
        if as_blackbox:
            msb_mod.set_bool_attribute(ys.IdString(r"\blackbox"), True)

        # Ports
        w_A = msb_mod.addWire(ys.IdString(r"\A"), msb_width)
        w_A.port_input = True
        w_B = msb_mod.addWire(ys.IdString(r"\B"), msb_width)
        w_B.port_input = True
        w_CI = msb_mod.addWire(ys.IdString(r"\CI"), 1)
        w_CI.port_input = True
        w_BI = msb_mod.addWire(ys.IdString(r"\BI"), 1)
        w_BI.port_input = True

        w_Y = msb_mod.addWire(ys.IdString(r"\Y"), msb_width)
        w_Y.port_output = True
        w_X = msb_mod.addWire(ys.IdString(r"\X"), msb_width)
        w_X.port_output = True
        w_CO = msb_mod.addWire(ys.IdString(r"\CO"), msb_width)
        w_CO.port_output = True

        msb_mod.fixup_ports()
        return msb_mod

    def split_wide_alu(
        self,
        design: ys.Design,
        module: ys.Module,
        alu_cell: ys.Cell,
        total_width: int,
        idx: int = 0,
        as_blackbox: bool = True,
    ) -> Tuple[ys.Cell, ys.Cell]:
        """Split a single $alu cell into a lower 4k LSB ALU and an exact MSB module instance."""
        k_bits = min(self.approx_nibble_bits, total_width - 4)
        if k_bits <= 0:
            k_bits = 4
        msb_width = total_width - k_bits

        cell_name = alu_cell.name.str().lstrip(r"\\$").replace("$", "_")
        msb_mod_name = f"exact_alu_msb_{msb_width}b_{cell_name}_{idx}"

        a_signed_param = alu_cell.getParam(ys.IdString(r"\A_SIGNED"))
        b_signed_param = alu_cell.getParam(ys.IdString(r"\B_SIGNED"))
        a_signed = a_signed_param.as_int() if hasattr(a_signed_param, "as_int") else 0
        b_signed = b_signed_param.as_int() if hasattr(b_signed_param, "as_int") else 0

        self.create_exact_msb_module(
            design=design,
            msb_mod_name=msb_mod_name,
            msb_width=msb_width,
            a_signed=a_signed,
            b_signed=b_signed,
            as_blackbox=as_blackbox,
        )

        orig_A = ys.SigSpec(alu_cell.getPort(ys.IdString(r"\A")))
        orig_B = ys.SigSpec(alu_cell.getPort(ys.IdString(r"\B")))
        orig_CI = alu_cell.getPort(ys.IdString(r"\CI"))
        orig_BI = alu_cell.getPort(ys.IdString(r"\BI"))
        orig_Y = ys.SigSpec(alu_cell.getPort(ys.IdString(r"\Y")))
        orig_X = ys.SigSpec(alu_cell.getPort(ys.IdString(r"\X")))
        orig_CO = ys.SigSpec(alu_cell.getPort(ys.IdString(r"\CO")))

        # Normalize port widths to total_width before slicing (handles asymmetric ALUs)
        if orig_A.size() < total_width:
            orig_A.extend_u0(total_width, bool(a_signed))
        elif orig_A.size() > total_width:
            orig_A = orig_A.extract(0, total_width)

        if orig_B.size() < total_width:
            orig_B.extend_u0(total_width, bool(b_signed))
        elif orig_B.size() > total_width:
            orig_B = orig_B.extract(0, total_width)

        if orig_Y.size() < total_width:
            orig_Y.extend_u0(total_width, False)
        elif orig_Y.size() > total_width:
            orig_Y = orig_Y.extract(0, total_width)

        if orig_X.size() < total_width:
            orig_X.extend_u0(total_width, False)
        elif orig_X.size() > total_width:
            orig_X = orig_X.extract(0, total_width)

        if orig_CO.size() < total_width:
            orig_CO.extend_u0(total_width, False)
        elif orig_CO.size() > total_width:
            orig_CO = orig_CO.extract(0, total_width)
        orig_X = alu_cell.getPort(ys.IdString(r"\X"))
        orig_CO = alu_cell.getPort(ys.IdString(r"\CO"))

        # 1. Lower LSB ALU (width = k_bits)
        carry_lsb = module.addWire(ys.IdString(rf"\carry_lsb_{idx}"), k_bits)
        alu_lsb = module.addCell(ys.IdString(rf"\alu_lsb_{idx}"), ys.IdString("$alu"))
        alu_lsb.setParam(ys.IdString(r"\A_SIGNED"), ys.Const(a_signed, 1))
        alu_lsb.setParam(ys.IdString(r"\B_SIGNED"), ys.Const(b_signed, 1))
        alu_lsb.setParam(ys.IdString(r"\A_WIDTH"), ys.Const(k_bits, 32))
        alu_lsb.setParam(ys.IdString(r"\B_WIDTH"), ys.Const(k_bits, 32))
        alu_lsb.setParam(ys.IdString(r"\Y_WIDTH"), ys.Const(k_bits, 32))

        alu_lsb.setPort(ys.IdString(r"\A"), orig_A.extract(0, k_bits))
        alu_lsb.setPort(ys.IdString(r"\B"), orig_B.extract(0, k_bits))
        alu_lsb.setPort(ys.IdString(r"\CI"), orig_CI)
        alu_lsb.setPort(ys.IdString(r"\BI"), orig_BI)
        alu_lsb.setPort(ys.IdString(r"\Y"), orig_Y.extract(0, k_bits))
        alu_lsb.setPort(ys.IdString(r"\X"), orig_X.extract(0, k_bits))
        alu_lsb.setPort(ys.IdString(r"\CO"), ys.SigSpec(carry_lsb))

        # 2. Upper MSB instance (width = msb_width)
        inst_msb = module.addCell(ys.IdString(rf"\inst_exact_alu_msb_{idx}"), ys.IdString(rf"\{msb_mod_name}"))
        inst_msb.setPort(ys.IdString(r"\A"), orig_A.extract(k_bits, msb_width))
        inst_msb.setPort(ys.IdString(r"\B"), orig_B.extract(k_bits, msb_width))

        # Carry in to MSB
        if self.constant_ci:
            inst_msb.setPort(ys.IdString(r"\CI"), ys.SigSpec(ys.State.S0, 1))
        else:
            inst_msb.setPort(ys.IdString(r"\CI"), ys.SigSpec(carry_lsb, k_bits - 1, 1))

        inst_msb.setPort(ys.IdString(r"\BI"), orig_BI)
        inst_msb.setPort(ys.IdString(r"\Y"), orig_Y.extract(k_bits, msb_width))
        inst_msb.setPort(ys.IdString(r"\X"), orig_X.extract(k_bits, msb_width))
        inst_msb.setPort(ys.IdString(r"\CO"), orig_CO.extract(k_bits, msb_width))

        # Remove the original unpartitioned ALU
        module.remove(alu_cell)

        logger.info(
            "Split ALU '%s' (W=%d) at 4-bit nibble boundary -> LSB: %d-bit ($alu), MSB: %d-bit (%s, protected)",
            cell_name, total_width, k_bits, msb_width, msb_mod_name,
        )
        return alu_lsb, inst_msb

    def protect_and_split(
        self,
        design: ys.Design,
        top_module_name: Optional[str] = None,
        as_blackbox: bool = True,
    ) -> int:
        """Run proc; opt; alumacc and split all wide $alu cells in the top module."""
        # Step 1: Pre-YosysHelper arithmetic extraction
        ys.run_pass("proc; opt; alumacc", design)

        top_mod = design.top_module() if top_module_name is None else design.module(ys.IdString(rf"\{top_module_name}"))
        if top_mod is None:
            for mod in design.selected_whole_modules_warn():
                top_mod = mod
                break

        if top_mod is None:
            logger.warning("No modules found in design to partition ALUs.")
            return 0

        # Step 2: Identify wide ALUs
        wide_alus = self.identify_wide_alus(top_mod)
        logger.info("Identified %d wide $alu cells (W >= %d) in %s", len(wide_alus), self.min_width, top_mod.name.str())

        split_count = 0
        for i, (alu_cell, width) in enumerate(wide_alus):
            self.split_wide_alu(
                design=design,
                module=top_mod,
                alu_cell=alu_cell,
                total_width=width,
                idx=i,
                as_blackbox=as_blackbox,
            )
            split_count += 1

        return split_count

    @staticmethod
    def unblackbox_exact_modules(design: ys.Design) -> None:
        """Remove blackbox attributes from exact ALU MSB modules prior to sign-off synthesis."""
        for mod_name, mod in list(design.modules_.items()):
            name_str = mod_name.str()
            if "exact_alu_msb" in name_str:
                mod.set_bool_attribute(ys.IdString(r"\blackbox"), False)
                # Ensure keep_hierarchy is preserved for Vivado CARRY4 packing
                mod.set_bool_attribute(ys.IdString(r"\keep_hierarchy"), True)
                logger.info("Unblackboxed exact MSB module '%s' for final synthesis", name_str)

    @staticmethod
    def fixup_verilog_code(verilog_code: str) -> str:
        """Replace internal \\$alu cell instantiations and empty stubs in exact ALU MSB modules with synthesizable behavioral Verilog."""
        import re

        pattern = re.compile(
            r"(module\s+(\\?exact_alu_msb_(\d+)b(?:_[^;\s(]+)?)\s*\([^)]*\);)"
            r"(.*?)"
            r"(endmodule)",
            re.DOTALL,
        )

        def replacer(m: re.Match) -> str:
            header = m.group(1)
            msb_width = int(m.group(3))
            body = m.group(4)
            endmodule = m.group(5)

            # Remove any internal \$alu cell instantiation or dummy assigns
            body = re.sub(r"\\\$alu\s*#\(.*?\)\s*alu_msb_core\s*\([^;]*\);", "", body, flags=re.DOTALL)
            body = re.sub(r"\s*assign\s+(?:CO|X|Y)\s*=\s*[^;]+;", "", body)

            assign_code = (
                f"\n  assign {{CO[{msb_width - 1}], Y}} = {{1'b0, A}} + {{1'b0, BI ? ~B : B}} + CI;  // Yosys $alu: A + (BI ? ~B : B) + CI\n"
                f"  assign X = A ^ (BI ? ~B : B);\n"
            )
            if msb_width > 1:
                assign_code += f"  assign CO[{msb_width - 2}:0] = {msb_width - 1}'b0;\n"

            return f"{header}{body}{assign_code}{endmodule}"

        result = pattern.sub(replacer, verilog_code)

        # Fallback: if instances exist but module definitions were omitted by Yosys (e.g. if blackboxed)
        inst_pattern = re.compile(r"\b(exact_alu_msb_(\d+)b(?:_[a-zA-Z0-9_$]+)?)\s+\w+\s*\(")
        seen_mods = set(re.findall(r"module\s+(\\?exact_alu_msb_\w+)", result))
        missing_mods = {}
        for inst_match in inst_pattern.finditer(result):
            inst_type = inst_match.group(1)
            w = int(inst_match.group(2))
            clean_name = inst_type.lstrip("\\")
            if clean_name not in seen_mods and ("\\" + clean_name) not in seen_mods and clean_name not in missing_mods:
                missing_mods[clean_name] = w

        for mod_name, msb_width in missing_mods.items():
            co_lsb = f"  assign CO[{msb_width - 2}:0] = {msb_width - 1}'b0;\n" if msb_width > 1 else ""
            mod_def = (
                f"\n(* keep_hierarchy = 1 *)\n"
                f"module {mod_name}(A, B, BI, CI, CO, X, Y);\n"
                f"  input [{msb_width - 1}:0] A;\n"
                f"  input [{msb_width - 1}:0] B;\n"
                f"  input BI;\n"
                f"  input CI;\n"
                f"  output [{msb_width - 1}:0] CO;\n"
                f"  output [{msb_width - 1}:0] X;\n"
                f"  output [{msb_width - 1}:0] Y;\n"
                f"  assign {{CO[{msb_width - 1}], Y}} = {{1'b0, A}} + {{1'b0, BI ? ~B : B}} + CI;  // Yosys $alu: A + (BI ? ~B : B) + CI\n"
                f"  assign X = A ^ (BI ? ~B : B);\n"
                f"{co_lsb}"
                f"endmodule\n"
            )
            result += mod_def

        return result

    @classmethod
    def fixup_verilog_file(cls, netlist_path: str | Path) -> None:
        """Fixup an exported Verilog file in place to ensure exact ALU MSB modules are cleanly synthesizable."""
        p = Path(netlist_path)
        if p.exists() and p.is_file():
            content = p.read_text(encoding="utf-8")
            fixed = cls.fixup_verilog_code(content)
            if fixed != content:
                p.write_text(fixed, encoding="utf-8")
                logger.info("Fixed up exact ALU MSB module in %s for sign-off synthesis", p.name)
