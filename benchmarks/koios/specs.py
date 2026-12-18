"""Koios (VTR deep-learning suite) designs: spec dicts and quality annotations (plain data)."""

import os
from pathlib import Path

VTR_COMMIT = "3b9256a713f372a46b9560a0e182b30f6eca05b9"     # verilog-to-routing, vtr_flow/benchmarks/verilog/koios
KOIOS_ROOT = Path(os.environ.get("KOIOS_ROOT", Path.home() / "koios-verilog" / "vtr_flow" / "benchmarks" / "verilog"
                                 / "koios")).expanduser()
PLUGIN_DIR = Path(__file__).resolve().parent

# complex_dsp and hard_mem stay undefined: behavioural multipliers and RAMs, Yosys infers DSP48E1 / BRAM
TPU_ACC_RESET = ("tpu_like.small.os.v",
                 "always @(posedge clk) begin\n    out_temp <= add_out;\nend",
                 "always @(posedge clk) begin\n    if (reset) out_temp <= 0;\n    else out_temp <= add_out;\nend")

# Kept exact in the matmul (with their whole fan-in): cycle counter and done, BRAM address / valid generation,
# the output capture and shift control, the PE reset. The PE forwarding registers are added per design.
CONTROL = ["systolic_data_setup.a_addr", "systolic_data_setup.b_addr", "systolic_data_setup.a_mem_access",
           "systolic_data_setup.b_mem_access", "systolic_data_setup.a_mem_access_counter",
           "systolic_data_setup.b_mem_access_counter", "systolic_data_setup.a_data_valid",
           "systolic_data_setup.b_data_valid", "output_logic.row_latch_en", "output_logic.c_addr",
           "output_logic.start_capturing_c_data", "output_logic.c_data_available",
           "systolic_pe_matrix.effective_rst"]

SPECS = [
    {
        "id": "koios_tpu_small_os",
        "name": "Koios TPU-like small OS",
        "file": "tpu_like.small.os.v",
        "top": "matmul_16x16_systolic",
        "koios_top": "top",
        "top_reason": "RAMs and APB control sit between the matmul and the real top outputs",
        "operand_bits": 8,               # int8 data in 8-bit lanes: msb trims are approximation, not precision scaling
        "relax_wire": "c_data_out",
        "relax_internal": ["seq_mac.mul_out_temp"],
        "relax_internal_add": ["seq_mac.add_out"],
        # the PE forwarding registers are declared in both `ifdef complex_dsp branches: plain registers, left as is
        "precise_internal": CONTROL,
        "precise_signals": ["pe_reset", "start_mat_mul"],
        "reset": "reset",
        "patches": [TPU_ACC_RESET],      # the behavioural MAC never clears its accumulator
    },
    {
        "id": "koios_conv_layer",
        "name": "Koios conv layer",
        "file": "conv_layer.v",
        "top": "matmul_4x4_systolic",
        "koios_top": "conv_layer",
        "top_reason": "RAMs and register-file control sit between the matmul and the real top outputs",
        "operand_bits": 8,               # int8 data in 16-bit lanes: msb trims down to 8 bits are precision scaling
        "relax_wire": "c_data_out",
        "relax_internal": ["seq_mac.mul_out"],
        "relax_internal_add": ["seq_mac.add_out"],
        "precise_internal": CONTROL + ["output_logic.counter", "matmul_4x4_systolic.ready_for_eltwise_op",
                                       "processing_element.mac_reset", "processing_element.out_a",
                                       "processing_element.out_b"],
        "precise_signals": ["pe_reset", "start_mat_mul"],
        "reset": "reset",
    },
    {
        "id": "koios_lstm",
        "name": "Koios LSTM",
        "file": "lstm.v",
        "top": "lstm_top",
        "koios_top": "top",
        "top_reason": "the real top reads weights from RAMs; its ht_out Cone is empty",
        "operand_bits": 16,              # Q4.12 data uses the full 16-bit lanes
        "relax_wire": "ht_out",
        "relax_internal": ["signedmul.result", "qadd2.c"],
        "dont_care": ["add_cf"],         # cell state: its error reaches ht_out, which is measured
        "precise_signals": [],
        "reset": "rst",                  # active-high hold: the gate registers load while rst is low
    },
]

# Output limits on c_data_out: SQNR >= KOIOS_SQNR_DB (default 30 dB, the plugin metric), MRED <= KOIOS_MRED_PCT
# (default 4%), and a WCE safety cap of KOIOS_WCE_PCT (default 5) % of the lane range.
WCE_PCT = float(os.environ.get("KOIOS_WCE_PCT", "5"))
SQNR_DB = float(os.environ.get("KOIOS_SQNR_DB", "30"))
MRED_PCT = float(os.environ.get("KOIOS_MRED_PCT", "4"))


def _quality(lane_bits: int) -> str:
    return f"wce<={int(WCE_PCT / 100 * 2 ** lane_bits)}; mred<={MRED_PCT:g}%; app>={SQNR_DB:g}"


# In-design sites (KOIOS_SITES): each relaxed in every MAC, with its own limits measured on the wire.
# The multiplier sites carry only a WCE cap (their MRED limit rejected points the output limits allow);
# the multiplier output tolerates more (one product, errors spread over the dot product); the accumulator is
# stricter (its error is fed back every cycle and reaches the output undiluted).
# WCE caps as a % of the range of the measured wire under the active stimulus profile (KOIOS_STIM, see _common.py).
# conv (16-bit lanes): mul_out range = largest product (tiny 127 x 63 = 8001, int8 127 x 127 = 16129); add_out
# range = the 4-term sum, capped at the 16-bit lane maximum 32767 (tiny 4 x 8001 = 32004, int8 min(64516, 32767)).
# The percentages are the legacy caps over the tiny ranges (mul 1024 / 8001 = 12.8%, add 256 / 32004 = 0.8%, ...),
# so tiny reproduces the legacy caps and int8 scales them with the operand range.
# tpu (8-bit lanes): both wires saturate at the 8-bit output maximum 127 in practice (int8 profile: product p99 ~24,
# 16-term sums ~40, saturation ~0.1%), so their range is 127 in both profiles and the caps stay
# 3.15% (4), 6.3% (8), 12.6% (16), 25.2% (32).
_STIM = os.environ.get("KOIOS_STIM", "int8").strip() or "int8"
_CONV_MUL = 8001 if _STIM == "tiny" else 127 * 127
_CONV_ADD = min(4 * _CONV_MUL, 32767)
_TPU = 127


def _cap(pct: float, rng: int) -> int:
    return max(1, int(pct / 100.0 * rng))     # floor: tiny gives back the legacy caps exactly


SITES = {
    "koios_conv_layer": {
        "balanced": [f"seq_mac.mul_out|wce<={_cap(12.8, _CONV_MUL)}", f"seq_mac.add_out|wce<={_cap(0.8, _CONV_ADD)}; mred<=3%"],
        "mul": [f"seq_mac.mul_out|wce<={_cap(12.8, _CONV_MUL)}"],
        "loose": [f"seq_mac.mul_out|wce<={_cap(25.6, _CONV_MUL)}", f"seq_mac.add_out|wce<={_cap(3.2, _CONV_ADD)}; mred<=6%"],
        # output-driven: the output SQNR/MRED decide; the sites keep only a sanity WCE cap
        "output": [f"seq_mac.mul_out|wce<={_cap(51.2, _CONV_MUL)}", f"seq_mac.add_out|wce<={_cap(12.8, _CONV_ADD)}"],
    },
    "koios_tpu_small_os": {
        "balanced": [f"seq_mac.mul_out_temp|wce<={_cap(3.15, _TPU)}", f"seq_mac.add_out|wce<={_cap(3.15, _TPU)}; mred<=3%"],
        "mul": [f"seq_mac.mul_out_temp|wce<={_cap(3.15, _TPU)}"],
        "loose": [f"seq_mac.mul_out_temp|wce<={_cap(6.3, _TPU)}", f"seq_mac.add_out|wce<={_cap(6.3, _TPU)}; mred<=6%"],
        "output": [f"seq_mac.mul_out_temp|wce<={_cap(12.6, _TPU)}", f"seq_mac.add_out|wce<={_cap(25.2, _TPU)}"],
    },
}
SITES_PROFILE = os.environ.get("KOIOS_SITES", "").strip()   # empty: the legacy unbounded relax_internal regions

ANNOTATIONS = {
    "koios_tpu_small_os": {"format": "s8x16", "quality": _quality(8), "plugin": "tpu_like_small_os.py", "seed": 2026},
    "koios_conv_layer": {"format": "s16x4", "quality": _quality(16), "plugin": "conv_layer.py", "seed": 2026},
    "koios_lstm": {"format": "s16q12", "quality": "wce<=128; med<=32; mred<=2%", "plugin": "lstm.py", "seed": 2026},
}

# ---- Additional Koios designs (appended; the entries above are left untouched) ----

# tpu_like.small.ws drives its 16 result columns on separate matrixC15_* ports (c_data_out is undriven): pack them
# into c_data_out, lane i = matrixC15_i, so the output is one bus like in the OS variant.
TPU_WS_PACK_OUT = ("tpu_like.small.ws.v",
                   "assign c_data_available = (clk_cnt > (`LOG2_MAT_MUL_SIZE-1+(`MAT_MUL_SIZE << 1)) & clk_cnt <= "
                   "((`LOG2_MAT_MUL_SIZE+(`MAT_MUL_SIZE << 1)) + (num_matrices_A << `LOG2_MAT_MUL_SIZE)-1));",
                   "assign c_data_available = (clk_cnt > (`LOG2_MAT_MUL_SIZE-1+(`MAT_MUL_SIZE << 1)) & clk_cnt <= "
                   "((`LOG2_MAT_MUL_SIZE+(`MAT_MUL_SIZE << 1)) + (num_matrices_A << `LOG2_MAT_MUL_SIZE)-1));\n"
                   "assign c_data_out = {" + ", ".join(f"matrixC15_{i}" for i in reversed(range(16))) + "};")
# bwave LDPE: the DSP sum-of-products is one expression; name its two products so they can be relaxed as sites
BWAVE_SOP_NAMES = ("bwave_like.fixed.small.v",
                   "        result_reg <= (ax_reg * ay_reg) + (bx_reg * by_reg) + chainin;",
                   "        result_reg <= sop;")
# the Koios module LDPE clashes with the Xilinx LDPE latch primitive in Yosys synth_xilinx: rename it
BWAVE_LDPE_RENAME = [("bwave_like.fixed.small.v", "module LDPE (", "module LDPE_koios ("),
                     ("bwave_like.fixed.small.v", "    LDPE ldpe (", "    LDPE_koios ldpe (")]
BWAVE_SOP_WIRES = ("bwave_like.fixed.small.v",
                   "reg [`DSP_AVA_OUTPUT_WIDTH-1:0] result_reg;\n",
                   "reg [`DSP_AVA_OUTPUT_WIDTH-1:0] result_reg;\n"
                   "wire [`DSP_AVA_OUTPUT_WIDTH-1:0] prod_x = ax_reg * ay_reg;\n"
                   "wire [`DSP_AVA_OUTPUT_WIDTH-1:0] prod_y = bx_reg * by_reg;\n"
                   "wire [`DSP_AVA_OUTPUT_WIDTH-1:0] sop = prod_x + prod_y + chainin;\n")

# reduction_unit: the real FSM resets the unit between jobs; a `clear` input does the same in the open-loop stimulus.
# The feedback PE (outp + tree) gets its own module so it stays exact while the 127 tree PEs are relaxed.
_PE_BODY = """(
  A, B, OUT, MODE
);
parameter IN_DWIDTH = 16;
parameter OUT_DWIDTH = 4;
input [IN_DWIDTH-1:0] A;
input [IN_DWIDTH-1:0] B;
output [OUT_DWIDTH-1:0] OUT;
input [1:0] MODE;

wire [OUT_DWIDTH-1:0] greater;
wire [OUT_DWIDTH-1:0] smaller;
wire [OUT_DWIDTH-1:0] sum;

assign greater = (A>B) ? A : B;
assign smaller = (A<B) ? A : B;
assign sum = A + B;

assign OUT = (MODE==0) ? sum : 
             (MODE==1) ? greater :
             smaller;

endmodule
"""
REDUCTION_CLEAR = [
    ("reduction_layer.v", "  mode,\n  outp\n);", "  mode,\n  clear,\n  outp\n);"),
    ("reduction_layer.v", "  input [1:0] mode;\n  output [`DWIDTH+`LOGDWIDTH-1 : 0] outp;",
     "  input [1:0] mode;\n  input clear;\n  output [`DWIDTH+`LOGDWIDTH-1 : 0] outp;"),
    ("reduction_layer.v", "  always @(posedge clk) begin\n    if (reset) begin\n      outp <= 0;",
     "  always @(posedge clk) begin\n    if (reset || clear) begin\n      outp <= 0;"),
    ("reduction_layer.v", "  processing_element #(`DWIDTH+`LOGDWIDTH,`DWIDTH+`LOGDWIDTH) compute0_stage0(",
     "  processing_element_acc #(`DWIDTH+`LOGDWIDTH,`DWIDTH+`LOGDWIDTH) compute0_stage0("),
    ("reduction_layer.v", "module rounding( i_data, o_data );",
     "module processing_element_acc" + _PE_BODY + "\n\nmodule rounding( i_data, o_data );"),
]

# reduction tree pipeline registers (stage s holds 2^(s-1) PE outputs): relaxed regions with no limit of their own, so
# the Cone runs through them into the adder tree (an unrelaxed register would make its whole fan-in precise)
REDUCTION_REGS = [f"reduction_unit.compute{i}_out_stage{s}_reg" for s in range(1, 8) for i in range(2 ** (s - 1))]

# spmv Big_Channel: name the product and the accumulator sum, and bring every lane's running row sum (wr_data)
# out as one bus acc_out (lane i = channel i), the measured output.
SPMV_SITES = [
    ("spmv.v", "\treg [`MULT_BITS-1:0] mult;\n",
     "\treg [`MULT_BITS-1:0] mult;\n\twire [`MULT_BITS-1:0] prod = vec_val * mat_val;\n"),
    ("spmv.v", "\t\t\tmult <= vec_val * mat_val;", "\t\t\tmult <= prod;"),
    ("spmv.v", "\treg [`MULT_BITS-1:0] wr_data;\n",
     "\treg [`MULT_BITS-1:0] wr_data;\n\twire [`MULT_BITS-1:0] acc_next = wr_data + mult_out;\n"
     "\tassign acc_sum = wr_data;\n"),
    ("spmv.v", "\t\t\t\t\twr_data <= wr_data + mult_out;", "\t\t\t\t\twr_data <= acc_next;"),
    ("spmv.v", "\toutput reg done\n\t);", "\toutput reg done,\n\toutput [`MULT_BITS-1:0] acc_sum\n\t);"),
    ("spmv.v", "\tinput out_rd_en,\n\n\toutput done\n\t);",
     "\tinput out_rd_en,\n\n\toutput done,\n\toutput [`MULT_BITS-1:0] acc_sum\n\t);"),
    ("spmv.v", "\t\t\t\t\t.done(done)\t\t\t\n\t);", "\t\t\t\t\t.done(done),\n\t\t\t\t\t.acc_sum(acc_sum)\n\t);"),
    ("spmv.v", "\tinput [`NUM_CHANNEL-1:0] out_rd_en,\n\n\toutput [`NUM_CHANNEL-1:0] done\n);",
     "\tinput [`NUM_CHANNEL-1:0] out_rd_en,\n\n\toutput [`NUM_CHANNEL-1:0] done,\n"
     "\toutput [`MULT_BITS * `NUM_CHANNEL -1:0] acc_out\n);"),
] + [("spmv.v", f".done(done[{i}])", f".done(done[{i}]), .acc_sum(acc_out[{i + 1}*`MULT_BITS-1:{i}*`MULT_BITS])")
     for i in range(32)]
SPMV_FIFO = ["generic_fifo_sc_a.wp", "generic_fifo_sc_a.rp", "generic_fifo_sc_a.gb"]

TPU_WS_CONTROL = (["matmul_16x16_systolic.clk_cnt", "matmul_16x16_systolic.done_mat_mul",
                   "matmul_16x16_systolic.b_data_sel", "matmul_16x16_systolic.b_data_valid_ping",
                   "matmul_16x16_systolic.b_data_valid_pong", "systolic_data_setup.a_addr",
                   "systolic_data_setup.b_addr", "systolic_data_setup.a_mem_access",
                   "systolic_data_setup.b_mem_access", "systolic_data_setup.a_mem_access_counter",
                   "systolic_data_setup.b_mem_access_counter", "systolic_pe_matrix.effective_rst"]
                  + [f"systolic_pe_matrix.b_data_sel_delay{i}" for i in range(1, 31)]
                  + [f"systolic_pe_matrix.b_data_valid_{p}_delay0_{i}" for p in ("ping", "pong") for i in range(1, 31)])

SPECS += [
    {
        "id": "koios_tpu_small_ws",
        "name": "Koios TPU-like small WS",
        "file": "tpu_like.small.ws.v",
        "top": "matmul_16x16_systolic",
        "koios_top": "top",
        "top_reason": "RAMs, accumulators and APB control sit between the matmul and the real top outputs",
        "relax_wire": "c_data_out",
        "relax_internal": ["seq_mac.mul_out_temp"],
        "relax_internal_add": ["seq_mac.out"],
        "precise_internal": TPU_WS_CONTROL,
        "precise_signals": ["pe_reset", "start_mat_mul", "num_matrices_A", "num_matrices_B",
                            "validity_mask_a_rows", "validity_mask_a_cols_b_rows", "validity_mask_b_cols"],
        "reset": "reset",
        "patches": [TPU_WS_PACK_OUT],
    },
    {
        "id": "koios_reduction_layer",
        "name": "Koios reduction layer",
        "file": "reduction_layer.v",
        "top": "reduction_unit",
        "koios_top": "reduction_layer",
        "top_reason": "the real top reads its inputs from a BRAM and loops over addresses",
        "relax_wire": "outp",
        "operand_bits": 16,
        "relax_internal": ["processing_element.sum", *REDUCTION_REGS],
        # precise_internal would freeze the whole fan-in (the tree): the comparisons (max / min, never exercised by
        # the mode-0 stimulus) and the feedback PE (outp + tree sum, own module) stay exact inside the Cone instead,
        # so no error recirculates through the accumulator and max / min are not cut for free
        "exact_wires": ["greater", "smaller", "compute0_stage0.sum", "compute0_stage0.B", "outp"],
        "exact_kinds": ["cmp"],
        "precise_signals": ["mode", "clear"],    # add / max / min select, per-job clear
        "reset": "reset",
        "patches": REDUCTION_CLEAR,
    },
    {
        "id": "koios_bwave_ldpe",
        "name": "Koios Brainwave-like fixed small LDPE",
        "file": "bwave_like.fixed.small.v",
        "top": "SUB_LDPE",               # LDPE only wraps one SUB_LDPE
        "koios_top": "NPU",
        "top_reason": "the real top feeds the LDPEs from matrix/vector register files under an instruction controller",
        "operand_bits": 8,               # int8 data zero-padded to the 18x19 DSP inputs: msb trims are precision scaling
        "relax_wire": "result",
        "relax_internal": ["dsp_block_18_18_int_sop_2.prod_x", "dsp_block_18_18_int_sop_2.prod_y"],
        "relax_internal_add": ["dsp_block_18_18_int_sop_2.sop"],
        "precise_signals": [],
        "reset": "reset",
        "patches": [BWAVE_SOP_WIRES, BWAVE_SOP_NAMES, *BWAVE_LDPE_RENAME],
    },
    {
        "id": "koios_spmv",
        "name": "Koios SpMV channels",
        "file": "spmv.v",
        "top": "Big_Channel",
        "koios_top": "spmv",
        "top_reason": "the real top loads 4096-entry matrix RAMs and a vector buffer before the 32 channels run",
        "operand_bits": 8,               # int8 matrix and vector values, 16-bit products and row sums
        "relax_wire": "acc_out",
        "relax_internal": ["Channel.prod", "Accumulator.acc_next"],
        # handshakes, row tracking and FIFO pointers stay exact: data never reaches control
        "precise_internal": SPMV_FIFO + ["Channel.mult_wr_en", "Channel.vec_val_rd_en_reg", "Channel.mat_val_rd_en_reg",
                                         "Accumulator.first_read", "Accumulator.wr_addr", "Accumulator.wr_en",
                                         "Accumulator.last", "Accumulator.done", "Accumulator.row_id_rd_en_reg",
                                         "Accumulator.mult_rd_en_reg", "Accumulator.wr_addr_delay"],
        "precise_signals": ["start", "fetcher_done", "mat_val_empty", "vec_val_empty", "row_id_empty", "out_rd_en",
                            "row_id"],
        "reset": "rst",
        "patches": SPMV_SITES,
    },
]

# Operand ranges: tpu_ws products <= 3 x 2 = 6, 16-term column sums <= 96 (8-bit lanes, wrap at 128);
# reduction job sums of 1024 values stay below 2^20; bwave products <= 127 x 127, 8-term chains <= 129032 (17 bits
# of the 32-bit result); spmv products <= 127 x 127 and 8-element row sums in 16-bit lanes.
SITES.update({
    "koios_tpu_small_ws": {
        "balanced": ["seq_mac.mul_out_temp|wce<=2", "seq_mac.out|wce<=4; mred<=3%"],
        "mul": ["seq_mac.mul_out_temp|wce<=2"],
        "loose": ["seq_mac.mul_out_temp|wce<=4", "seq_mac.out|wce<=8; mred<=6%"],
        "output": ["seq_mac.mul_out_temp|wce<=8", "seq_mac.out|wce<=16"],
    },
    "koios_reduction_layer": {
        "balanced": ["processing_element.sum|wce<=256; mred<=3%"],
        "mul": ["processing_element.sum|wce<=256"],
        "loose": ["processing_element.sum|wce<=1024; mred<=6%"],
        "output": ["processing_element.sum|wce<=65536", *REDUCTION_REGS],
    },
    "koios_spmv": {
        "mul": ["Channel.prod|wce<=4096"],
        "output": ["Channel.prod|wce<=8192", "Accumulator.acc_next|wce<=16384"],
    },
    "koios_bwave_ldpe": {
        "balanced": ["dsp_block_18_18_int_sop_2.prod_x|wce<=512", "dsp_block_18_18_int_sop_2.prod_y|wce<=512",
                     "dsp_block_18_18_int_sop_2.sop|wce<=512; mred<=3%"],
        "mul": ["dsp_block_18_18_int_sop_2.prod_x|wce<=512", "dsp_block_18_18_int_sop_2.prod_y|wce<=512"],
        "loose": ["dsp_block_18_18_int_sop_2.prod_x|wce<=1024", "dsp_block_18_18_int_sop_2.prod_y|wce<=1024",
                  "dsp_block_18_18_int_sop_2.sop|wce<=2048; mred<=6%"],
        "output": ["dsp_block_18_18_int_sop_2.prod_x|wce<=2048", "dsp_block_18_18_int_sop_2.prod_y|wce<=2048",
                   "dsp_block_18_18_int_sop_2.sop|wce<=4096"],
    },
})

ANNOTATIONS.update({
    "koios_tpu_small_ws": {"format": "s8x16", "quality": _quality(8), "plugin": "tpu_like_small_ws.py", "seed": 2026},
    "koios_reduction_layer": {"format": "u20", "quality": _quality(20), "plugin": "reduction_layer.py",
                              "seed": 2026},
    "koios_bwave_ldpe": {"format": "u32", "quality": _quality(17), "plugin": "bwave_ldpe.py", "seed": 2026},
    "koios_spmv": {"format": "u16x32", "quality": _quality(16), "plugin": "spmv.py", "seed": 2026},
})


def suite():
    """Suite entries in the format of scripts/run_suite.py."""
    out = []
    for s in SPECS:
        b = {k: v for k, v in s.items() if k not in ("file", "relax_internal_add")}
        if SITES_PROFILE and s["id"] in SITES:
            b["relax_internal"] = list(SITES[s["id"]][SITES_PROFILE])
        elif os.environ.get("KOIOS_RELAX_ADD", "").strip() not in ("", "0"):     # also relax the accumulator adder
            b["relax_internal"] = b.get("relax_internal", []) + s.get("relax_internal_add", [])
        b.update(files=[KOIOS_ROOT / s["file"]], domain="DNN accelerator", clock="clk", reset_active_low=False,
                 bound=0.0, metric="WCE", plugin_dirs=[PLUGIN_DIR], group="koios")
        b.setdefault("patches", [])
        out.append(b)
    return out
