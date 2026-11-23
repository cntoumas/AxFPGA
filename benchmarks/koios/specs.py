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

SPECS = [
    {
        "id": "koios_tpu_small_os",
        "name": "Koios TPU-like small OS",
        "file": "tpu_like.small.os.v",
        "top": "matmul_16x16_systolic",
        "koios_top": "top",
        "top_reason": "RAMs and APB control sit between the matmul and the real top outputs",
        "relax_wire": "c_data_out",
        "relax_internal": ["seq_mac.mul_out_temp", "seq_mac.add_out"],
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
        "relax_wire": "c_data_out",
        "relax_internal": ["seq_mac.mul_out", "seq_mac.add_out"],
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
        "relax_wire": "ht_out",
        "relax_internal": ["signedmul.result", "qadd2.c"],
        "dont_care": ["add_cf"],         # cell state: its error reaches ht_out, which is measured
        "precise_signals": [],
        "reset": "rst",                  # active-high hold: the gate registers load while rst is low
    },
]

ANNOTATIONS = {
    "koios_tpu_small_os": {"format": "s8x16", "quality": "wce<=8; med<=2; mred<=2%", "plugin": "tpu_like_small_os.py",
                           "seed": 2026},
    "koios_conv_layer": {"format": "s16x4", "quality": "wce<=128; med<=32; mred<=2%", "plugin": "conv_layer.py",
                         "seed": 2026},
    "koios_lstm": {"format": "s16q12", "quality": "wce<=128; med<=32; mred<=2%", "plugin": "lstm.py", "seed": 2026},
}


def suite():
    """Suite entries in the format of scripts/run_pyals_yosys_suite.py."""
    out = []
    for s in SPECS:
        b = {k: v for k, v in s.items() if k != "file"}
        b.update(files=[KOIOS_ROOT / s["file"]], domain="DNN accelerator", clock="clk", reset_active_low=False,
                 bound=0.0, metric="WCE", plugin_dirs=[PLUGIN_DIR], group="koios")
        b.setdefault("patches", [])
        out.append(b)
    return out
