# Koios arithmetic share (Phase 0)

Produced by `scripts/koios_share.py -b <id>` (skylla: `CONFIGS=share scripts/skylla/run_matrix.sh`). No search.
Synthesis: Yosys `synth_xilinx -family xc7 -flatten` via `FpgaEstimator`, with `-nodsp` (nodsp) and without it (dsp).
Cone: extracted from the spec `top` exactly as `axfpga/pipeline.py` does (annotate_verilog + ConeExtractor), then synthesized alone.

- share = cone LUT x instances of the spec `top` in the full design / total LUT
- required in-cone saving = 8% / share. Reachable means 50% or less.
- Device is the spec default (`FPGA_DEVICE`). Choosing a part each design fits on is item 0.2.

| Design | Mode | Device (fits) | Total LUT | CARRY4 | FF | MUXF | DSP | BRAM | Cone LUT | Instances | Share | Required in-cone saving | Reachable |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| koios_conv_layer | nodsp | xc7z010 (no) | 55,118 | 1,557 | 15,771 | 0 | 0 | 56 | 6,483 | 7 | 82.3% | 9.7% | yes |
| koios_conv_layer | dsp | xc7z010 (no) | 8,719 | 502 | 10,651 | 0 | 84 | 56 | 64 | 7 | 5.1% | 155.7% | no |
| koios_tpu_small_os | | pending skylla | | | | | | | | | | | |
| koios_lstm | | pending skylla | | | | | | | | | | | |

Notes on koios_conv_layer:
- One `matmul_4x4_systolic` alone: 8,075 LUT (nodsp) and 1,701 LUT + 12 DSP (dsp). The extracted Cone is 6,483 LUT, 96 CARRY4 (nodsp) and 64 LUT + 12 DSP (dsp).
- With DSP inference on, the multipliers go into 84 DSP48E1 and the Cone keeps only 64 LUT, so 8% whole-design LUT saving cannot come from the Cone. With `-nodsp`, 9.7% in-cone saving is enough.
- Neither mode fits the default xc7z010 (17,600 LUT, 80 DSP). The nodsp design needs a larger part. The dsp design exceeds 80 DSP.
