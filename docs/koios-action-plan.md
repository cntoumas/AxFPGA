# Koios 2.0 action plan: seamless runs with 8-10% LUT savings

Goal: run the Koios (VTR deep-learning) suite through AxFPGA with no per-design manual work, and show at least 8-10% LUT savings on every design where that is physically reachable, with honest reporting of the rest. Every framework change must also hold on the AxBench regression set (sobel_filter, kinematics_fwd, neural_network, fir_filter, kmeans_clustering).

Area is reported only as FPGA resources: LUT, CARRY4, FF, MUXF, DSP, BRAM. No Logic Cells.

Sources referenced: Book = Ullah & Kumar 2023, Thesis = Zervakis 2018, Survey = Armeniakos et al. 2022.

## Status (2026-12-15)

Best LUT savings so far, all `-nodsp` (soft-logic multipliers), held-out stream within limits:

| Design | Exact LUT | Old setup (base8) | New setup, best | Winner |
|---|---|---|---|---|
| conv_layer, one matmul cone | 8,075 | -2.0%, SQNR 35.9 dB | -47.4%, exact on stimulus | `msb` k=8 on `a_flopped`, tied over 12 PEs |
| conv_layer, full design | 55,118 | n/a | -49.2% (28,009 LUT) | same, in all 7 matmuls |
| tpu_small_os | 36,623 | -0.14%, SQNR 51.9 dB | -2.45%, exact | `msb` k=1 on `mul_out_temp_reg` |
| sobel_filter | 183 | -26.8%, SQNR 32.4 dB | -30.1%, SQNR 32.0 dB (merge) | wire truncation + `msb` |
| kinematics_fwd | 671 | -8.5% | -14.5%, exact (newn) | wire truncation + `msb` |
| neural_network | 3,842 | -0.7% | -0.7%, exact | 1-bit trims |
| fir_filter, kmeans | 32, 22 | fallback | fallback | too small |
| lstm | 372,124 | running | running | cone probe simulation takes hours |

Caveat: every conv/TPU "exact" result is stimulus-range trimming (`msb`). It is exact only while activations stay below the trimmed range (conv: <= 255). Without `msb`, tied genes gave conv -12.3% at MRED 1.35% (tie1). The `nomsb` run measures this again with all new operators.

Done since the first version of this plan:
- Logic Cells removed; cost = LUTs, savings never add DSP or BRAM (55b8409).
- Tied genes `AXFPGA_TIE=1`: copies of one RTL operation share one gene (888fc17).
- Output-driven site profile `KOIOS_SITES=output`: output SQNR/MRED decide, sites keep a sanity WCE cap (aca8f0e).
- Multi-site fixes: headline errors from the output port (8ebd2dd); plugin, stimulus and SQNR on the output port, so SQNR is enforced for the first time (d10bdc4).
- Operators: `lpa`, `ppl`, `csd` (a8434c9), `ppl comp=mid` (2d2f2d2), `msb` range trimming (cadb03f), netlist `lir` LUT-input removal (fae2c01).
- Search: merge step after the one-site sweep (bed049c). `GNSGA2` (greedy then NSGA-II, 58f1316) lost to plain NSGA-II on every design: do not use it as default.

## Update 2026-12-17 (branch koios-plan-impl)

- First int8 data point (local, conv, `full` techniques, tied, 600 s): cone 8,075 -> 2,102 LUT (-74%), CARRY4 239 -> 161, SQNR 35.2 dB stimulus / 35.3 dB held-out, MRED 3.41% / 3.60%. Most of the saving is `msb` (a, b to 8 bits = the stated int8 width, plus range trims on the 32-bit products and sums); the approximation part is 1-bit truncations. The `msbonly` / `nomsb` configs of `run_matrix.sh` split it.
- Output bias -4.41 against MED 4.42: the error is almost all bias. Bias fold-in (2.2) is the biggest remaining lever: a reset-value gene on accumulator registers would let the search remove it at zero LUT cost.
- New designs (specs + plugins): koios_tpu_small_ws, koios_reduction_layer, koios_bwave_ldpe (smoke tests in progress).
- LSTM: site listing timeout raised (f30a845), lir skipped on huge cones and incremental on large ones (0b162e2).
- Launcher `scripts/skylla/run_matrix.sh` (designs x configs full/nomsb/msbonly/dsp/share), collector `scripts/koios_report.py`.

## Phase 0: Measure the ceiling (no search)

Why: whole-design saving <= arithmetic share x in-cone saving. 8% is impossible where the share is small.

- [x] 0.0 conv_layer: per-module breakdown. `qmult` 531 LUT per PE, about 80% of arithmetic; cone = one `matmul_4x4_systolic` (8,075 LUT) shared by 7 instances.
- [x] 0.0b Synthesis noise floor: renamed exact copies give identical counts (Yosys is deterministic).
- [x] 0.1 (8290124, 681294c; conv row in docs/koios-share.md: nodsp share 82.3%, needs 9.7% in-cone; with DSP on the cone keeps 64 LUT, share 5.1%, 8% unreachable from the cone) Script `scripts/koios_share.py`: for each Koios design, synthesize once (with and without `-nodsp`), extract the cone, report total LUT, cone LUT, share = cone / total, DSP, BRAM, fits-on-part.
- [ ] 0.2 Pick a target part each design fits on (xc7z020 or larger; `--part` per spec).
- [ ] 0.3 Required in-cone saving per design = 8% / share. Mark designs needing > 50% in-cone as "not reachable".
- [ ] 0.4 `docs/koios-share.md`: design, total LUT, share, required in-cone saving, reachable.

Exit: a per-design list of targets.

## Phase 1: Realistic stimulus, real widths, DSP baseline (do first)

Why: the input distribution decides the optimum (Thesis Ch4 Table 4.1), and the conv headline depends entirely on it. A saving measured against a wider-than-needed datapath is inflated (Survey §5); a saving that vanishes when multipliers map to DSP48 is not a LUT saving in practice.

- [x] 1.1 (204099a) In `benchmarks/koios/_common.py`, add stimulus profile `int8`: ReLU activations (50% zeros, rest half-normal clipped to the int8 range), weights Gaussian quantized to int8 (Survey §3.3.1). Keep the old profile as `tiny`; `KOIOS_STIM=int8|tiny`, default `int8`.
- [x] 1.2 (dbb70c3) State each design's deployment operand width in its spec (e.g. int8 data in 16-bit lanes). This fixes what `msb` trimming may claim.
- [x] 1.3 (46dc23f) Rescale the WCE caps in `SITES` to the new ranges as a % of lane range.
- [ ] 1.4 Report two columns per design: **precision scaling** (`msb` down to the stated width, Survey §3.1) and **approximation on top** (all other operators, `msb` limited to the stated width). The Phase 3 target applies to the approximation column.
- [ ] 1.5 Run conv and TPU in four configurations: {with, without `msb`} x {`-nodsp`, DSP enabled}. With DSP on, report DSP count next to LUT.

Exit: TPU leaves the exact fallback under int8 stimulus, and the four-way conv/TPU table exists.

## Phase 2: Error metric and free compensation

Why: a constant mean error is removable at zero cost; error variance, not WCE, drives dot-product quality (Survey §4.2-4.3). Uncompensated bias accumulates (Book Ch2 §2.4).

- [x] 2.1 (91eabf1, 3433b9f port_bias) Add metrics `bias` (signed mean error) and `var_ed` to `axfpga.quality` and the reports.
- [ ] 2.2 Bias fold-in: after selection, compute E[eps] per MAC on the stimulus and load it as the accumulator reset value in `seq_mac` (no extra LUTs). Behind `AXFPGA_BIAS_FOLD=1`. Prefer this over in-operator compensation (see 3.3).
- [x] 2.3 Koios uses goal `lut_mred` with output SQNR as the gate; site WCE caps are sanity limits only.
- [ ] 2.4 Verify the folded bias on the held-out stream.

Exit: same SQNR at deeper approximation than Phase 1. (Survey: bias update gave 1.4x more energy reduction at 0.5% loss; ASIC energy, re-derive for LUTs.)

## Phase 3: Stronger operator search

Why: single-technique designs are dominated (Thesis Ch5-6, Book Ch6); heterogeneity creates Pareto points.

- [x] 3.1 Stacking with `ppl`, `trunc`, `lpa`, `csd`, plus `msb` and `lir`.
- [x] 3.2 Ties: one gene per RTL operation class (`AXFPGA_TIE=1`). Split by PE row only after 2.2 (per-row bias is where classes would differ).
- [x] 3.3 **Exact x*0 check.** Done for `ppl` and `ppg` (exhaustive test); `ppl comp=mid` now gates its constant on non-zero operands. Open: `wire comp=mid` on an operand still maps a zero operand to the midpoint. (Survey §4.3, §3.3.3; commit 7c55e42)
- [x] 3.4 Most-significant partial-product pair kept exact in `ppl` (Book Ch4 §4.5).
- [~] 3.5 (03815fe, d8e6bd0) No candidate power simulation for `lut_*` goals; no second full-design synthesis for the context check. Local conv, int8, 8 jobs: 106 evaluations in 600 s (was 64 in 1,800 s); per evaluation synthesis ~52 s, error simulation ~0.5 s, so synthesis is the remaining cost. Open: isolated-cone costing with front re-costing. Evaluation cost: conv got 64 evaluations in 1,800 s, TPU 96 in ~54 min. Cost candidates on the isolated cone and re-cost only front points in the full design; or use the Phase 4 library earlier. Book Ch2 §2.5: MBO, not GA, when evaluations are expensive.
- [x] 3.6 Merge step after the one-site sweep composes each site's best setting (bed049c).

Exit: conv_layer >= 8% LUT saved in the **approximation column** (Phase 1.4) at SQNR >= 30 dB on stimulus and held-out.

## Phase 4: Seamless integration (scale to the whole suite)

Why: full-design search does not scale (Sobel NPU out of memory; LSTM at 372k LUT takes hours before its first candidate). Use a per-operator library (Thesis Ch6 METHADONE).

- [ ] 4.1 Generalize `scripts/koios_mac.py` into `axfpga/library.py`: characterize each arithmetic module (`qmult`, `signedmul`, `qadd`, `seq_mac`) once, standalone, at its width. Cache its Pareto front by (module hash, width, stimulus).
- [ ] 4.2 Design-level search picks one library point per module class. Full-design synthesis only for the final picks.
- [ ] 4.3 Auto-spec generator `benchmarks/koios/autospec.py`: detect MAC/multiplier modules and the output bus; counters, address, valid, reset precise by default; generic plugin (`matmul_jobs` + `lane_sqnr`). Hand overrides only for lstm, bnn, softmax.
- [ ] 4.4 Memory and time guard: skip the iverilog miter and full probe simulation above a LUT threshold; use the sampled netlist check.
- [ ] 4.5 One command: `scripts/run_suite.py --group koios --all`.

Exit: every Koios design completes without manual edits.

## Phase 5: Baselines and reporting

Why: the baseline must be strong and at the same bitwidth (Book Ch3, Survey §5).

- [ ] 5.1 (moved to 1.5) DSP-enabled runs next to `-nodsp`.
- [ ] 5.2 If a better accurate multiplier (Book Ch3 Booth-Opt) is used, put it in the baseline too; never count it as approximation saving.
- [ ] 5.3 Final table per design: share, LUT/CARRY4/FF saved, precision-scaling and approximation columns, SQNR (stimulus, held-out), bias, var_ed, reachable flag.
- [ ] 5.4 Headline: ">= 8% LUT on N/M designs with share >= X%", separate from precision scaling; list the rest with their ceiling. Same table for the AxBench regression set.

## Order and checkpoints

| Step | Depends on | Checkpoint |
|---|---|---|
| Phase 0 | - | share table committed |
| Phase 1 | 0 | four-way conv/TPU table; TPU leaves exact fallback under int8 |
| 3.3 x*0 check | - | can run in parallel with Phase 1 |
| Phase 2 | 1 | same SQNR, deeper approximation |
| Phase 3 | 2 | conv >= 8% in the approximation column at 30 dB |
| Phase 4 | 3 | whole suite runs unattended |
| Phase 5 | 4 | final report |

Commit after each checkbox group. Re-run conv_layer and the AxBench regression set after every phase.
