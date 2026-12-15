# Koios 2.0 action plan: seamless runs with 8-10% LUT savings

Goal: run the Koios (VTR deep-learning) suite through AxFPGA with no per-design manual work, and show at least 8-10% LUT savings on every design where that is physically reachable, with honest reporting of the rest.

Status at start (runs/koios_mac/koios_ab_reports):
- TPU-like small OS: 0% saved, exact design kept. 36,623 LUTs = 208% of xc7z010. Stimulus products <= 21, so WCE <= 12 rejects every candidate.
- conv_layer: 5.0% LC saved (8553 -> 8123), trunc-only champion, SQNR 27.4 dB, held-out within limits.
- Sobel NPU: out of memory (Yosys ~6.7 GB, iverilog miter > 9 GB).

Sources referenced: Book = Ullah & Kumar 2023, Thesis = Zervakis 2018, Survey = Armeniakos et al. 2022.

## Phase 0: Measure the ceiling (no search)

Why: whole-design saving <= arithmetic share x in-cone saving. 8% is impossible where the share is small.

- [ ] 0.1 Script `scripts/koios_share.py`: for each Koios design, synthesize once (`synth_xilinx`, with and without `-nodsp`), extract the Cone, report total LUTs, `cone_luts`, share = cone_luts / total, DSP, BRAM, fits-on-part.
- [ ] 0.2 Pick a target part each design fits on (xc7z020 or larger; add `--part` per spec). Drop the 208% utilization case from xc7z010 reporting.
- [ ] 0.3 Compute the required in-cone saving per design: 8% / share. Mark designs needing > 50% in-cone as "not reachable" (expected: bnn, softmax, eltwise, spmv, float bwave).
- [ ] 0.4 Write `docs/koios-share.md` table: design, total LUT, share, required in-cone saving, reachable yes/no.

Exit: a per-design list of targets. The claim becomes ">= 8% on every design with share >= X%".

## Phase 1: Realistic stimulus (unblocks TPU)

Why: the input distribution decides the optimum (Thesis Ch4 Table 4.1). The current TPU data is 3-bit and leaves no room.

- [ ] 1.1 In `benchmarks/koios/_common.py`, add a stimulus profile `int8`: ReLU activations (50% zeros, rest from a half-normal clipped to the lane range), weights from a Gaussian quantized to the full signed lane (Survey §3.3.1).
- [ ] 1.2 Keep the old profile as `tiny` for regression; select it with `KOIOS_STIM=int8|tiny`, defaulting to `int8`.
- [ ] 1.3 Rescale the WCE caps in `SITES` to the new operand ranges (as a % of lane range, not absolute numbers).
- [ ] 1.4 If a design truly sees narrow data, report the `msb` range-trimming result separately as precision scaling (Survey §3.1), not as circuit approximation.

Exit: TPU small OS finds at least one non-exact candidate under int8 stimulus.

## Phase 2: Error metric and free compensation

Why: a constant mean error is removable at zero cost. Error variance, not WCE, drives dot-product quality (Survey §4.2-4.3).

- [ ] 2.1 Add metrics `bias` (signed mean error) and `var_ed` to `axfpga.quality` and to reports.
- [ ] 2.2 Bias fold-in: after selection, compute E[eps] per MAC from the stimulus and load it as the accumulator reset value in `seq_mac` (no extra LUTs). Behind `AXFPGA_BIAS_FOLD=1`.
- [ ] 2.3 Switch Koios to goal `lut_mred` (or a new `lut_var`) with output SQNR as the gate; site WCE caps stay only as sanity limits.
- [ ] 2.4 Re-check on the held-out stream that the folded bias generalizes (bias computed on stimulus, verified on held-out).

Exit: same SQNR at deeper approximation than the Phase 1 baseline (expected per Survey: about 1.4x more savings at equal loss).

## Phase 3: Stronger operator search

Why: single-technique designs are dominated (Thesis Ch5-6, Book Ch6). Heterogeneity creates Pareto points (Book Ch6: 22/23).

- [ ] 3.1 Enable `--stack on` with `ppl`, `trunc`, `lpa` on the accumulator low bits, and `csd` where weights are constants.
- [ ] 3.2 Group ties: `AXFPGA_TIE=row` (one gene per PE row or per layer) instead of one gene for all MACs.
- [ ] 3.3 Exhaustive x*0 = 0 check for every operator setting (carry prediction can break it). Add a zero-check option where it fails (Survey §3.3.3).
- [ ] 3.4 Keep the most-significant partial-product pair and the sign path exact (Book Ch4 §4.5).

Exit: conv_layer >= 8% LC saved at SQNR >= 30 dB on stimulus and held-out.

## Phase 4: Seamless integration (scale to the whole suite)

Why: full-design search does not scale (Sobel ran out of memory). Use a per-operator library (Thesis Ch6 METHADONE).

- [ ] 4.1 Generalize `scripts/koios_mac.py` into `axfpga/library.py`: characterize each arithmetic module (`qmult`, `signedmul`, `qadd`, `seq_mac`) once, standalone, at its width. Cache its Pareto front by (module hash, width, stimulus).
- [ ] 4.2 Design-level search picks one library point per module instance group. No full-design synthesis per candidate, only for the final picks.
- [ ] 4.3 Auto-spec generator `benchmarks/koios/autospec.py`: detect MAC/multiplier modules and the output bus by pattern. Make counters, address, valid and reset precise by default. Emit a spec dict and a generic plugin (`matmul_jobs` + `lane_sqnr`). Hand overrides only for lstm, bnn, softmax.
- [ ] 4.4 Memory guard: skip the iverilog miter above a LUT threshold and use the sampled netlist check, so no design runs out of memory.
- [ ] 4.5 One command: `scripts/run_suite.py --group koios --all` runs every design end to end.

Exit: every Koios design completes without manual edits.

## Phase 5: Baselines and reporting

Why: the baseline must be strong and at the same bitwidth (Book Ch3, Survey §5).

- [ ] 5.1 Report both `-nodsp` and DSP-enabled runs. With DSPs on, report DSP count and LUTs.
- [ ] 5.2 If a better accurate multiplier (Book Ch3 Booth-Opt) is used, put it in the baseline too. Never count it as approximation saving.
- [ ] 5.3 Final table per design: share, LUT saved, SQNR (stimulus, held-out), bias, var_ed, reachable flag.
- [ ] 5.4 Headline claim: ">= 8% LUT on N/M designs with share >= X%"; list the rest with their ceiling.

## Order and checkpoints

| Step | Depends on | Checkpoint |
|---|---|---|
| Phase 0 | - | share table committed |
| Phase 1 | 0 | TPU leaves the exact fallback |
| Phase 2 | 1 | same SQNR, deeper approximation |
| Phase 3 | 2 | conv_layer >= 8% at 30 dB |
| Phase 4 | 3 | whole suite runs unattended |
| Phase 5 | 4 | final report |

Commit after each checkbox group. Re-run conv_layer as the regression test after every phase.
