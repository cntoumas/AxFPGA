# Glossary

Domain terms used across AxFPGA. Code names follow these terms.

**Cone**: the safe combinational region extracted for approximation: logic that drives `(* axc_relax *)` signals and no `(* axc_precise *)` signal (`C_safe = C_relax \ C_precise`). Produced by `ConeExtractor` as `extracted_cone.v`.

**Cone Interface**: the module name, ports, bus ranges, relaxed output and its signedness of a Cone. Parsed once by `axfpga/cone_interface.py` so every step agrees on the relaxed output.

**Bound**: the maximum error allowed on the relaxed output, from `axc_bound` (or `--bound`). A design qualifies only if its error is at most the Bound.

**Metric**: the error measure the Bound applies to: `WCE`, `MED` or `ER`, from `axc_metric`.

**Site**: one place in the Cone where an approximation can be applied: an adder, a multiplier, a named wire or the output bus. Listed by `axfpga/explore/ops.py`.

**Technique**: one kind of approximation. Per Site: truncation with a correction constant, lower-part OR adder, carry cut at 4-bit segments, partial-product pruning. Whole-Cone: output-bit pruning. Design level: partial-product pruning of array multipliers, truncation behind registers.

**Genome**: one point of the search space. For each Site: the Technique applied (or none), its depth and its correction constant.

**Candidate**: one approximate netlist of a Cone, produced from a Genome or taken from a whole-Cone family.

**Area**: FPGA resources counted after Yosys `synth_xilinx`: LUTs, CARRY4, FFs, MUXF, DSP48E1 and BRAM. LUTs are the cost that ranks designs; a candidate may not use more DSP blocks or block RAMs than the exact design. No combined figure is computed.

**Objectives**: what the search minimises for a Candidate that meets the Bound: cost, activity power of the Cone and logic depth.

**Front**: the Candidates that meet the Bound and are not worse than another one in all three Objectives.

**Goal**: the Objective the selected design minimises: `area` (default), `power` or `timing`. Ties are broken by the other Objectives, then by the error.

**Acceptance**: the gates a design passes before it replaces the exact one, in order: savings, control integrity, quality constraints on the application stimulus, held-out stimulus, formal proof (`axfpga/acceptance.py`).

**Attempt**: one design taken through the gates, with the gate that rejected it and the reason.

**Certified**: the selected design has its precise outputs proven identical to the exact design and, when the Metric is `WCE`, its worst-case error proven within the Bound. `MED` and `ER` are reported as measured.
