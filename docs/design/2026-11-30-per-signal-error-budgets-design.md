# Per-signal error budgets and multi-Cone search

Status: design, 2026-11-30. Branch `koios`.

## Intent

Every `(* axc_relax *)` annotation is its own error contract (metric, bound, number format), measured where it is
declared, including on internal wires. A design is accepted only when every contract holds. Once every relaxed
signal is measured, all Cones of a design are searched together.

Why: the tool claims that a designer can annotate anywhere. Today several bounds are collapsed into the strictest one
(`flow.py:100-104`), only the first relaxed signal is measured (`flow.py:108-110`), it must be a top output
(`flow.py:113-118`), and only the first extracted Cone is searched (`cone_extractor.py:619`, `pipeline.py:694`,
`cone_interface.py:15-24`). With several relaxed outputs (rgb2ycbcr: Y, Cb, Cr) the flow can search one Cone while
measuring another output, so savings in the unmeasured Cones are unchecked.

## Goals

1. Several relaxed signals per design, each with its own metric, bound and format. All must hold.
2. Internal wires as measured points: the error of an annotated internal wire is measured at that wire.
3. Fallback relaxation: an internal annotation makes the top outputs it feeds approximable without annotating them.
4. One search over every Cone of the design (item 7), safe because every relaxed signal is measured.
5. Single-signal designs with one connected Cone give the same results as before.

## Non-goals

- A bound on fallback outputs, or a bound derived from the internal wire. Fallback outputs have no bound.
- One Pareto axis per signal. The search keeps two objectives (cost metric, one error number).
- Splitting a design into separate per-Cone searches and combining fronts.
- New metrics or plugin features beyond passing the extra signals through.

## Anti-goals (a failure even if it works)

- Costing (LUT, LC, depth, power) on a netlist that carries the extra measurement ports. Synthesis and power must see
  the design as written.
- Any relaxed signal with a bound that is not measured, or measured silently on another signal.
- Loosening an output the designer marked `(* axc_precise *)`.

## Decided behaviour

### Signals

- A relaxed signal is a top output or an internal wire with `axc_relax`. Its contract is its own `axc_metric`,
  `axc_bound`, `axc_format` (and `axc_quality` constraints when present).
- An internal wire with `axc_relax` but no bound keeps today's meaning: it widens the relaxed region and is judged
  through the outputs (the Koios `relax_internal` path). It is not a measured point.
- A wire inside a module instantiated several times becomes one measured point per flattened instance, each with the
  annotation's bound.

### Fallback outputs

- When an internal wire with a bound reaches a top output that has no annotation, that output becomes a fallback
  output. The designer does not annotate it. Internal wires without a bound never create fallback outputs.
- Today such an output defaults to precise, and its fan-in removes the internal wire's logic from the Cone.
- Reach: a fallback output stops being a precise seed only for the fan-in of the annotated wire. Only that fan-in
  becomes approximable; the logic between the wire and the output and any side inputs of that logic (for example
  `d*e` in `out = w + d*e`) stay exact. Every approximation is therefore covered by the wire's bound.
- A fallback output has no bound. Its errors are measured and reported, and the application metric or plugin still
  runs on it. It is excluded from the control-integrity check.
- An explicit `(* axc_precise *)` output always wins: the logic it needs stays exact.
- `axc_dont_care` outputs keep their meaning.

### Signals in the attributes, `--bound` and stimulus

- Several signals are supported through attributes in the sources. `DesignSpec` for benchmarks without attributes
  stays single-signal.
- `--bound` (and `DesignSpec.bound` in annotated mode) applies only when the design has exactly one bounded signal;
  with several it is an error. The bound is no longer written onto internal wires without a bound.
- A design without any bounded signal stops, as it does today without relaxed signals.
- Stimulus, seed, sample count and horizon come from the first bounded signal that declares them. Different
  declarations on two signals are an error.
- A plugin's `metric()` runs once per signal that names the plugin, with `ctx.relax_wire` set to that signal and
  that signal's application threshold. Existing plugins keep working. The plugin context also lists every signal.

### Acceptance

- Every bounded signal is checked against its own constraints on the application stream and the held-out stream.
  A rejection reason names the signal.
- Outputs that are neither relaxed, fallback nor don't-care are control outputs, checked bit-exact as today.

### Search error axis

- One signal: unchanged. The error axis is that signal's primary error in its own units (`wce` or `med`).
- Several signals: the error axis is the worst normalized error, `max_i(err_i / bound_i)`, using each signal's
  primary metric. 1.0 means some signal is at its limit. Per-signal limits stay hard constraints in the search
  (`violations`).

### Measurement (approach A, chosen)

- Internal measured wires are read in simulation by exposing them as extra top outputs in a simulation-only copy of
  each netlist (Yosys `expose`). The costed netlist is never exposed.
- To keep the measured point stable across candidates, extraction cuts the Cone at an annotated internal wire: the
  wire is a port of the Cone module. Operators never change Cone ports, so every candidate keeps the wire. In the
  shell and the probe shell the measured net is the net connected to that Cone port.
- The exact design is exposed the same way, so exact and approximate values are compared at the same point, cycle by
  cycle, with the same skip as outputs.

### Multi-Cone (item 7)

- After item 6, all connected components of the safe cells are always merged into one Cone (the path internal
  relaxed wires already use, `cone_extractor.py:430-432`), and the warning about several Cones goes away.
- This also applies to single-signal designs that split today: kinematics_fwd, kinematics_inv and both `_bhv`
  variants have 2 components each, and only the first is searched today. Their results change.
- The joint-genome caps (`techniques.py:131`, 40 arithmetic sites; `ops.py:14`, 16 wire sites) scale with the number
  of merged components so that every component keeps sites.

## Approaches considered

- **A. Simulation-only exposure plus a Cone cut at measured wires (chosen).** Honest costing; stable names through
  Cone ports. Costs one Yosys pass per simulated netlist (cacheable) and stops approximations from merging across a
  measured wire, which is what annotating it there asks for.
- **B. Hierarchical references in the testbench.** Rejected: flattening and reintegration rename nets, so it breaks
  silently.
- **C. Permanent top ports in the working copy.** Rejected: the ports block optimization, so LUT, LC and depth are no
  longer those of the design.

## Parts touched

- `cone_extractor.py`: fallback outputs, measured internal wires as Cone ports, relaxed-signal metadata (kind:
  output, internal-measured, internal-region, fallback), merged Cones.
- `flow.py`, `pipeline.py` (`DesignSpec`, `Prepared`, measurement, report): a list of signals instead of
  `relax_wire`/`bound`; the CLI stop for internal signals goes away.
- `explore/probe.py`: several measured nets, exposure of internal nets in the probe shell.
- `explore/evaluate.py`, `explore/design.py`: errors per signal, the normalized error axis, violations per signal.
- `quality/evaluator.py`, `quality/plugin.py`: one evaluator per signal; the plugin context gains the list of
  signals.
- `acceptance.py`: per-signal checks and reasons.
- `verifier.py`: control outputs exclude fallback outputs; the WCE proof checks each bounded signal that is a Cone
  port.
- Result record: a per-signal error table; `design_front` gets per-signal errors. The existing single-signal fields
  stay and describe the first bounded signal.

## Tests

- Two relaxed outputs with different bounds (rgb2ycbcr shape): each measured, each bound enforced, both Cones searched.
- Internal wire with a bound and an unannotated output: output becomes fallback, internal error measured at the wire,
  output error reported without a limit.
- Internal relaxed wire next to an explicit `axc_precise` output: that output's logic stays exact and passes the
  control check.
- Internal wire without a bound (Koios style): behaviour unchanged.
- Internal wire with a bound feeding `out = w + d*e`: only `w`'s fan-in is in the Cone; `d*e` and the final adder
  stay exact.
- `--bound` with two bounded signals is an error.
- A plugin on each of two signals is called once per signal with its own `ctx.relax_wire`.
- kinematics_fwd: both components are in the searched Cone.
- Regression: a single-signal benchmark with one Cone (brent_kung_16b, lut_wce, fixed seed) gives the same front and
  champion as before.

## Left to the implementation

- Signal ordering and naming in reports, the metadata field names, and how exposure is cached.
- How per-instance measured points are named.
- How the caps scale with merged components.
- The single-output assumptions in the pyALS catalog, `out_prune`, LutNet, the joint `out` sites and
  `write_exact_cone`.
- Whether a registered measured wire is read at Q or at D.
