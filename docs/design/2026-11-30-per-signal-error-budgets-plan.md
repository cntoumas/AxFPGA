# Per-signal error budgets and multi-Cone search: implementation plan

**Goal:** every bounded `axc_relax` signal (top output or internal wire) is measured at its own point against its own
contract; bounded internal wires create unbounded fallback outputs; all Cones are searched as one.

**Architecture:** a small signal model (`axfpga/signals.py`) turns Cone metadata into a list of signals and flattens
per-signal errors into one dict (`"<metric>@<signal>"` keys plus `"nerr"`), so the existing `violations()` and the
search objectives work unchanged on several signals. Internal measured points are read by exposing them as extra top
outputs in simulation-only copies (`axfpga/expose.py`); costing never sees those copies. The extractor marks signal
kinds, applies fallback reach (b) and always merges Cones.

**Tech stack:** Python 3.12, pyosys (Yosys 0.70), iverilog/vvp, pytest. Run tests with `.venv/bin/python -m pytest`.

**Spec:** `docs/design/2026-11-30-per-signal-error-budgets-design.md`

## Global constraints

- No mention of Claude, Anthropic or AI tooling in code, comments, docs or commits; no co-author lines.
- Code comments: one-line docstrings and short inline comments only.
- Costed netlists (synthesis, power, depth) never carry exposure ports.
- Fallback outputs have no bound; explicit `axc_precise` outputs always win.
- Fallback reach (b): only the fan-in of the bounded internal wire becomes approximable.
- `--bound` / annotated-mode bound only with exactly one bounded signal; otherwise `ValueError`.
- Single-signal designs with one Cone keep identical results (same errors dict keys, same error axis units).

## Review focus

1. Internal measured wire driven directly by a register: value read at Q, one cycle later than its D; exact and
   approximate are both read at Q, so they align. Test in Task 4.
2. Bounded internal wire inside a submodule instantiated twice: two measured points, both checked. Test in Task 1.
3. Bounded internal wire whose fan-in also feeds an `axc_precise` output: shared cells stay exact, the precise
   output passes the control check. Test in Task 1 and Task 6.
4. Two signals, one with an `axc_plugin`, one without: plugin metric only on its signal. Test in Task 5.
5. A design whose only annotation is an unbounded internal wire: stops with the existing no-bounded-signal status,
   not a crash. Test in Task 3.

---

### Task 0: Regression baseline

**Files:**
- Create: `tests/data/regression/brent_kung_16b_lutwce.json`
- Create: `tests/test_regression_single_signal.py`

- [ ] **Step 1:** At the current HEAD (`2e32f4a`), run brent_kung_16b with `AXFPGA_GOAL=lut_wce AXFPGA_PROVE=0
  AXFPGA_FRONT_POINTS=4 AXFPGA_BUDGET_FE=120 AXFPGA_SEED=1 AXFPGA_TECHNIQUES=trunc,loa,nibble,out_prune --jobs 1
  --inner-jobs 1 --no-cache` via `scripts/run_pyals_yosys_suite.py -b brent_kung_16b`. Save `method`,
  `approx.luts`, `approx.logic_cells`, `errors` and the `design_front` (luts, lcs, wce per point) to the JSON file.
- [ ] **Step 2:** Write `test_brent_kung_16b_unchanged` (marked `@pytest.mark.slow`, skipped unless
  `AXFPGA_SLOW_TESTS=1`): reruns the same command into `tmp_path` and asserts equality with the JSON.
- [ ] **Step 3:** `AXFPGA_SLOW_TESTS=1 .venv/bin/python -m pytest tests/test_regression_single_signal.py -q`: PASS.
- [ ] **Step 4:** Commit `test: single-signal regression baseline`.

### Task 1: Signal kinds, fallback outputs and measured Cone ports in the extractor

**Files:**
- Modify: `axfpga/cone_extractor.py` (relaxed-signal parsing near `:200-300`, seeds, `extract_safe_cone` result)
- Test: `tests/test_signal_kinds.py`

**Interfaces:**
- Produces, in every `meta["relaxed_signals"]` entry: `kind` in `{"output", "internal", "region", "fallback"}`
  (`internal` = internal wire with a bound, measured; `region` = internal wire without a bound; `fallback` = top
  output relaxed by a bounded internal wire, `bound: None`), `instances: List[str]` (flattened wire names; one for
  outputs), and for `internal` entries `cone_ports: List[str]` (Cone module port per instance).
- Keeps `internal: True` on `internal` and `region` entries for existing readers.

- [ ] **Step 1: Write failing tests** in `tests/test_signal_kinds.py`, using the `extract()` helper pattern of
  `tests/test_through_registers.py`:
  - `test_bounded_internal_wire_makes_fallback_output`: module with `(* axc_relax, axc_bound = 8 *) wire [8:0] w =
    a + b;` and unannotated `output [15:0] out = w + d*e;`. Assert kinds `{"w": "internal", "out": "fallback"}`,
    the fallback has `bound is None`, `meta["cell_types"]` has exactly one `$add` (w's adder) and no `$mul`.
  - `test_precise_output_wins_over_fallback`: same plus `(* axc_precise *) output [8:0] p = w;`. Assert
    `meta["status"] == "TAINTED_EMPTY_SAFE_SET"` and no `fallback` entry for `p`.
  - `test_unbounded_internal_wire_is_region`: `(* axc_relax *) wire w` without bound, output `(* axc_relax,
    axc_bound = 4 *) out`. Assert kind `region` for `w`, no fallback entries.
  - `test_internal_wire_in_two_instances`: submodule `sub` with `(* axc_relax, axc_bound = 3 *) wire [7:0] w`,
    instantiated as `u0`, `u1`. Assert one `internal` entry with `instances == ["u0.w", "u1.w"]` and two
    `cone_ports`.
  - `test_measured_wire_is_cone_port`: for the first module, `cone_ports[0]` appears in the output port list of the
    Cone module in `c.v` (parse with `axfpga.cone_interface.parse_cone_interface`).
- [ ] **Step 2:** `.venv/bin/python -m pytest tests/test_signal_kinds.py -q`: FAIL.
- [ ] **Step 3: Implement.**
  - Kind assignment where `sig_meta` is built: `internal` if internal and bound is not None, `region` if internal
    without bound, else `output`.
  - Fallback: after seeds, for each bounded internal wire, walk forward (cell inputs to outputs) to the top outputs
    it reaches. Each reached output that is unannotated (not relaxed, not precise, not `axc_dont_care`) is removed
    from `precise_seeds` and gets a `fallback` entry. Its bits are not added to `relax_seeds` (reach b).
  - Precise outputs stay precise seeds, so shared fan-in stays out of `c_safe`.
  - Cone port: after `submod`, if a measured instance net is not a Cone output port, add one (output wire on the
    Cone module driven by the net, connected to a new net in the shell). Record the port name.
- [ ] **Step 4:** Run the new tests plus `tests/test_through_registers.py tests/test_koios.py
  tests/test_attr_cone_meta.py`: PASS.
- [ ] **Step 5:** Commit `feat(extractor): signal kinds, fallback outputs and measured Cone ports`.

### Task 2: Always one merged Cone

**Files:**
- Modify: `axfpga/cone_extractor.py:428-436`, `axfpga/explore/techniques.py:131`, `axfpga/explore/ops.py:14`,
  `axfpga/pipeline.py` (where `JointTechnique` is built)
- Test: `tests/test_signal_kinds.py`

**Interfaces:**
- Produces: `meta["parts"]: int`, the number of connected components merged into the Cone (1 when connected).
- `JointTechnique(..., max_sites=40 * parts)`; `ops.list_sites(module, out_wire, max_wire_sites=16 * parts)`.

- [ ] **Step 1: Failing tests:**
  - `test_two_relaxed_outputs_share_one_cone`: outputs `y = a + b` and `z = c * d`, both relaxed with bounds.
    Assert `len(meta["cones"]) == 1`, `meta["parts"] == 2`, the Cone has `$add` and `$mul`.
  - `test_kinematics_fwd_both_parts_searched` (skip if `AXFPGA_AXBENCH_ROOT` checkout missing): extract the
    kinematics_fwd spec and assert `meta["parts"] == 2` with one Cone module.
- [ ] **Step 2:** Run: FAIL.
- [ ] **Step 3:** Merge `components = [set(c_safe)]` whenever `c_safe` is non-empty, store `parts`, delete the
  several-Cones warning. Pass `parts` from `d.cone_meta` to the cap arguments.
- [ ] **Step 4:** Run the Task 1 and Task 2 tests and `tests/test_explore.py`: PASS.
- [ ] **Step 5:** Commit `feat(extractor): search every Cone of a design as one`.

### Task 3: Signal model and bound rules

**Files:**
- Create: `axfpga/signals.py`
- Modify: `axfpga/flow.py:100-125`, `axfpga/pipeline.py:450-460` (bound written onto signals), `DesignSpec`
- Test: `tests/test_signals.py`

**Interfaces:**
- `@dataclass RelaxedSignal: name: str; kind: str; width: int; metric: str; bound: Optional[float];
  instances: List[str]; cone_ports: List[str]; quality: Optional[dict]`
- `signals_from_meta(meta: dict) -> List[RelaxedSignal]` (order: outputs and internals in metadata order, fallbacks
  last; `region` entries excluded)
- `bounded(signals) -> List[RelaxedSignal]`
- `points(signal) -> List[str]`: measured point names, `name` for outputs, `"<name>@<instance>"` for internals with
  several instances
- `flat_errors(per_point: Dict[str, Dict[str, float]], signals) -> Dict[str, float]`: for one bounded single-point
  signal and no fallback, returns that point's dict unchanged; otherwise keys `"<metric>@<point>"` for every metric
  of every point and `"nerr" = max over bounded points of err[metric] / bound`
- `flat_limits(signals, per_signal_limits: Dict[str, Dict[str, float]]) -> Dict[str, float]` with the same keys;
  fallback points get no limits
- `primary_key(signals, legacy_primary: str) -> str`: `legacy_primary` for a single bounded point, else `"nerr"`
- `DesignSpec` gains `signals: Optional[List[RelaxedSignal]] = None`; `relax_wire`/`bound` stay and describe the
  first bounded signal.

- [ ] **Step 1: Failing tests** for each function, including:
  - `test_flat_errors_single_signal_is_unchanged`
  - `test_nerr_is_worst_normalized_error`: Y wce 2 of bound 4, Cb med 6 of bound 8, so `nerr == 0.75`
  - `test_fallback_reported_but_unlimited`
  - `test_bound_override_with_two_signals_raises`: `flow` with `override_bound=5` on a two-signal source raises
    `ValueError("--bound needs exactly one bounded signal")`
  - `test_only_unbounded_internal_stops`: flow on a source with only an unbounded internal wire returns
    `flow_status == "STOPPED"`, `reason == "NO_BOUNDED_SIGNAL"`
  - `test_internal_signal_no_longer_stops`: an internal-only bounded design proceeds (assert the scan returns a
    `DesignSpec` with that signal; stub `run_design`).
- [ ] **Step 2:** Run: FAIL.
- [ ] **Step 3:** Implement `signals.py`. In `flow.py`, build signals, apply the `--bound` rule, drop the min over
  bounds and the top-output stop. In `pipeline.py`, write `bench["bound"]` only onto the single bounded signal.
- [ ] **Step 4:** Run `tests/test_signals.py tests/test_cli.py tests/test_fpga_flow.py`: PASS.
- [ ] **Step 5:** Commit `feat: relaxed-signal model and bound rules`.

### Task 4: Exposure of measured points

**Files:**
- Create: `axfpga/expose.py`
- Test: `tests/test_expose.py`

**Interfaces:**
- `port_name(point: str) -> str`: `"axm_" +` the point with non-identifier characters replaced by `_`
- `expose_cone_ports(design_v: Path, top: str, cone_module: str, ports: Dict[str, str], out_v: Path) -> Path`:
  `ports` maps point to Cone port; adds a top output `port_name(point)` driven by the Cone instance's connection on
  that port; the Cone module stays an instance
- `expose_wires(design_v: Path, top: str, wires: Dict[str, str], out_v: Path) -> Path`: `wires` maps point to
  flattened wire name; flattens and adds top outputs driven by those nets
- Both cache by content hash with `axfpga.cache` (namespace `"expose"`).

- [ ] **Step 1: Failing tests:**
  - `test_expose_wires_reads_internal_value`: `w = a + b` inside a submodule; simulate the exposed copy with
    `run_vector_sim` and assert `axm_u0_w` equals `a + b` on 50 random vectors.
  - `test_expose_cone_ports_matches_wire`: extract the Task 1 module, reintegrate with `_reintegrate`, expose by
    Cone port, and assert values equal `expose_wires` on the RTL.
  - `test_registered_point_aligns` (review focus 1): `always @(posedge clk) w <= a + b;` with `w` bounded; the
    exposed exact RTL and exposed reintegrated exact top give identical sequences.
  - `test_exposed_file_name`: both functions write files ending in `_exposed.v`.
- [ ] **Step 2:** Run: FAIL.
- [ ] **Step 3:** Implement with pyosys: find the Cone instance cell (`cell.type == cone_module`), read
  `cell.getPort(port)`, add a port wire, `module.connect`, `fixup_ports`, `write_verilog -noattr`.
- [ ] **Step 4:** Run: PASS.
- [ ] **Step 5:** Commit `feat: simulation-only exposure of measured points`.

### Task 5: One quality evaluator per bounded signal

**Files:**
- Modify: `axfpga/pipeline.py:1038-1057` (`_quality_evaluator`), `axfpga/quality/plugin.py:18-33` (`Context`),
  `axfpga/quality/evaluator.py`
- Test: `tests/test_quality_signals.py`

**Interfaces:**
- `Context` gains `signals: List[str] = field(default_factory=list)`.
- `_quality_evaluators(spec, bench, meta, ports, signals: List[RelaxedSignal]) -> Dict[str, QualityEvaluator]`,
  keyed by signal name, one per bounded signal; each has `ctx.relax_wire == name`, its own format and `QualitySpec`.
- `stimulus_owner(evaluators) -> QualityEvaluator`: the first in signal order that declares `axc_stimulus`,
  `axc_plugin` stimulus, `axc_seed` or `axc_samples`; raises `ValueError` naming both signals when two declare
  different values.
- `_quality_evaluator` stays as a thin wrapper returning the first evaluator (single-signal callers).

- [ ] **Step 1: Failing tests:**
  - `test_plugin_called_once_per_signal_that_names_it` (review focus 4): two signals, plugin file on `Y` only; a stub
    plugin records `ctx.relax_wire`; after `app_metrics_for` on both evaluators the record is `["Y"]`.
  - `test_conflicting_stimulus_raises`
  - `test_signals_listed_in_context`
- [ ] **Step 2:** Run: FAIL.
- [ ] **Step 3:** Implement. Width of an internal signal comes from metadata, not `ports["outputs"]`.
- [ ] **Step 4:** Run with `tests/test_quality_plugin.py tests/test_quality_attrs.py`: PASS.
- [ ] **Step 5:** Commit `feat(quality): one evaluator per relaxed signal`.

### Task 6: Acceptance measures every signal

**Files:**
- Modify: `axfpga/pipeline.py` (`Prepared`, preparation of the exact reference, `_tools.measure`, `_heldout`,
  `_report`), `axfpga/acceptance.py` (`Measurement`), `axfpga/verifier.py:97,713` (control outputs)
- Test: `tests/test_multi_signal_acceptance.py`

**Interfaces:**
- `Prepared` gains `signals: List[RelaxedSignal]`, `evaluators: Dict[str, QualityEvaluator]`,
  `sim_outputs: List[Tuple[str, int]]` (design outputs plus `axm_*` ports).
- `Measurement` gains `per_point: Dict[str, Dict[str, float]]`; `errs` becomes `flat_errors(per_point, signals)`;
  violations are prefixed `"<signal>: "` when there are several signals.
- Exact reference: `expose_wires` on the normalized exact RTL. Candidate: cone-level via `expose_cone_ports` on the
  reintegrated top, design-level via `expose_wires`. Synthesis keeps using the unexposed top.
- Control outputs exclude `fallback` and `dont_care` outputs.

- [ ] **Step 1: Failing tests** (small sources in the test file, flow run with `--budget 60`, `AXFPGA_PROVE=0`):
  - `test_two_outputs_each_bound_enforced`: a candidate that breaks only `Cb`'s bound is rejected with a reason
    starting `"Cb: "`.
  - `test_internal_wire_measured_at_wire`: `w` bounded at 3, fallback `out`; accepted design has
    `result["signals"]["w"]["wce"] <= 3` and `result["signals"]["out"]` present without a limit.
  - `test_precise_output_passes_control` (review focus 3).
  - `test_exposed_copy_never_costed`: monkeypatch `FpgaEstimator.evaluate_netlist` to record its netlist paths during
    a run; none ends in `_exposed.v`.
- [ ] **Step 2:** Run: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run with `tests/test_acceptance.py tests/test_heldout_gate.py tests/test_formal_control.py`: PASS.
- [ ] **Step 5:** Commit `feat: acceptance checks every relaxed signal at its own point`.

### Task 7: The search measures every signal

**Files:**
- Modify: `axfpga/explore/probe.py`, `axfpga/explore/evaluate.py` (`ConeEvaluator`, `GoalMixin.configure`),
  `axfpga/explore/design.py`, `axfpga/pipeline.py` (`_design_probe`, `_explore_stage`)
- Test: `tests/test_probe.py`, `tests/test_lut_wce.py`

**Interfaces:**
- `DesignProbe(shell_v, sim_kw, vectors, points: Dict[str, Tuple[NumberFormat, Optional[str]]], skip, work_dir,
  signals: List[RelaxedSignal])`: `points` maps measured point to (format, Cone port or None for top outputs). The
  probe shell is exposed once at construction.
- `DesignProbe.errors(cone_v) -> Optional[Dict[str, float]]` returns `flat_errors(...)`.
- `_explore_stage`: `primary = primary_key(signals, legacy)`, `limits = flat_limits(...)`; for `"nerr"` the search
  cap is `ERR_CAP` and `base_objectives` uses it.
- `DesignEvaluator` measures through `expose_wires` on each candidate RTL.

- [ ] **Step 1: Failing tests:**
  - `test_probe_two_signals_flat_errors`: keys `wce@Y`, `wce@Cb`, `nerr`.
  - `test_nerr_objective_and_limits`: `GoalMixin.configure("lut_wce", "nerr")` gives `base_objectives[1] ==
    ERR_CAP`, and a point with `wce@Cb` over its limit is infeasible.
  - `test_single_signal_probe_unchanged`: keys identical to today's `error_metrics` output.
- [ ] **Step 2:** Run: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `tests/test_probe.py tests/test_lut_wce.py tests/test_explore.py`: PASS.
- [ ] **Step 5:** Commit `feat(explore): searches measure every relaxed signal`.

### Task 8: Reports and proofs

**Files:**
- Modify: `axfpga/pipeline.py` (`_report`, `_design_front`, `_front_with_champion`), `axfpga/verifier.py`
  (`FormalWceVerifier` targets), `scripts/lut_wce_report.py`, `scripts/seed_union.py`, `README.md`
- Test: `tests/test_result_schema.py`, `tests/test_formal_wce.py`

**Interfaces:**
- `result["signals"]: Dict[str, {"kind", "bound", "metric", "wce", "med", "mred_pct", "er", "pass"}]`, one entry per
  measured point; existing top-level `errors` describe the first bounded signal.
- `design_front` points gain `signals: Dict[str, Dict[str, float]]`.
- WCE proof targets: bounded `output` signals and `internal` signals by Cone port; fallback never proven.
- `docs/schema/result.schema.json` gains `signals` (optional).

- [ ] **Step 1: Failing tests:** schema accepts a two-signal result; `FormalWceVerifier` target list excludes a
  fallback entry and includes an internal entry by Cone port.
- [ ] **Step 2:** Run: FAIL.
- [ ] **Step 3:** Implement; README: attribute section explains internal annotations, fallback outputs, `--bound`
  rule.
- [ ] **Step 4:** Run the two test files and `tests/test_strip_results.py`: PASS.
- [ ] **Step 5:** Commit `feat: per-signal results and proofs`.

### Task 9: End-to-end

**Files:**
- Test: `tests/test_multi_signal_e2e.py` (slow)

- [ ] **Step 1:** `test_rgb2ycbcr_all_three_signals`: suite run of `rgb2ycbcr` (lut_wce, `BUDGET_FE=150`): result has
  three entries in `signals`, every one within its bound, and the Cone holds sites from all three datapaths.
- [ ] **Step 2:** `AXFPGA_SLOW_TESTS=1 .venv/bin/python -m pytest tests/test_multi_signal_e2e.py
  tests/test_regression_single_signal.py -q`: PASS. The full test suite is not run.
- [ ] **Step 3:** Commit `test: multi-signal end-to-end`.
