# AxFPGA

Attribute-driven approximate computing for FPGAs, starting from standard Verilog.

The designer marks in plain Verilog which signals may be approximated and by how much. AxFPGA finds
the logic behind those signals, explores approximate versions of it, and returns the cheapest design
that meets the error limits, measured after synthesis for a Xilinx 7-series device (Zybo Z7-10,
`xc7z010` by default).

The marks are IEEE 1364 attributes (`(* ... *)`), so the source stays legal Verilog for every tool.
Synthesis and simulation use open-source tools only: Yosys (through `pyosys`) and Icarus Verilog.
Vivado is optional and used only for place-and-route sign-off.

## How it works

1. **Annotate.** Attributes on wires, regs or ports say what is relaxed and how much error is allowed.
2. **Extract.** Yosys elaborates the design. AxFPGA extracts the *Cone*: the combinational logic that
   drives the relaxed signals and no precise signal.
3. **Explore.** Each *site* of the Cone gets one gene: the technique applied there (or none) and its
   depth. A site is an adder, subtractor or multiplier, an internal wire, or the relaxed output bus.
   NSGA-II searches the combinations. Every candidate is synthesized with `synth_xilinx` and simulated,
   so cost and error are measured, not estimated. Whole-Cone and whole-design techniques are searched
   alongside.
4. **Select and verify.** Points of the front are put back into the full design, in goal order. A point
   is accepted when it passes, in order: resource savings, intact precise outputs, the quality limits on
   the application stimulus, the same on a held-out stimulus, the netlist check, and SAT proofs
   (optional). The netlist check simulates the mapped design bit-parallel against the exact one on every
   input combination up to `AXFPGA_CHECK_BITS` input bits (seeded random inputs above), for combinational
   designs whose bounded signals are top outputs; it also gives the reported errors of the front points.
   A rejected point moves the selection to the next one; after `tries` rejections the exact design is kept.
5. **Report.** The selected design, the front, utilization (LUT, CARRY4, FF, DSP), an activity-based
   power estimate, every error metric, the application metric, and the accepted netlist.

### Techniques

| Technique | Level | What it does |
|:--|:--|:--|
| `joint` | Cone | Per-site genome. Sites: `+`, `-`, `*`, unary `-`, `<`/`<=`/`>`/`>=` and shifts (shift amounts untouched). Operators: `trunc` (zero the low operand bits, optional mid correction), `loa` (lower-part OR adder), `lpa` (LUT-predicted-carry adder: each low bit's carry predicted from the two bits below it, six inputs per bit, so one LUT6 each), `nibble` (carry chain cut at 4-bit boundaries), `ppg` (partial-product pruning by column), `ppl` (unsigned `*` rebuilt as fused partial-product row pairs, the k lowest-weight (pair, column) LUT units removed, the most-significant pair kept), `csd` (`*` by a constant as shift-and-add of its canonical signed digits, the k least-significant digits dropped), `wire` and `out` (low bits of a wire or of the output tied to a constant). A Cone with no word-level arithmetic (a gate netlist) gets two gate sites from the column weight of each gate (partial product `a[i]&b[j]`: i+j; sum logic keeps its inputs' weight; a carry adds one): `gate@pp` with `gppg` (the k lowest-weight partial products tied to 0) and `gate@col` with `gtrunc` (gates below column k tied to 0), `gloa` (below column k sums become OR, carries 0) and `gcut` (carries into columns 4, 8, ..., 4k tied to 0). One operator per site by default; with `--stack on` every operator of a site has its own depth (0: off), so the search picks any combination; a site's operators apply in a fixed order (`trunc`, `csd`, `ppg`, `ppl`, `loa`, `lpa`, then `nibble` on the adder above the low part; `gppg`, `gcut`, `gloa`, `gtrunc`), and settings another operator already covers are dropped before evaluation |
| `out_prune` | Cone | Low bits of the relaxed bus forced to 0 |
| `ppg_design` | Design | Anti-diagonal partial-product pruning of AxBench array multipliers (`UB1BPPG_*` cells): one depth for all of them, or with `--ppg-granularity instance` one gene per multiplier instance in the fan-in of the bounded relaxed signals (`--ppg-partial on`: cells dropped in weight order, so partial anti-diagonals; `--ppg-comp quarter`: dropped cells may be tied to 1 for a quarter of the dropped weight; `--ppg-shapes diag+rows`: a gene may instead drop a run of partial-product rows). Benchmark-specific: runs only when listed in `AXFPGA_TECHNIQUES`; the word-level `ppg` covers any `*` |
| `trunc_reg` | Design | Operand truncation of the arithmetic behind internal registers (`--through-registers`) |

### Goals

| Goal | Search objectives | Selected design |
|:--|:--|:--|
| `area` (default) | LUTs (never more DSP or BRAM), power, logic depth | fewest LUTs |
| `power` | same | lowest power that does not cost area |
| `timing` | same | shallowest logic that does not cost area |
| `lut_wce` | LUTs, primary error | fewest LUTs; up to `AXFPGA_FRONT_POINTS` front points are also synthesized in the full design and reported |
| `power_wce` | power, WCE | lowest power |
| `lut_med`, `lut_mred`, `power_med`, `power_mred` | LUTs or power, MED or MRED | as above, on the named error |

Only the error metric of the goal rejects a design: under `lut_wce` only WCE, under `lut_med` only MED. The other `axc_quality` constraints are checked and reported in `quality`, but do not reject. `area`, `power` and `timing` keep every annotated constraint as a gate. With several relaxed signals, the goal's metric applies to every signal's `axc_bound`.

## Annotation example

```verilog
module mac (
    input                    clk,
    (* axc_precise = "1" *)  input  enable,
    (* axc_precise = "1" *)  input  clear,
    input  [7:0]             a, b,
    (* axc_relax = "1", axc_metric = "WCE", axc_bound = "64" *)
    output reg [19:0]        acc_out
);
```

| Attribute | Meaning |
|:--|:--|
| `axc_relax` | the signal may be approximated |
| `axc_precise` | the signal must stay exact |
| `axc_bound` | maximum error allowed on the relaxed signal |
| `axc_metric` | the measure the bound applies to: `WCE`, `MED` or `ER` |
| `axc_quality` | several limits at once, e.g. `"wce<=64; mred<=1%; wcre<=1000%"` (metrics: `wce`, `med`, `mred`, `wcre`, `er`, `rmse`, and `app` for the plugin's application metric) |
| `axc_format` | number format of the relaxed bus: `u<N>`, `s<N>` (two's complement), `sm<N>` (sign-magnitude), `q<F>` fraction bits, `x<L>` lanes; `s<N>w` measures errors modulo 2^N (wrapping adders) |

Every relaxed signal is its own contract: its error is measured where it is declared and checked against its own
bound, and a design is accepted only when all hold. All Cones of a design are searched together.

- **Internal wires.** `axc_relax` with `axc_bound` on an internal wire measures the error at that wire. The top
  outputs it reaches need no annotation: unannotated ones become fallback outputs, whose errors are reported without a
  bound. Only the wire's own fan-in is approximated; the logic after it stays exact. An `axc_precise` output always
  wins. `axc_relax` without a bound on an internal wire only widens the relaxed region.
- **`--bound`** replaces the bound only when the design has exactly one bounded signal.
- **Results** list every measured point under `signals`; the search ranks points by the worst error divided by its
  bound.

## Install

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Icarus Verilog (`iverilog`, `vvp`).
Yosys 0.70 comes with the `pyosys` wheel; no system Yosys is needed. The single-objective baseline
algorithms (`OriginalTS`, `OriginalSA`, `JADE`, `EliteSingleGA`, `OriginalACOR`) also need
[mealpy](https://github.com/thieu1995/mealpy) (`uv pip install --no-deps mealpy opfunu pandas`; mealpy pins an old numpy).

```bash
git clone https://github.com/cntoumas/AxFPGA.git && cd AxFPGA
uv sync --extra dev
.venv/bin/python -m pytest tests
```

## Run

One design:

```bash
.venv/bin/axfpga -i tests/data/toy_add.v -o build/toy
.venv/bin/axfpga -i tests/data/toy_add.v -o build/toy_timing --goal timing --budget 300
```

The output folder holds `result.json` (format in `docs/schema/result.schema.json`), `flow_summary.json`,
the approximate top level, the exact and approximate mapped netlists, and an SDC file.

### Settings

Environment variables (`axfpga/config.py`); command-line options override them.

| Variable | Default | Meaning |
|:--|:--|:--|
| `AXFPGA_GOAL` | `area` | `area`, `power`, `timing`, `lut_wce`, `power_wce`, `lut_med`, `power_med`, `lut_mred` or `power_mred` |
| `AXFPGA_ALGORITHM` | `NSGA2` | also `PMOTS`, `random`, `OriginalTS`, `greedy` and others in `axfpga/explore/search.py` |
| `AXFPGA_BUDGET_FE`, `AXFPGA_BUDGET_S` | 1000, 1800 | evaluations and seconds of the joint search |
| `AXFPGA_POPULATION` | 40 | population size |
| `AXFPGA_DESIGN_BUDGET_FE` | 300 | evaluations of each whole-design search (`ppg_design`, `trunc_reg`), at most `AXFPGA_BUDGET_FE` |
| `AXFPGA_SEED` | 1 | search seed |
| `AXFPGA_JOBS` | 1 | parallel evaluations |
| `AXFPGA_TECHNIQUES` | all generic | comma-separated subset of the techniques; `ppg_design` (AxBench `UB1BPPG_*` cells only) runs only when listed |
| `AXFPGA_TRIES` | 12 | front points checked in the full design before the exact design is kept |
| `AXFPGA_PROVE` | 1 | SAT proofs of the accepted design; 0 for simulation checks only |
| `AXFPGA_FRONT_POINTS` | 0 | front points synthesized in the full design and reported |
| `AXFPGA_CHECK_BITS` | 24 | netlist check of accepted and front designs: every input combination up to this many input bits |
| `AXFPGA_CHECK_SAMPLES` | 16777216 | netlist check above `AXFPGA_CHECK_BITS`: seeded random inputs (both 0: no check) |
| `AXFPGA_MUTATION` | pymoo default | NSGA-II per-gene mutation probability |
| `AXFPGA_NO_ENUM` | 0 | 1: run the search algorithm even when the space fits the budget (no exhaustive enumeration) |
| `AXFPGA_GATE_ALL` | 0 | 1: every `axc_quality` constraint rejects under the error goals, not only the goal's metric |
| `AXFPGA_STACK` | 0 | `joint`: one depth per operator of a site, so a site's operators combine (`--stack on`) |
| `AXFPGA_GATE_SITES` | auto | gate sites of gate-level arithmetic: `auto` only in a Cone without word-level arithmetic, `on` also beside it, `off` never |
| `AXFPGA_THROUGH_REGISTERS` | 0 | also approximate arithmetic behind internal registers |
| `AXFPGA_DEPTH_SLACK` | 0 | `*_wce` goals: logic levels allowed above the exact design's |
| `AXFPGA_PPG_GRANULARITY`, `AXFPGA_PPG_PARTIAL`, `AXFPGA_PPG_COMP`, `AXFPGA_PPG_SHAPES` | `design`, 0, `none`, `diag` | `ppg_design` options (`--ppg-granularity`, `--ppg-partial`, `--ppg-comp`, `--ppg-shapes`); design-level searches with more than one gene run NSGA-II (population at most 24) |
| `AXFPGA_CACHE_MAX_GB`, `AXFPGA_CACHE_MIN_FREE_GB` | 20, 5 | cache size cap (least recently used entries are pruned) and free space kept |
| `AXFPGA_YOSYS_CPU_S` | 7200 | CPU-time limit of one Yosys run |
| `AXFPGA_AXBENCH_ROOT` | `~/Downloads/axbench-verilog` | AxBench checkout |
| `AXFPGA_YOSYS`, `AXFPGA_VIVADO` | bundled, none | tool commands |
| `AXFPGA_CACHE` | `build/.cache` | content-hash cache of synthesis and simulation results |

### Vivado sign-off

```bash
.venv/bin/python scripts/vivado_edif.py --run-build build/<run> --run-results runs/<run>/results.json \
  --out runs/<run>/vivado --vivado <path to vivado>
```

`vivado_edif.py` writes the exact and approximate Yosys netlists as EDIF and runs `link_design`,
`place_design`, `phys_opt_design` and `route_design` with a 10 ns clock (no Vivado synthesis). Power comes
from the SAIF of a post-route timing simulation on the application stimulus; `vivado_saif.py` holds that
step.

## Benchmarks

### AxBench

13 designs from the Verilog version of AxBench: Brent-Kung and Kogge-Stone
adders (16 and 32 bit), array multipliers (16 and 32 bit), FIR filter, Sobel filter, forward and inverse
kinematics, k-means, a neural network and the Sobel neural processing unit. The RTL is read from an AxBench
Verilog checkout at `AXFPGA_AXBENCH_ROOT`. `benchmarks/axbench/` holds the quality annotations of every design
(`annotations.py`) and the application plugins that generate their stimulus and compute their application
metric (PSNR, accuracy, ...).

```bash
# every design except sobel_npu (needs more than 15 GB of memory; add -b sobel_npu to run it)
.venv/bin/python scripts/run_suite.py --out-dir runs/my_run --build-dir build/my_run --jobs 4

# a few designs, LUTs vs WCE, no proofs
AXFPGA_GOAL=lut_wce AXFPGA_PROVE=0 AXFPGA_FRONT_POINTS=8 \
  .venv/bin/python scripts/run_suite.py --out-dir runs/lutwce --build-dir build/lutwce \
  -b fir_filter -b kogge_stone_16b
.venv/bin/python scripts/lut_wce_report.py runs/lutwce/results.json
```

### EvoApproxLib

22 adder and multiplier families of [EvoApproxLib](https://ehw.fit.vutbr.cz/evoapproxlib/) (7 to 16 bit,
signed and unsigned), in `benchmarks/evoapprox/`:

| Path | Contents |
|:--|:--|
| `<family>_exact.v` | exact word-level operator (`assign O = A * B;`), annotated with the family's largest library WCE |
| `gate/` | the exact gate-level circuit of 20 families from the library (MIT License, headers kept) |
| `gate_start/` | the same circuits with the relaxed-output annotation, as gate-level starting points |
| `exhaustive.py` | stimulus plugin: every input combination up to 16 input bits, 65536 seeded random vectors above |

A family run searches LUTs against WCE without DSPs. The scripts then check the front exhaustively and
compare it with every library design of the family, synthesized with the same Yosys flow:

```bash
.venv/bin/axfpga -i benchmarks/evoapprox/mul8u_exact.v -o runs/evo/mul8u --nodsp --goal lut_wce \
  -s 4096 --plugin benchmarks/evoapprox/exhaustive.py
.venv/bin/python scripts/evoapprox_library.py --lib <EvoApproxLib checkout> --family mul8u -o runs/evo/lib
.venv/bin/python scripts/evoapprox_verify.py --run runs/evo/mul8u --family mul8u -o runs/evo/verify_mul8u.csv
.venv/bin/python scripts/evoapprox_compare.py --run runs/evo/mul8u --lib runs/evo/lib/lib_mul8u.csv \
  --name mul8u --verified runs/evo/verify_mul8u.csv -o runs/evo/cmp_mul8u
.venv/bin/python scripts/evoapprox_report.py --dir runs/evo -o runs/evo/summary.md
```

Gate-level runs use `gate_start/<family>_gate.v` as input; the Cone then has no word-level arithmetic and
gets gate sites (`AXFPGA_GATE_SITES`).

## Repository layout

| Path | Contents |
|:--|:--|
| `axfpga/` | the framework: Cone extraction, `explore/` (sites, techniques, search, evaluation), acceptance, verification, power, reporting |
| `benchmarks/` | AxBench annotations and plugins (`axbench/`), EvoApproxLib families (`evoapprox/`) |
| `scripts/` | AxBench suite runner, EvoApproxLib comparison, reports, Vivado sign-off |
| `tests/` | unit and integration tests; small test designs in `tests/data/` |
| `docs/` | result schema and design notes |

Run outputs go to `build/` (working files) and `runs/` (reports); both are ignored by git.

## Status

Working: annotation, Cone extraction, the technique library, the joint multi-objective search, the
`lut_wce` goal with full-design fronts, selection by goal, simulation and SAT checks, reporting, and
Vivado sign-off of the selected netlists.

Cost and power come from Yosys synthesis and are estimates until checked with Vivado.

## Acknowledgement

Benchmarks: AxBench (A. Yazdanbakhsh et al., IEEE Design & Test 2017) and
[EvoApproxLib](https://ehw.fit.vutbr.cz/evoapproxlib/) (V. Mrazek et al., DATE 2017; MIT License).
