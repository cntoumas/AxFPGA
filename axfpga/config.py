"""Central configuration: tool locations, external data paths and run settings."""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _pyosys_dir() -> Path:
    spec = importlib.util.find_spec("pyosys")
    if spec is None or spec.origin is None:
        raise RuntimeError("pyosys is not installed; install AxFPGA with its dependencies (pyosys==0.70)")
    return Path(spec.origin).resolve().parent


def yosys_cmd() -> List[str]:
    """argv prefix that runs the pinned Yosys command line (``-p``, ``-s``, ``-q`` supported)."""
    exe = os.environ.get("AXFPGA_YOSYS")
    if exe:
        return [exe]
    return [sys.executable, "-m", "axfpga.yosys_cli"]


def yosys_share_dir() -> Path:
    """The Yosys ``share`` directory of the pinned version (what ``+/`` refers to in scripts)."""
    return _pyosys_dir() / "share"


def xilinx_cells_sim() -> Path:
    """Simulation models of the Xilinx primitives (LUTn, CARRY4, FDRE, ...) of the pinned Yosys."""
    return yosys_share_dir() / "xilinx" / "cells_sim.v"


def xilinx_sim_lib() -> Path:
    """cells_sim.v for event simulation, with functional block RAM models."""
    from axfpga.bram_sim import patched_cells_sim
    return patched_cells_sim(xilinx_cells_sim())


def yosys_abc() -> Path:
    """The ``yosys-abc`` binary bundled with the pinned Yosys."""
    return _pyosys_dir() / ("yosys-abc.exe" if os.name == "nt" else "yosys-abc")


def axbench_root() -> Path:
    """Root of the AxBench Verilog checkout (contains ``circuits/`` and ``scripts/``)."""
    return Path(os.environ.get("AXFPGA_AXBENCH_ROOT", Path.home() / "Downloads" / "axbench-verilog")).expanduser().resolve()


def vivado_bin() -> str:
    """Vivado executable, used only for validation."""
    return os.environ.get("AXFPGA_VIVADO", "vivado")


PARETO_GOALS = {"lut_wce": ("luts", "wce"), "power_wce": ("power_mw", "wce"), "lut_med": ("luts", "med"),
                "power_med": ("power_mw", "med"), "lut_mred": ("luts", "mred"), "power_mred": ("power_mw", "mred")}
GOALS = ("area", "power", "timing") + tuple(PARETO_GOALS)
PPG_GRANULARITY = ("design", "instance")
PPG_COMP = ("none", "quarter")
PPG_SHAPES = ("diag", "diag+rows")   # Pareto goals: (cost metric, the error metric that gates)
GATE_SITES = ("auto", "on", "off")


def goal_cost(goal: str) -> Optional[str]:
    """Cost metric of a Pareto goal (luts or power_mw); None for area, power and timing."""
    return PARETO_GOALS.get(goal, (None, None))[0]


def goal_error(goal: str) -> Optional[str]:
    """Error metric that gates a Pareto goal; None for area, power and timing (they gate on the annotated metric)."""
    return PARETO_GOALS.get(goal, (None, None))[1]


@dataclass(frozen=True)
class RunConfig:
    """Settings of one run, built once at the entry point and passed down."""
    goal: str = "area"                        # corner of the front that is selected
    algorithm: str = "NSGA2"                  # "random" and "OriginalTS" are the baselines
    budget_fe: int = 1000                     # evaluations of the joint search
    budget_s: float = 1800.0                  # seconds of the joint search
    population: int = 40
    islands: int = 1                          # NSGA-II populations searched side by side, exchanging front points
    lut_budget_fe: int = 200                  # evaluations of the LUT refinement, shared by the refined points
    design_budget_fe: int = 300               # evaluations of each whole-design search (capped by budget_fe)
    lut_points: int = 8                       # front points that are refined
    seed: int = 1
    techniques: Optional[Tuple[str, ...]] = None   # None: every technique
    through_registers: bool = False           # also approximate arithmetic behind internal registers
    jobs: int = 1                             # parallel evaluations
    cone_variants: Tuple[str, ...] = ("raw", "remapped")
    tries: int = 12                           # designs checked on the whole design before the exact one is kept
    formal_timeout_s: int = 120
    prove: bool = True                        # formal proofs of accepted designs; off: simulation checks only
    front_points: int = 0                     # Cone front points synthesized in the full design and reported
    check_bits: int = 24                      # netlist check: every input combination up to this many input bits
    check_samples: int = 1 << 24              # netlist check: seeded random inputs above check_bits; 0 with check_bits 0: off
    gate_sites: str = "auto"                  # gate sites of gate-level arithmetic: "auto" (no word-level cells), "on", "off"
    stack: bool = False                       # joint search: every operator of a site gets its own depth, so they combine
    no_exact_fallback: bool = False           # no design within the limits: keep the least-violating one that saves
    depth_slack: int = 0                      # *_wce gates: logic levels allowed above the exact design's
    ppg_granularity: str = "design"           # ppg_design: one depth for every multiplier, or one per "instance"
    ppg_partial: bool = False                 # per-instance genes count cells in weight order (partial anti-diagonals)
    ppg_comp: str = "none"                    # "quarter": dropped cells may be tied to 1 for a quarter of their weight
    ppg_shapes: str = "diag"                  # "diag+rows": per-instance genes may also drop runs of partial-product rows

    def __post_init__(self) -> None:
        if self.goal not in GOALS:
            raise ValueError(f"goal {self.goal!r}: expected one of {', '.join(GOALS)}")
        for name, ok in (("ppg_granularity", PPG_GRANULARITY), ("ppg_comp", PPG_COMP), ("ppg_shapes", PPG_SHAPES),
                         ("gate_sites", GATE_SITES)):
            if getattr(self, name) not in ok:
                raise ValueError(f"{name} {getattr(self, name)!r}: expected one of {', '.join(ok)}")

    @classmethod
    def from_env(cls, **overrides: Any) -> "RunConfig":
        """Defaults, then AXFPGA_* environment variables, then explicit arguments (None means not given)."""
        env = os.environ
        kw: Dict[str, Any] = {}
        for name, var, conv in (("goal", "AXFPGA_GOAL", str), ("algorithm", "AXFPGA_ALGORITHM", str),
                                ("budget_fe", "AXFPGA_BUDGET_FE", int), ("budget_s", "AXFPGA_BUDGET_S", float),
                                ("seed", "AXFPGA_SEED", int), ("jobs", "AXFPGA_JOBS", int),
                                ("population", "AXFPGA_POPULATION", int), ("islands", "AXFPGA_ISLANDS", int),
                                ("lut_budget_fe", "AXFPGA_LUT_BUDGET_FE", int), ("lut_points", "AXFPGA_LUT_POINTS", int),
                                ("design_budget_fe", "AXFPGA_DESIGN_BUDGET_FE", int),
                                ("tries", "AXFPGA_TRIES", int), ("front_points", "AXFPGA_FRONT_POINTS", int),
                                ("depth_slack", "AXFPGA_DEPTH_SLACK", int),
                                ("check_bits", "AXFPGA_CHECK_BITS", int), ("check_samples", "AXFPGA_CHECK_SAMPLES", int),
                                ("gate_sites", "AXFPGA_GATE_SITES", str),
                                ("ppg_granularity", "AXFPGA_PPG_GRANULARITY", str), ("ppg_comp", "AXFPGA_PPG_COMP", str),
                                ("ppg_shapes", "AXFPGA_PPG_SHAPES", str)):
            if env.get(var, "").strip():
                kw[name] = conv(env[var].strip())
        techs = tuple(t.strip() for t in env.get("AXFPGA_TECHNIQUES", "").split(",") if t.strip())
        if techs:
            kw["techniques"] = techs
        if env.get("AXFPGA_PROVE", "").strip():
            kw["prove"] = env["AXFPGA_PROVE"].strip() not in ("0", "false", "no", "off")
        if env.get("AXFPGA_NO_EXACT_FALLBACK", "").strip():
            kw["no_exact_fallback"] = env["AXFPGA_NO_EXACT_FALLBACK"].strip() not in ("0", "false", "no", "off")
        if env.get("AXFPGA_STACK", "").strip():
            kw["stack"] = env["AXFPGA_STACK"].strip() not in ("0", "false", "no", "off")
        if env.get("AXFPGA_PPG_PARTIAL", "").strip():
            kw["ppg_partial"] = env["AXFPGA_PPG_PARTIAL"].strip() not in ("0", "false", "no", "off")
        if env.get("AXFPGA_THROUGH_REGISTERS", "").strip():
            kw["through_registers"] = env["AXFPGA_THROUGH_REGISTERS"].strip() not in ("0", "false", "no", "off")
        kw.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kw)
