"""Design probe: the error of a candidate Cone, measured on the relaxed wire of the design."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from axfpga.activity_power import run_vector_sim
from axfpga.config import yosys_cmd
from axfpga.quality.formats import NumberFormat
from axfpga.quality.metrics import decoded

logger = logging.getLogger("axfpga.explore")

PROBE_VECTORS = 4096
SHELL_FILE, SPEC_FILE, SIM_SHELL_FILE = "probe_shell.v", "probe.json", "probe_sim_shell.v"
SIM_TIMEOUT_S = 900


def probe_vectors(vectors: List[Dict[str, int]], sequential: bool, n: int = PROBE_VECTORS) -> List[Dict[str, int]]:
    """At most n vectors: a seeded random subset of a combinational stimulus (a prefix of an enumerated table fixes the
    high-order inputs), the first n cycles of a sequential stream."""
    if len(vectors) <= n or sequential:
        return list(vectors[:n])
    return [vectors[i] for i in sorted(random.Random(0).sample(range(len(vectors)), n))]


def write_probe_shell(design_v: Path, top: str, cone_module: str, out: Path) -> Path:
    """The design flattened around the Cone: the Cone stays an instance and its module is left out."""
    text = Path(design_v).read_text(errors="ignore")
    lib = "read_verilog -lib +/xilinx/cells_sim.v; " if any(
        p in text for p in ("LUT1", "LUT2", "LUT3", "LUT4", "LUT5", "LUT6", "CARRY4", "FDRE")) else ""
    cmd = (f"{lib}read_verilog -sv {design_v}; hierarchy -check -top {top}; setattr -unset keep_hierarchy; "
           f"setattr -mod -set keep_hierarchy 1 {cone_module}; proc; flatten; opt_clean; "
           f"delete {cone_module}; write_verilog -noattr {out}")
    res = subprocess.run(yosys_cmd() + ["-q", "-p", cmd], capture_output=True, text=True)
    if res.returncode != 0 or not Path(out).exists():
        raise RuntimeError(f"probe shell of {top} failed: {res.stderr[-800:]}")
    if cone_module not in Path(out).read_text(errors="ignore"):
        raise RuntimeError(f"probe shell of {top} does not instantiate {cone_module}")
    return Path(out)


class DesignProbe:
    """Simulates a candidate Cone inside the design on the stimulus of the design."""

    def __init__(self, shell_v: Path, sim_kw: Dict[str, Any], vectors: List[Dict[str, int]], fmt: NumberFormat,
                 wire: str, skip: int, work_dir: Path, points: Optional[List[Dict[str, Any]]] = None,
                 signals: Optional[List[Dict[str, Any]]] = None):
        self.shell_v, self.fmt, self.wire, self.skip = Path(shell_v), fmt, wire, int(skip)
        self.work = Path(work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.vectors = probe_vectors(list(vectors), sequential=bool(sim_kw.get("clk")))
        self.points, self.signals = list(points or []), list(signals or [])
        self.cost_shell_v = self.shell_v           # the shell synthesized for in-context costs, never an exposed copy
        self._fmts = {p["key"]: NumberFormat.parse(p["format"]) for p in self.points}
        keys = [p["key"] for p in self.points] or [wire]
        outs = [(n, w) for n, w in sim_kw["outputs"] if n in keys]
        if len(outs) != len(keys):
            raise ValueError(f"relaxed wire {wire!r} is not an output of the design")
        self.sim_kw = {k: sim_kw.get(k) for k in ("top", "inputs", "clk", "rst")}
        self.sim_kw.update(outputs=outs, rst_active_low=bool(sim_kw.get("rst_active_low")))
        self.exact: Optional[np.ndarray] = None

    @property
    def describe(self) -> str:
        return f"relaxed wire {self.wire} of the design, {len(self.vectors)} stimulus vectors"

    def simulate(self, cone_v: Path) -> Optional[np.ndarray]:
        """Decoded relaxed-wire values with this Cone in the design; None when it does not simulate."""
        uid = hashlib.sha1(f"{cone_v}{time.time_ns()}{threading.get_ident()}".encode()).hexdigest()[:12]
        try:
            rows = run_vector_sim([self.shell_v, Path(cone_v)], vectors=self.vectors, tag=f"p{uid}", work_dir=self.work,
                                  timeout=SIM_TIMEOUT_S, use_cache=False, **self.sim_kw)["outputs"]
        except Exception as exc:
            logger.debug("probe simulation of %s failed: %s", cone_v, str(exc)[-300:])
            return None
        finally:
            for f in self.work.glob(f"p{uid}*"):
                f.unlink(missing_ok=True)
        if len(rows) != len(self.vectors):
            return None
        if self.points:
            return {k: decoded(f, rows, k, self.skip) for k, f in self._fmts.items()}
        return decoded(self.fmt, rows, self.wire, self.skip)

    def reference(self, exact_cone_v: Path) -> None:
        self.exact = self.simulate(exact_cone_v)
        if self.exact is None:
            raise RuntimeError("the design does not simulate with the exact Cone")

    def errors(self, cone_v: Path) -> Optional[Dict[str, float]]:
        from axfpga.explore.evaluate import error_metrics
        vals = self.simulate(cone_v)
        if vals is None or self.exact is None:
            return None
        if self.points:
            from axfpga.signals import RelaxedSignal, flat_errors
            per = {p["name"]: error_metrics(self.exact[p["key"]], self._fmts[p["key"]].align(self.exact[p["key"]], vals[p["key"]]),
                                            self._fmts[p["key"]].width or 0)
                   for p in self.points}
            return flat_errors(per, [RelaxedSignal(**s) for s in self.signals])
        return error_metrics(self.exact, self.fmt.align(self.exact, vals), self.fmt.width or 0)

    def same(self, a_v: Path, b_v: Path) -> bool:
        """Two Cones give the same relaxed-wire values (a re-mapping must not change the function)."""
        a, b = self.simulate(a_v), self.simulate(b_v)
        if isinstance(a, dict) and isinstance(b, dict):
            return all(np.array_equal(a[k], b[k]) for k in a)
        return a is not None and b is not None and bool(np.array_equal(a, b))

    def save(self, out_dir: Path) -> None:
        """Shell and settings next to the Cone, for searches that run outside the pipeline."""
        out_dir = Path(out_dir)
        if self.cost_shell_v.resolve() != (out_dir / SHELL_FILE).resolve():
            (out_dir / SHELL_FILE).write_text(self.cost_shell_v.read_text())
        if self.shell_v.resolve() != self.cost_shell_v.resolve():
            (out_dir / SIM_SHELL_FILE).write_text(self.shell_v.read_text())
        spec = dict(self.sim_kw, wire=self.wire, skip=self.skip, format=str(self.fmt), vectors=self.vectors,
                    points=self.points, signals=self.signals)
        (out_dir / SPEC_FILE).write_text(json.dumps(spec))

    @classmethod
    def load(cls, src_dir: Path, work_dir: Path) -> Optional["DesignProbe"]:
        src_dir = Path(src_dir)
        if not ((src_dir / SHELL_FILE).exists() and (src_dir / SPEC_FILE).exists()):
            return None
        s = json.loads((src_dir / SPEC_FILE).read_text())
        kw = {"top": s["top"], "inputs": [tuple(p) for p in s["inputs"]], "outputs": [tuple(p) for p in s["outputs"]],
              "clk": s["clk"], "rst": s["rst"], "rst_active_low": s["rst_active_low"]}
        sim_shell = src_dir / SIM_SHELL_FILE if (src_dir / SIM_SHELL_FILE).exists() else src_dir / SHELL_FILE
        probe = cls(sim_shell, kw, s["vectors"], NumberFormat.parse(s["format"]), s["wire"], s["skip"], work_dir,
                    points=s.get("points"), signals=s.get("signals"))
        probe.cost_shell_v = src_dir / SHELL_FILE
        return probe
