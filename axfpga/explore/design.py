"""Design-level evaluation: for techniques that change the whole design (array-multiplier PPG depth, truncation behind"""

from __future__ import annotations

import hashlib
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from axfpga.activity_power import estimate_dynamic_power, run_vector_sim
from axfpga.estimator import FpgaEstimator
from axfpga.acceptance import cost
from axfpga.explore.evaluate import GoalMixin, error_metrics, violations
from axfpga.quality.metrics import decoded
from axfpga.signals import flat_errors

DESIGN_VECTORS = 2048


class DesignEvaluator(GoalMixin):
    def __init__(self, exact_top_v: Path, top: str, work_dir: Path, estimator: FpgaEstimator, limits: Dict[str, float],
                 sim_kw: Dict[str, Any], fmt: Any, wire: str, skip: int, normalize: Callable[[Path, Path], Path],
                 base: Dict[str, Any], n_vectors: int = DESIGN_VECTORS, seed: int = 20261106,
                 vectors: Optional[List[Dict[str, int]]] = None, power_vectors: Optional[List[Dict[str, int]]] = None,
                 points: Optional[List[Dict[str, Any]]] = None, signals: Optional[List[Any]] = None):
        self.points, self.signals = list(points or []), list(signals or [])
        self.work = Path(work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.top, self.estimator, self.fmt, self.wire, self.skip = top, estimator, fmt, wire, skip
        self.limits = {k: v for k, v in limits.items() if v is not None}
        self.search_limits = dict(self.limits)
        self.err_width = int(getattr(fmt, "width", 0) or 0)
        self.normalize = normalize
        self.sim_kw = dict(sim_kw, work_dir=self.work / "sim")
        if vectors:
            # the design's declared input stimulus (its inputs only; the application metric is not used here)
            self.vectors = list(vectors[:n_vectors])
            self.stimulus = "declared stimulus"
        else:
            rnd = random.Random(seed)
            self.vectors = [{n: rnd.getrandbits(w) for n, w in sim_kw["inputs"]} for _ in range(n_vectors)]
            self.stimulus = "random vectors"
        self.base = dict(base, luts=base.get("total_luts"))
        self.power_vectors = power_vectors
        self.base_cost = cost(base)
        self.base_objectives = (float(self.base_cost), 0.0, float(base.get("logic_levels") or 0))
        self.exact_rows = self._sim(exact_top_v, "exact")
        if self.exact_rows is None:
            raise RuntimeError("exact design does not simulate")
        self._memo: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.evals = 0
        self.top_name = top

    def _sim(self, top_v: Path, tag: str) -> Optional[List[Dict[str, int]]]:
        uid = hashlib.sha1(f"{tag}{top_v}{time.time_ns()}{threading.get_ident()}".encode()).hexdigest()[:10]
        try:
            norm = self.normalize(Path(top_v), self.work / f"norm_{uid}.v")
            res = run_vector_sim([norm], vectors=self.vectors, tag=f"d{uid}", **self.sim_kw)
            norm.unlink(missing_ok=True)
            return res["outputs"]
        except Exception:
            return None

    def evaluate(self, cand_v: Path, synth_infeasible: bool = False) -> Dict[str, Any]:
        text = Path(cand_v).read_text(encoding="utf-8", errors="ignore")
        key = hashlib.sha256(text.encode()).hexdigest()
        with self._lock:
            hit = self._memo.get(key)
        if hit is not None:
            return dict(hit, cached=True)
        t0 = time.time()
        rows = self._sim(Path(cand_v), "cand")
        rec: Dict[str, Any] = {"cost": None, "lcs": None, "luts": None, "dsps": None, "carry4": None}
        if rows is None:
            rec.update(ok=False, feasible=False, errors=None, violation=1e6, violations=["does not simulate"])
        else:
            n = min(len(rows), len(self.exact_rows))
            if self.points:
                per = {}
                for p in self.points:
                    e = decoded(p["fmt"], self.exact_rows, p["key"], self.skip, n)
                    a = p["fmt"].align(e, decoded(p["fmt"], rows, p["key"], self.skip, n))
                    per[p["name"]] = error_metrics(e, a, p["fmt"].width or 0)
                errs = flat_errors(per, self.signals)
            else:
                e = decoded(self.fmt, self.exact_rows, self.wire, self.skip, n)
                a = self.fmt.align(e, decoded(self.fmt, rows, self.wire, self.skip, n))
                errs = error_metrics(e, a, getattr(self.fmt, "width", 0) or 0)
            msgs, viol = violations(errs, self.search_limits)
            rec.update(ok=True, feasible=not msgs, errors=errs, violation=viol, violations=msgs)
            if not msgs or synth_infeasible:
                try:
                    want_power = self.metric == "power_mw" and self.power_vectors
                    uid = hashlib.sha1(f"{cand_v}{time.time_ns()}{threading.get_ident()}".encode()).hexdigest()[:10]
                    map_v, map_j = self.work / f"map_{uid}.v", self.work / f"map_{uid}.json"
                    c = self.estimator.evaluate_netlist(Path(cand_v), top_module=self.top,
                                                        dsp_level=self.base.get("dsp_packing") or "full",
                                                        out_mapped_vlog=map_v if want_power else None,
                                                        out_mapped_json=map_j if want_power else None)
                    rec.update(lcs=c["estimated_lcs"], luts=c["total_luts"], dsps=c["dsps"], carry4=c["carry4"],
                               ffs=c.get("ffs", 0), cost=cost(c), depth=c.get("logic_levels"), power_mw=None)
                    if want_power:
                        rec["power_mw"] = self._power(map_v, map_j, uid)
                    self.gate(rec)
                except Exception as exc:
                    rec.update(ok=False, feasible=False, violations=[f"synthesis failed: {exc}"[:200]], violation=1e6)
        rec["key"] = key
        rec["eval_s"] = round(time.time() - t0, 3)
        with self._lock:
            self._memo[key] = rec
            self.evals += 1
        return dict(rec, cached=False)

    def _power(self, map_v: Path, map_j: Path, uid: str) -> Optional[float]:
        """Activity power of a mapped design on the report's power vectors; None when the simulation fails."""
        try:
            kw = dict(self.sim_kw, outputs=[o for o in self.sim_kw["outputs"] if not o[0].startswith("axm_")])
            ps = run_vector_sim([map_v], vectors=self.power_vectors, vcd=True, tag=f"p{uid}", **kw)
            return estimate_dynamic_power(map_j, self.top, ps["vcd"], ps["cycles"])["dynamic_power_mw"]
        except Exception:
            return None
        finally:
            for f in list(self.work.glob(f"*{uid}*")) + list(Path(self.sim_kw["work_dir"]).glob(f"*{uid}*")):
                f.unlink(missing_ok=True)

    def objectives(self, rec: Dict[str, Any]) -> Tuple[float, float, float]:
        if self.metric:
            return self.wce_objectives(rec)
        return float(rec["cost"]), 0.0, 0.0

    def fitness(self, rec: Dict[str, Any]) -> float:
        if self.metric:
            return self.wce_fitness(rec)
        if rec.get("feasible") and rec.get("cost") is not None:
            return float(rec["cost"])
        return float(self.base_cost) * (2.0 + min(rec.get("violation", 1e6), 1e3))
