"""Search runner: NSGA-II over (cost, power, depth) and PMOTS over (power, LUT, CARRY4, FF, DSP) under the error limits,
with single-objective baselines."""

from __future__ import annotations

import json
import logging
import math
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from axfpga.explore.techniques import COMP_SET, Technique, genome_key

logger = logging.getLogger("axfpga.explore")

DEFAULT_ALGORITHM = "NSGA2"
ALGORITHMS = ("NSGA2", "PMOTS", "random", "OriginalTS", "greedy", "GNSGA2", "EliteSingleGA", "OriginalSA", "JADE", "OriginalACOR")
BUDGET_FE = 1000
BUDGET_S = 1800
POPULATION = 40                      # NSGA-II population
EARLY_STOP = 30
POP_SIZE = 12                        # population / neighbourhood of the mealpy baselines
STALE_GENERATIONS = 5                # NSGA-II stops after this many generations without a new point
MIGRATE_EVERY = 3                    # island NSGA-II: generations between migrations
MUTATION = float(os.environ.get("AXFPGA_MUTATION", "").strip() or 0)   # per-gene mutation probability (0: pymoo default)
NO_ENUM = os.environ.get("AXFPGA_NO_ENUM", "").strip() == "1"   # run the search algorithm even where the space fits the budget
MIGRANTS = 4                         # front points each island sends to the next one
SWEEP_LIMIT = int(os.environ.get("AXFPGA_SWEEP_LIMIT", "").strip() or 96)   # one-site genomes tried before the search
MERGE = os.environ.get("AXFPGA_MERGE", "1").strip().lower() not in ("0", "false", "no", "off")
WATCHDOG_GRACE_S = 120
PMOTS_WALKERS = 4                    # cooperating tabu walkers sharing one Pareto archive
PMOTS_NEIGHBOURS = 8                 # neighbours sampled per walker and iteration
PMOTS_TENURE = 7                     # iterations a moved site stays tabu
PMOTS_ARCHIVE = 100                  # archive cap, pruned by crowding distance
PMOTS_STALL = 5                      # iterations without an archive entry before a walker restarts
MO_OBJECTIVES = ("power_mw", "luts", "carry4", "ffs", "dsps")


class _Abort(Exception):
    """Raised inside the objective once the watchdog has abandoned a search."""


def _model(name: str, epochs: int):
    from mealpy.evolutionary_based import DE, GA
    from mealpy.math_based import TS
    from mealpy.physics_based import SA
    from mealpy.swarm_based import ACOR
    if name == "EliteSingleGA":
        return GA.EliteSingleGA(epoch=epochs, pop_size=POP_SIZE, pc=0.9, pm=0.1)
    if name == "OriginalSA":
        # step_size and perturbation_scale are absolute: mealpy's defaults (0.1, 0.05) never move an integer gene
        return SA.OriginalSA(epoch=epochs, pop_size=2, step_size=1.0)
    if name == "OriginalTS":
        return TS.OriginalTS(epoch=epochs, neighbour_size=POP_SIZE, perturbation_scale=1.0)
    if name == "JADE":
        return DE.JADE(epoch=epochs, pop_size=POP_SIZE)
    if name == "OriginalACOR":
        return ACOR.OriginalACOR(epoch=epochs, pop_size=POP_SIZE, sample_count=POP_SIZE)
    if name in EVOLUTIONARY:
        import importlib
        mod = importlib.import_module(f"mealpy.evolutionary_based.{EVOLUTIONARY[name][0]}")
        cls = getattr(mod, EVOLUTIONARY[name][1])
        return cls(epoch=epochs, pop_size=POP_SIZE, **EVOLUTIONARY[name][2])
    raise ValueError(f"unknown algorithm {name!r}")


EVOLUTIONARY = {
    "BaseGA": ("GA", "BaseGA", {"pc": 0.9, "pm": 0.1}),
    "SingleGA": ("GA", "SingleGA", {"pc": 0.9, "pm": 0.1}),
    "MultiGA": ("GA", "MultiGA", {"pc": 0.9, "pm": 0.1}),
    "EliteMultiGA": ("GA", "EliteMultiGA", {"pc": 0.9, "pm": 0.1}),
    "OriginalMA": ("MA", "OriginalMA", {"max_local_gens": 2}),
    "OriginalES": ("ES", "OriginalES", {}),
    "CMA_ES": ("ES", "CMA_ES", {}),
    "OriginalEP": ("EP", "OriginalEP", {}),
    "OriginalCRO": ("CRO", "OriginalCRO", {}),
    "OriginalSHADE": ("SHADE", "OriginalSHADE", {}),
    "L_SHADE": ("SHADE", "L_SHADE", {}),
    "SADE": ("DE", "SADE", {}),
}


def pareto(points: Sequence[Tuple[Any, ...]]) -> List[Tuple[Any, ...]]:
    """Non-dominated points among (*objectives, tag) tuples, all objectives minimized, sorted by the objectives."""
    front: List[Tuple[Any, ...]] = []
    for p in sorted(points, key=lambda p: tuple(p[:-1])):
        o = p[:-1]
        if not any(all(x <= y for x, y in zip(q[:-1], o)) for q in front):
            front.append(p)
    return front


def _slices(pts: List[Tuple[float, ...]]) -> float:
    """Volume dominated by normalized points inside the unit box (reference point at 1)."""
    if not pts:
        return 0.0
    if len(pts[0]) == 1:
        return 1.0 - min(p[0] for p in pts)
    pts = sorted(pts, key=lambda p: p[-1])
    hv = 0.0
    for i, p in enumerate(pts):
        upper = pts[i + 1][-1] if i + 1 < len(pts) else 1.0
        if upper > p[-1]:
            hv += (upper - p[-1]) * _slices([q[:-1] for q in pts[:i + 1]])
    return hv


def hypervolume(front: Sequence[Tuple[Any, ...]], *ref: float) -> float:
    """Volume dominated by (*objectives, tag) points inside [0, ref], normalized to 1."""
    if not ref or any(r <= 0 for r in ref):
        return 0.0
    pts = [tuple(min(max(float(x), 0.0), r) / r for x, r in zip(p[:-1], ref)) for p in front
           if all(x <= r for x, r in zip(p[:-1], ref))]
    return _slices(pts)


SLIM_KEYS = ("n", "technique", "genome", "describe", "path", "cost", "power_mw", "depth", "objectives", "mo_objectives",
             "luts", "ffs", "dsps", "carry4", "errors", "feasible")


def front_of(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Non-dominated rows among the feasible, synthesized ones."""
    pts = [(*r["objectives"], r) for r in rows if r.get("objectives") is not None]
    return [p[-1] for p in pareto(pts)]


def front_hypervolume(front: Sequence[Dict[str, Any]], reference: Sequence[float], key: str = "objectives") -> float:
    """Hypervolume of a front against the exact design; objectives the reference lacks (zero) are left out."""
    dims = [i for i, r in enumerate(reference) if r > 0]
    pts = [tuple(r[key][i] for i in dims) + (None,) for r in front]
    return hypervolume(pts, *[reference[i] for i in dims])


SWEEP_OVERRUN = float(os.environ.get("AXFPGA_SWEEP_OVERRUN", "2.0"))   # sweep stops at this multiple of budget_s


class Exploration:
    """One technique explored with one algorithm against one evaluator."""

    def __init__(self, tech: Technique, evaluator: Any, work_dir: Path, algorithm: str = DEFAULT_ALGORITHM,
                 budget_fe: int = BUDGET_FE, budget_s: float = BUDGET_S, seed: int = 1, jobs: int = 4,
                 primary: str = "wce", sweep: bool = True, warm: Optional[List[Dict[str, Any]]] = None,
                 population: int = POPULATION, islands: int = 1):
        self.tech, self.ev, self.work = tech, evaluator, Path(work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.algorithm, self.budget_fe, self.budget_s, self.seed, self.jobs = algorithm, budget_fe, budget_s, seed, jobs
        self.population = max(4, min(int(population), max(4, budget_fe // 3)))
        self.islands = max(1, int(islands))
        self.history: List[float] = []
        self.primary, self.do_sweep, self.warm = primary, sweep, warm or []
        self.archive: List[Dict[str, Any]] = []
        self._memo: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._n = 0
        self.calls = 0
        self.t0 = 0.0
        self.best_trace: List[Tuple[int, float]] = []
        self._abort = False
        self.stalled = False

    # -------------------------------------------------------------- evaluation of one genome
    def evaluate(self, genome: Dict[str, Any], phase: str = "search") -> Dict[str, Any]:
        genome = self.tech.canonical(genome)
        key = genome_key(genome)
        over = (time.time() - self.t0) / max(self.budget_s, 1e-9) if self.t0 else 0.0
        if self.t0 and key not in self._memo and ((phase == "search" and over > 1.0) or (phase == "sweep" and over > SWEEP_OVERRUN)):
            # the sweep may overrun the budget (its points feed the merge step), but not without bound: on a design
            # whose every evaluation takes most of an hour it would otherwise run for days
            # time is up inside a generation: the rest of its offspring stay unevaluated
            return {"n": None, "objectives": None, "mo_objectives": None, "feasible": False, "violation": 1e6,
                    "fitness": float("inf"), "cost": None, "skipped": True}
        with self._lock:
            self.calls += 1
            if key in self._memo:
                return self._memo[key]
            self._n += 1
            n = self._n
        name = f"g{n:05d}"
        try:
            paths = self.tech.materialize({name: genome}, self.work / "cand")
            if name not in paths:
                raise RuntimeError("not materialized")
            rec = self.ev.evaluate(paths[name])
        except Exception as exc:
            rec = {"ok": False, "feasible": False, "errors": None, "violation": 1e6, "violations": [str(exc)[:200]],
                   "cost": None, "luts": None, "ffs": None, "dsps": None, "carry4": None, "key": None}
            paths = {}
        feasible = bool(rec.get("feasible")) and rec.get("cost") is not None
        row = {"n": n, "phase": phase, "technique": self.tech.name, "genome": genome,
               "describe": self.tech.describe(genome), "path": str(paths.get(name, "")),
               "feasible": bool(rec.get("feasible")), "cost": rec.get("cost"), "power_mw": rec.get("power_mw"),
               "depth": rec.get("depth"), "objectives": list(self._objectives(rec)) if feasible else None,
               "mo_objectives": list(self._mo_objectives(rec)) if feasible else None,
               "luts": rec.get("luts"), "ffs": rec.get("ffs"), "dsps": rec.get("dsps"),
               "carry4": rec.get("carry4"),
               "errors": rec.get("errors"), "violation": rec.get("violation"), "violations": rec.get("violations"),
               "fitness": self.ev.fitness(rec), "eval_s": rec.get("eval_s"), "err_s": rec.get("err_s"), "synth_s": rec.get("synth_s"),
               "power_s": rec.get("power_s"), "t": round(time.time() - self.t0, 2)}
        with self._lock:
            self._memo[key] = row
            self.archive.append(row)
            best = min((r["fitness"] for r in self.archive), default=row["fitness"])
            self.best_trace.append((len(self.archive), best))
        return row

    def _objectives(self, rec: Dict[str, Any]) -> Tuple[float, ...]:
        """(cost, power, depth) of a synthesized point; evaluators without power and depth report the cost alone."""
        f = getattr(self.ev, "objectives", None)
        return tuple(f(rec)) if f else (float(rec["cost"]), 0.0, 0.0)

    def _reference(self) -> Tuple[float, ...]:
        """Objectives of the exact design: the reference point of the hypervolume."""
        return tuple(getattr(self.ev, "base_objectives", None) or (float(self.ev.base_cost), 0.0, 0.0))

    def _mo_objectives(self, rec: Dict[str, Any]) -> Tuple[float, ...]:
        """(power, LUT, CARRY4, FF, DSP) of a synthesized point; a missing power estimate counts as the exact design's."""
        base = getattr(self.ev, "base", None) or {}
        power = rec.get("power_mw")
        if power is None:
            power = base.get("power_mw") or 0.0
        luts = rec.get("luts", rec.get("total_luts"))
        if luts is None:
            luts = rec.get("cost") or 0.0
        return (float(power), float(luts), float(rec.get("carry4") or 0), float(rec.get("ffs") or 0),
                float(rec.get("dsps") or 0))

    def _mo_reference(self) -> Tuple[float, ...]:
        """(power, LUT, CARRY4, FF, DSP) of the exact design."""
        base = getattr(self.ev, "base", None)
        if not isinstance(base, dict):
            return (0.0, float(self.ev.base_cost), 0.0, 0.0, 0.0)
        return self._mo_objectives(base)

    def _sparse(self, rnd: random.Random) -> Dict[str, Any]:
        """A random genome near the exact design: each site active with probability ~2/dims, mostly light depths."""
        genes = self.tech.genes
        p = min(0.5, 2.0 / max(1, len(genes)))
        ks, cs, os_ = [], [], []
        for g in genes:
            ops = self.tech.ops_of(g)
            o = rnd.randrange(len(ops))
            mk = ops[o][1]
            k = 0
            if rnd.random() < p:
                k = rnd.randint(1, max(1, mk // 3)) if rnd.random() < 0.7 else rnd.randint(1, mk)
            ks.append(k)
            os_.append(o)
            if g.get("comp"):
                cs.append(rnd.choice(COMP_SET))
        return self.tech.vector_to_genome(ks, cs, os_)

    def _out_of_budget(self) -> bool:
        return self.calls >= self.budget_fe or (time.time() - self.t0) > self.budget_s

    def _parallel(self, genomes: List[Dict[str, Any]], phase: str) -> List[Dict[str, Any]]:
        genomes = [self.tech.canonical(g) for g in genomes]
        if self.jobs > 1 and len(genomes) > 1:
            first: Dict[str, Dict[str, Any]] = {}          # a genome twice in one batch is evaluated once
            for g in genomes:
                first.setdefault(genome_key(g), g)
            with ThreadPoolExecutor(max_workers=self.jobs) as pool:
                futs = {k: pool.submit(self.evaluate, g, phase) for k, g in first.items()}
                done = {k: f.result() for k, f in futs.items()}
            with self._lock:
                self.calls += len(genomes) - len(first)
            return [done[genome_key(g)] for g in genomes]
        return [self.evaluate(g, phase) for g in genomes]

    # -------------------------------------------------------------- strategies
    def _exhaustive(self) -> None:
        self._parallel(list(self.tech.all_genomes()), "exhaustive")

    def _bisect(self) -> None:
        """Deepest feasible depth by bisection (error grows with depth), plus its two shallower neighbours."""
        lo, hi = 0, self.tech.size()          # lo feasible (0 = exact), hi + 1 unknown
        while lo < hi and not self._out_of_budget():
            mid = (lo + hi + 1) // 2
            r = self.evaluate({"k": mid}, "bisect")
            if r["feasible"]:
                lo = mid
            else:
                hi = mid - 1
        extra = [{"k": k} for k in (lo - 1, lo - 2) if k >= 1]
        self._parallel(extra, "bisect")

    def _random(self) -> None:
        rnd = random.Random(self.seed)
        while not self._out_of_budget():
            batch = []
            for _ in range(max(1, self.jobs)):
                batch.append(self._sparse(rnd))
            self._parallel(batch, "random")

    def _merge(self) -> None:
        """Knapsack-style composition of the one-site sweep: each site's best feasible setting, most LUTs saved
        first, added to the running genome while the composition stays feasible. A batch of `jobs` additions is
        tried in parallel; the feasible ones are joined and kept if the join is feasible, else only the best one."""
        base = float(self.ev.base_cost)
        best: Dict[str, Dict[str, Any]] = {}
        for r in self.archive:
            if r["phase"] != "sweep" or not r["feasible"] or r["cost"] is None or len(r["genome"]) != 1:
                continue
            (site, g), = r["genome"].items()
            saved = base - float(r["cost"])
            if saved > 0 and (site not in best or saved > best[site]["saved"]):
                best[site] = {"g": g, "saved": saved, "fitness": r["fitness"]}
        order = sorted(best, key=lambda s: (-best[s]["saved"], s))
        if not order:
            return
        cur: Dict[str, Any] = {order[0]: best[order[0]]["g"]}
        cur_fit = best[order[0]]["fitness"]
        i = 1
        while i < len(order) and not self._out_of_budget():
            batch = order[i:i + max(1, self.jobs)]
            i += len(batch)
            rows = self._parallel([dict(cur, **{s: best[s]["g"]}) for s in batch], "merge")
            ok = [r for r in rows if r["feasible"] and r["cost"] is not None and r["fitness"] <= cur_fit]
            if not ok:
                continue
            if len(ok) > 1:
                joined = dict(cur)
                for r in ok:
                    joined.update(r["genome"])
                j = self._parallel([joined], "merge")[0]
                if j["feasible"] and j["cost"] is not None and j["fitness"] <= min(r["fitness"] for r in ok):
                    cur, cur_fit = j["genome"], j["fitness"]
                    continue
            top = min(ok, key=lambda r: (r["fitness"], r["n"]))
            cur, cur_fit = top["genome"], top["fitness"]

    def _greedy(self, start: Optional[Dict[str, Any]] = None, start_fit: Optional[float] = None) -> None:
        """Steepest descent on the fitness: one site one step deeper (or switched on at depth 1) per move."""
        cur: Dict[str, Any] = dict(start or {})
        cur_fit = float(self.ev.base_cost) if start_fit is None else float(start_fit)
        while not self._out_of_budget():
            nbrs = []
            for gene in self.tech.genes:
                g0 = cur.get(gene["site"])
                for op, mk in self.tech.ops_of(gene):
                    if g0 and op != g0.get("op", op):
                        continue
                    k = (g0["k"] if g0 else 0) + 1
                    if k > mk:
                        continue
                    for c in (COMP_SET if self.tech.takes_comp(gene, op) else ("zero",)):
                        if g0 and c != g0.get("comp", "zero"):
                            continue
                        g = {s: dict(v) for s, v in cur.items()}
                        g[gene["site"]] = {"op": op, "k": k, "comp": c}
                        nbrs.append(g)
            if not nbrs:
                break
            rows = self._parallel(nbrs[: max(1, self.budget_fe - self.calls)], "greedy")
            best = min((r for r in rows if r["feasible"] and r["cost"] is not None), key=lambda r: (r["fitness"], r["n"]),
                       default=None)
            if best is None or best["fitness"] > cur_fit:
                break
            cur, cur_fit = best["genome"], best["fitness"]

    def _nsga2(self) -> None:
        """NSGA-II (rank and crowding survival, binary tournament) on mixed variables: operator, depth, correction."""
        from pymoo.algorithms.moo.nsga2 import binary_tournament
        from pymoo.core.evaluator import Evaluator
        from pymoo.core.mixed import MixedVariableDuplicateElimination, MixedVariableGA, MixedVariableMating
        from pymoo.core.population import Population
        from pymoo.core.problem import Problem
        from pymoo.core.termination import NoTermination
        from pymoo.core.variable import Choice, Integer
        from pymoo.operators.mutation.pm import PM
        from pymoo.operators.mutation.rm import ChoiceRandomMutation
        from pymoo.operators.repair.rounding import RoundingRepair
        from pymoo.operators.selection.tournament import TournamentSelection
        from pymoo.operators.survival.rank_and_crowding import RankAndCrowding
        from pymoo.problems.static import StaticProblem

        tech = self.tech
        variables: Dict[str, Any] = {}
        for i, g in enumerate(tech.genes):
            variables[f"k{i}"] = Integer(bounds=(0, int(g["max_k"])))
            if g.get("comp"):
                variables[f"c{i}"] = Choice(options=list(COMP_SET))
            if len(tech.ops_of(g)) > 1:
                variables[f"o{i}"] = Choice(options=list(range(len(tech.ops_of(g)))))

        def decode(x: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for i, g in enumerate(tech.genes):
                v = tech.gene_value(g, int(x[f"k{i}"]), str(x.get(f"c{i}", "zero")), int(x.get(f"o{i}", 0)))
                if v is not None:
                    out[g["site"]] = v
            return out

        def encode(genome: Dict[str, Any]) -> Dict[str, Any]:
            x: Dict[str, Any] = {}
            for i, g in enumerate(tech.genes):
                v = genome.get(g["site"]) or {}
                ops = [op for op, _ in tech.ops_of(g)]
                x[f"k{i}"] = int(v.get("k", 0))
                if g.get("comp"):
                    x[f"c{i}"] = v.get("comp", "zero")
                if len(ops) > 1:
                    x[f"o{i}"] = ops.index(v["op"]) if v.get("op") in ops else 0
            return x

        pop_size = self.population
        problem = Problem(vars=variables, n_obj=len(self._reference()), n_ieq_constr=1)
        worst = [2.0 * r if r > 0 else 1.0 for r in self._reference()]
        dedup = MixedVariableDuplicateElimination()
        algos = []
        # islands: populations with their own seeds; island 0 starts from the exact design and the warm points
        for i in range(self.islands):
            rnd = random.Random(self.seed + 1000 * i)
            start = ([{}] + list(self.warm[: pop_size // 2])) if i == 0 else []
            seeds, seen = [], set()
            for g in start + [self._sparse(rnd) for _ in range(8 * pop_size)]:
                key = genome_key(g)
                if key not in seen and len(seeds) < pop_size:
                    seen.add(key)
                    seeds.append(g)
            mutation = None
            if MUTATION > 0:
                mutation = {Integer: PM(vtype=float, repair=RoundingRepair(), prob=1.0, prob_var=MUTATION),
                            Choice: ChoiceRandomMutation(prob=1.0, prob_var=MUTATION)}
            algorithm = MixedVariableGA(
                pop_size=pop_size, n_offsprings=pop_size, sampling=Population.new("X", [encode(g) for g in seeds]),
                mating=MixedVariableMating(selection=TournamentSelection(func_comp=binary_tournament),
                                           mutation=mutation, eliminate_duplicates=dedup),
                survival=RankAndCrowding(), eliminate_duplicates=dedup, advance_after_initial_infill=True)
            algorithm.tournament_type = "comp_by_dom_and_crowding"      # what NSGA2 sets for its binary tournament
            algorithm.setup(problem, termination=NoTermination(), seed=self.seed + 1000 * i, verbose=False)
            algos.append(algorithm)
        mig_rnd = random.Random(self.seed)

        def migrants(src: Any, dst: Any) -> Optional[Any]:
            """Up to MIGRANTS non-dominated points of island src that island dst does not hold."""
            have = {genome_key(decode(x)) for x in dst.pop.get("X")}
            pts = [ind for ind in (src.opt if src.opt is not None else []) if genome_key(decode(ind.X)) not in have]
            if not pts:
                return None
            pick = mig_rnd.sample(pts, min(MIGRANTS, len(pts)))
            mp = Population.new("X", [ind.X for ind in pick])
            Evaluator().eval(StaticProblem(problem, F=np.array([ind.F for ind in pick]),
                                           G=np.array([ind.G for ind in pick])), mp)
            return mp

        stale, gen = 0, 0
        while not self._out_of_budget() and stale < STALE_GENERATIONS:
            pops = [a.ask() for a in algos]
            if all(p is None or len(p) == 0 for p in pops):
                break
            before = len(self.archive)
            # every island's offspring in one parallel batch
            rows = self._parallel([decode(x) for p in pops if p is not None for x in p.get("X")], "search")
            gen += 1
            migrate = self.islands > 1 and gen % MIGRATE_EVERY == 0
            arrivals = [migrants(algos[i - 1], algos[i]) if migrate else None for i in range(self.islands)]
            k = 0
            for algorithm, pop, extra in zip(algos, pops, arrivals):
                if pop is None or len(pop) == 0:
                    continue
                part, k = rows[k:k + len(pop)], k + len(pop)
                F = np.array([r["objectives"] if r["objectives"] is not None else worst for r in part], dtype=float)
                G = np.array([[0.0 if r["objectives"] is not None else max(float(r["violation"] or 0.0), 1e-9)] for r in part])
                Evaluator().eval(StaticProblem(problem, F=F, G=G), pop)
                algorithm.tell(infills=pop if extra is None else Population.merge(pop, extra))
            stale = stale + 1 if len(self.archive) == before else 0
            feas = [r["fitness"] for r in self.archive if r["objectives"] is not None]
            self.history.append(min(feas) if feas else float("inf"))

    def _pmots(self) -> None:
        """Parallel multi-objective tabu search over (power, LUT, CARRY4, FF, DSP).

        PMOTS_WALKERS walkers share one Pareto archive; each keeps its own tabu list on the sites it moved. Every
        iteration each walker samples one-site neighbours (depth +/-1, site on/off, operator, correction) and all
        unseen neighbours are evaluated as one parallel batch. A walker moves to its best admissible feasible
        neighbour, even a worse one; a tabu move is admissible when it entered the archive (aspiration). A walker
        without an archive entry for PMOTS_STALL iterations restarts from the least crowded archive point.
        """
        tech, genes = self.tech, self.tech.genes
        if not genes:
            return
        rnd = random.Random(self.seed)
        ref = self._mo_reference()
        span = [r if r > 0 else 1.0 for r in ref]
        active = [m for m, r in enumerate(ref) if r > 0] or [1]
        archive: List[Dict[str, Any]] = []
        self.mo_archive = archive

        def dom(a: Sequence[float], b: Sequence[float]) -> bool:
            return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))

        def crowding(rows: List[Dict[str, Any]]) -> List[float]:
            n = len(rows)
            if n <= 2:
                return [math.inf] * n
            d = [0.0] * n
            for m in active:
                order = sorted(range(n), key=lambda i: (rows[i]["mo_objectives"][m], genome_key(rows[i]["genome"])))
                lo, hi = rows[order[0]]["mo_objectives"][m], rows[order[-1]]["mo_objectives"][m]
                d[order[0]] = d[order[-1]] = math.inf
                if hi == lo:
                    continue
                for j in range(1, n - 1):
                    d[order[j]] += (rows[order[j + 1]]["mo_objectives"][m] - rows[order[j - 1]]["mo_objectives"][m]) / (hi - lo)
            return d

        def add(row: Dict[str, Any]) -> bool:
            o = row.get("mo_objectives")
            if o is None or any(all(x <= y for x, y in zip(q["mo_objectives"], o)) for q in archive):
                return False
            archive[:] = [q for q in archive if not dom(o, q["mo_objectives"])]
            archive.append(row)
            while len(archive) > PMOTS_ARCHIVE:
                cd = crowding(archive)
                archive.pop(min(range(len(archive)), key=lambda i: (cd[i], genome_key(archive[i]["genome"]))))
            return any(q is row for q in archive)

        def known(g: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            with self._lock:
                return self._memo.get(genome_key(g))

        def neighbours(cur: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
            out: List[Tuple[str, Dict[str, Any]]] = []
            seen = {genome_key(cur)}
            for _ in range(20 * PMOTS_NEIGHBOURS):
                if len(out) >= PMOTS_NEIGHBOURS:
                    break
                gene = rnd.choice(genes)
                sid, ops = gene["site"], tech.ops_of(gene)
                v = cur.get(sid)
                g = {s: dict(x) for s, x in cur.items()}
                if not v:
                    op, _ = rnd.choice(ops)
                    g[sid] = {"op": op, "k": 1, "comp": rnd.choice(COMP_SET) if tech.takes_comp(gene, op) else "zero"}
                else:
                    mk = dict(ops).get(v.get("op"), gene["max_k"])
                    moves = ["down"] + (["up"] if v["k"] < mk else []) + (["op"] if len(ops) > 1 else []) \
                        + (["comp"] if tech.takes_comp(gene, v.get("op")) else [])
                    m = rnd.choice(moves)
                    if m == "up":
                        g[sid]["k"] = v["k"] + 1
                    elif m == "down":
                        if v["k"] <= 1:
                            del g[sid]
                        else:
                            g[sid]["k"] = v["k"] - 1
                    elif m == "op":
                        op2, mk2 = rnd.choice([o for o in ops if o[0] != v.get("op")])
                        g[sid] = {"op": op2, "k": min(v["k"], mk2),
                                  "comp": v.get("comp", "zero") if tech.takes_comp(gene, op2) else "zero"}
                    else:
                        g[sid]["comp"] = COMP_SET[1 - COMP_SET.index(v.get("comp", "zero"))]
                key = genome_key(g)
                if key not in seen:
                    seen.add(key)
                    out.append((sid, g))
            return out

        def weights(i: int) -> List[float]:
            # walker 0 weighs the objectives evenly, the others lean on one objective each: ties spread over the front
            w = [0.0] * len(ref)
            for m in active:
                w[m] = 1.0 / len(active)
            if i > 0 and len(active) > 1:
                lean = active[(i - 1) % len(active)]
                w = [0.5 * x for x in w]
                w[lean] += 0.5
            return w

        def best_feasible() -> float:
            feas = [r["fitness"] for r in self.archive if r["objectives"] is not None]
            return min(feas) if feas else float("inf")

        starts, keys = [], set()
        for g in [{}] + list(self.warm[:PMOTS_WALKERS]) + [self._sparse(rnd) for _ in range(8 * PMOTS_WALKERS)]:
            k = genome_key(g)
            if k not in keys and len(starts) < 2 * PMOTS_WALKERS:
                keys.add(k)
                starts.append(g)
        rows = self._parallel(starts, "search")
        for r in rows:
            add(r)
        cd = crowding(archive)
        pool = [archive[i] for i in sorted(range(len(archive)), key=lambda i: (-cd[i], genome_key(archive[i]["genome"])))]
        walkers = [{"cur": pool[i % len(pool)] if pool else rows[0], "tabu": {}, "stall": 0, "w": weights(i)}
                   for i in range(PMOTS_WALKERS)]
        self.history.append(best_feasible())

        it = stale = 0
        while not self._out_of_budget() and stale < EARLY_STOP:
            it += 1
            plans = [neighbours(wk["cur"]["genome"]) for wk in walkers]
            todo, tkeys = [], set()
            for j in range(PMOTS_NEIGHBOURS):          # round robin: a trimmed batch still serves every walker
                for nb in plans:
                    if j < len(nb):
                        g = nb[j][1]
                        k = genome_key(g)
                        if k not in tkeys and known(g) is None:
                            tkeys.add(k)
                            todo.append(g)
            room = self.budget_fe - self.calls
            elapsed = time.time() - self.t0
            if self._n and elapsed > 0:
                room = min(room, int((self.budget_s - elapsed) / (elapsed / self._n)) + self.jobs)
            added = set()
            for r in self._parallel(todo[:max(1, room)], "search") if todo else []:
                if add(r):
                    added.add(genome_key(r["genome"]))
            added = {k for k in added if any(genome_key(q["genome"]) == k for q in archive)}
            occupied = set()
            for wk, nb in zip(walkers, plans):
                cands = [(sid, known(g)) for sid, g in nb]
                feas = [(sid, r) for sid, r in cands if r is not None and r.get("mo_objectives") is not None]
                adm = [(sid, r) for sid, r in feas
                       if wk["tabu"].get(sid, 0) <= it or genome_key(r["genome"]) in added] or feas

                def rank(c: Tuple[str, Dict[str, Any]]) -> Tuple[Any, ...]:
                    o = c[1]["mo_objectives"]
                    k = genome_key(c[1]["genome"])
                    return (0 if k in added else 1, sum(1 for q in archive if dom(q["mo_objectives"], o)),
                            sum(w * x / s for w, x, s in zip(wk["w"], o, span)), k)

                if adm:
                    sid, row = min(adm, key=rank)
                    wk["cur"] = row
                    wk["tabu"][sid] = it + PMOTS_TENURE
                wk["stall"] = 0 if any(genome_key(g) in added for _, g in nb) else wk["stall"] + 1
                if wk["stall"] >= PMOTS_STALL:
                    cd = crowding(archive)
                    order = sorted(range(len(archive)), key=lambda i: (-cd[i], genome_key(archive[i]["genome"])))
                    free = [archive[i] for i in order if genome_key(archive[i]["genome"]) not in occupied]
                    if free:
                        wk["cur"] = free[0]
                    wk["tabu"], wk["stall"] = {}, 0
                occupied.add(genome_key(wk["cur"]["genome"]))
            stale = 0 if added else stale + 1
            self.history.append(best_feasible())

    def _mealpy(self) -> None:
        try:
            from mealpy import CategoricalVar, IntegerVar, Problem
        except ImportError as exc:
            raise ImportError(f"algorithm {self.algorithm!r} needs mealpy: pip install mealpy (it caps numpy at 1.26)") from exc

        tech, ev = self.tech, self
        ub = [g["max_k"] for g in tech.genes]
        n_comp = sum(1 for g in tech.genes if g.get("comp"))
        n_ops = [len(tech.ops_of(g)) for g in tech.genes]
        multi = any(n > 1 for n in n_ops)
        bounds = [IntegerVar(lb=[0] * len(ub), ub=ub, name="k")]
        if n_comp:
            bounds.append(CategoricalVar(valid_sets=[COMP_SET] * n_comp, name="c"))
        if multi:
            bounds.append(IntegerVar(lb=[0] * len(ub), ub=[n - 1 for n in n_ops], name="o"))

        class P(Problem):
            def __init__(self):
                super().__init__(bounds, minmax="min", log_to=None)

            def obj_func(self, x):
                if ev._abort or (time.time() - ev.t0) > ev.budget_s + WATCHDOG_GRACE_S:
                    raise _Abort()
                d = self.decode_solution(x)
                g = tech.vector_to_genome([int(v) for v in np.atleast_1d(d["k"])], list(d["c"]) if n_comp else None,
                                          [int(v) for v in np.atleast_1d(d["o"])] if multi else None)
                return ev.evaluate(g, "search")["fitness"]

        prob = P()
        epochs = max(2, self.budget_fe)
        model = _model(self.algorithm, epochs)
        term = {"max_fe": self.budget_fe, "max_time": self.budget_s, "max_early_stop": EARLY_STOP}
        def encode(g: Dict[str, Any]) -> np.ndarray:
            ks = [int(g.get(gene["site"], {}).get("k", 0)) for gene in tech.genes]
            cs = [g.get(gene["site"], {}).get("comp", "zero") for gene in tech.genes if gene.get("comp")]
            vec = list(prob.bounds[0].encode(ks))
            if n_comp:
                vec += list(prob.bounds[1].encode(cs))
            if multi:
                names = [[op for op, _ in tech.ops_of(gene)] for gene in tech.genes]
                picked = [g.get(gene["site"], {}).get("op") for gene in tech.genes]
                vec += list(prob.bounds[-1].encode([n.index(o) if o in n else 0 for n, o in zip(names, picked)]))
            return np.array(vec, dtype=float)

        starts = None
        pop = getattr(model, "pop_size", None)
        if pop:
            rnd = random.Random(self.seed)
            seeds = list(self.warm[: max(1, pop // 2)]) + [{}]
            while len(seeds) < pop:
                seeds.append(self._sparse(rnd))
            starts = [encode(g) for g in seeds[:pop]]
        err: List[BaseException] = []

        def solve() -> None:
            try:
                try:
                    model.solve(prob, mode="thread" if self.jobs > 1 else "single", n_workers=max(1, self.jobs),
                                termination=term, starting_solutions=starts, seed=self.seed)
                except _Abort:
                    raise
                except Exception as exc:
                    logger.warning("%s in thread mode failed (%s); running single", self.algorithm, exc)
                    model.solve(prob, mode="single", termination=term, starting_solutions=starts, seed=self.seed)
            except _Abort:
                pass
            except BaseException as exc:      # reported, never raised into the pipeline
                err.append(exc)

        th = threading.Thread(target=solve, daemon=True)
        th.start()
        th.join(self.budget_s + WATCHDOG_GRACE_S)
        if th.is_alive():
            self._abort = True
            self.stalled = True
            logger.warning("%s exceeded its time budget by %ds without returning; search abandoned (archive kept)",
                           self.algorithm, WATCHDOG_GRACE_S)
        elif err:
            logger.warning("%s failed: %s", self.algorithm, err[0])
        self.history = list(getattr(getattr(model, "history", None), "list_global_best_fit", []) or [])

    # -------------------------------------------------------------- run
    def run(self) -> Dict[str, Any]:
        self.t0 = time.time()
        tech = self.tech
        size = tech.size()
        if tech.method == "bisect":
            strategy = "bisection"
            self._bisect()
        elif (size <= self.budget_fe and not NO_ENUM) or tech.method == "enumerate":
            strategy = "exhaustive"
            self._exhaustive()
        else:
            if self.do_sweep:
                sweep = tech.single_site_genomes()[:min(SWEEP_LIMIT, max(1, self.budget_fe // 2))]
                self._parallel(sweep, "sweep")
                if MERGE:
                    self._merge()
            strategy = self.algorithm
            if self.algorithm == "random":
                self._random()
            elif self.algorithm == "greedy":
                self._greedy()
            elif self.algorithm == "GNSGA2":
                # greedy descent on half the budget, then NSGA-II seeded with the greedy path's best points
                full = self.budget_fe
                self.budget_fe = self.calls + max(1, (full - self.calls) // 2)
                self._greedy()
                self.budget_fe = full
                feas = sorted((r for r in self.archive if r["feasible"] and r["cost"] is not None),
                              key=lambda r: (r["fitness"], genome_key(r["genome"])))
                self.warm = [r["genome"] for r in feas[:max(POP_SIZE, self.population) // 2]]
                self._nsga2()
            else:
                if not self.warm:
                    feas = sorted((r for r in self.archive if r["feasible"] and r["cost"] is not None),
                                  key=lambda r: (r["fitness"], genome_key(r["genome"])))      # not thread order
                    self.warm = [r["genome"] for r in feas[:max(POP_SIZE, self.population) // 2]]
                if self.algorithm == "NSGA2":
                    self._nsga2()
                elif self.algorithm == "PMOTS":
                    self._pmots()
                else:
                    self._mealpy()
        elapsed = time.time() - self.t0
        return self.summary(strategy, size, elapsed)

    # -------------------------------------------------------------- results
    def feasible(self) -> List[Dict[str, Any]]:
        if getattr(self.ev, "metric", None):       # the goal metric within the real limits first
            return sorted((r for r in self.archive if r["feasible"] and r["cost"] is not None),
                          key=lambda r: (r["fitness"], (r["errors"] or {}).get(self.primary, 0), r["n"]))
        return sorted((r for r in self.archive if r["feasible"] and r["cost"] is not None),
                      key=lambda r: (r["cost"], (r["errors"] or {}).get("wce", 0), r["n"]))

    def front(self) -> List[Dict[str, Any]]:
        """Non-dominated feasible points on (cost, power, depth)."""
        return front_of(self.archive)

    def error_front(self) -> List[Dict[str, Any]]:
        """Cost against the primary error metric."""
        pts = [(r["cost"], r["errors"].get(self.primary, 0.0), r) for r in self.archive
               if r["cost"] is not None and r["errors"]]
        return [p[-1] for p in pareto(pts)]

    def explanation(self) -> Dict[str, Any]:
        """Per-site table: cost saved and error added per unit of k (one-site sweep), use among the best genomes."""
        base = self.ev.base_cost
        limit = self.ev.limits.get(self.primary)
        sweep = [r for r in self.archive if r["phase"] in ("sweep", "exhaustive", "greedy") and len(r["genome"]) == 1
                 and isinstance(next(iter(r["genome"].values())), dict)]
        feas = self.feasible()
        top = feas[: max(1, len(feas) // 10)] if feas else []
        best = feas[0] if feas else None
        rows = []
        for gene in self.tech.genes:
            sid = gene["site"]
            mine = [r for r in sweep if sid in r["genome"]]
            per = []
            for r in mine:
                k = r["genome"][sid]["k"]
                err = (r["errors"] or {}).get(self.primary)
                per.append({"k": k, "feasible": r["feasible"], "cost": r["cost"],
                            "saved": None if r["cost"] is None else base - r["cost"], "error": err})
            ok = [p for p in per if p["feasible"] and p["saved"] is not None]
            eff = None
            if ok:
                p = max(ok, key=lambda p: (p["saved"], -p["k"]))
                frac = (p["error"] / limit) if (limit and p["error"] is not None) else None
                # LUTs saved per percent of the error budget used (floor 0.1 %: error-free rewrites stay finite)
                eff = p["saved"] / max(100.0 * frac, 0.1) if frac is not None else p["saved"]
            used = [r["genome"][sid]["k"] for r in top if sid in r["genome"]]
            rows.append({"site": sid, "op": gene["op"], "kind": gene.get("kind"), "max_k": gene["max_k"],
                         "sweep": per,
                         "luts_saved_per_k": (max(p["saved"] / p["k"] for p in ok) if ok else None),
                         "error_per_k": (min(p["error"] / p["k"] for p in per if p["error"] is not None) if any(p["error"] is not None for p in per) else None),
                         "efficiency": eff,
                         "in_top_pct": round(100.0 * len(used) / len(top), 1) if top else 0.0,
                         "mean_k_in_top": round(sum(used) / len(used), 2) if used else 0.0,
                         "k_in_best": (best["genome"].get(sid, {}).get("k", 0) if best and isinstance(best["genome"].get(sid), dict) else 0)})
        rows.sort(key=lambda r: (0 if r["k_in_best"] else 1, -(r["efficiency"] or -1e9), r["site"]))
        why = []
        if best:
            chosen = [r for r in rows if r["k_in_best"]]
            for r in chosen[:6]:
                why.append(f"{r['site']} (k={r['k_in_best']}): saves {r['luts_saved_per_k'] or 0:.1f} LUTs per bit alone, "
                           f"adds {r['error_per_k'] or 0:.3g} {self.primary.upper()} per bit; in {r['in_top_pct']}% of the best 10% genomes")
        return {"primary": self.primary, "limit": limit, "base_cost": base, "sites": rows, "why": why}

    def summary(self, strategy: str, size: int, elapsed: float) -> Dict[str, Any]:
        feas = self.feasible()
        best = feas[0] if feas else None
        front, efront = self.front(), self.error_front()
        limit = self.ev.limits.get(self.primary)
        hv_err = hypervolume([(r["cost"], r["errors"].get(self.primary, 0.0), None) for r in efront], self.ev.base_cost,
                             limit or max([r["errors"].get(self.primary, 0.0) for r in efront] + [1.0]))
        hv = front_hypervolume(front, self._reference())
        mo_ref = self._mo_reference()
        mo_pts = [(*r["mo_objectives"], r) for r in self.archive if r.get("mo_objectives") is not None]
        mo_front = [p[-1] for p in pareto(mo_pts)]
        mo_hv = front_hypervolume(mo_front, mo_ref, key="mo_objectives")
        conv = []
        b = math.inf
        for r in sorted(self.archive, key=lambda r: r["n"]):
            if r["feasible"] and r["cost"] is not None:
                b = min(b, r["cost"])
            conv.append(None if b == math.inf else b)
        arch_path = self.work / "archive.jsonl"
        with open(arch_path, "w") as f:
            for r in self.archive:
                f.write(json.dumps(r) + "\n")

        def slim(r):
            if r is None:
                return None
            return {k: r.get(k) for k in SLIM_KEYS}

        evals_to_95 = None
        if best and best["cost"] < self.ev.base_cost:
            target = self.ev.base_cost - 0.95 * (self.ev.base_cost - best["cost"])
            evals_to_95 = next((i + 1 for i, c in enumerate(conv) if c is not None and c <= target), None)
        return {
            "technique": self.tech.name, "description": self.tech.description, "level": self.tech.level,
            "strategy": strategy, "algorithm": self.algorithm if strategy == self.algorithm else strategy,
            "seed": self.seed, "islands": self.islands, "stalled": self.stalled, "space_size": size if size < 10 ** 15 else float(size), "dims": self.tech.dims(),
            "evaluations": len(self.archive), "calls": self.calls, "time_s": round(elapsed, 1),
            "base_cost": self.ev.base_cost, "best": slim(best),
            "feasible_points": len(feas), "front": [slim(r) for r in front], "hypervolume": round(hv, 5),
            "objectives": ["cost", "power_mw", "depth"], "reference": list(self._reference()),
            "mo_objectives": list(MO_OBJECTIVES), "mo_reference": list(mo_ref), "mo_front_size": len(mo_front),
            "mo_hypervolume": round(mo_hv, 5),
            "error_front": [slim(r) for r in efront], "hypervolume_error": round(hv_err, 5),
            "evals_to_95pct": evals_to_95, "convergence": conv, "archive": str(arch_path),
            "explanation": self.explanation() if self.tech.genes else None,
            "ranked": [slim(r) for r in feas[:8]],
        }
