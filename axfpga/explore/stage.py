"""Exploration of one Cone: joint search over its Sites and whole-Cone candidates."""

from __future__ import annotations

import json
import os
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from axfpga.config import RunConfig
from axfpga.explore.evaluate import WCE_GOALS
from axfpga.explore.ops import MAX_WIRE_SITES
from axfpga.explore.search import SLIM_KEYS, Exploration, front_hypervolume, front_of
from axfpga.explore.techniques import CatalogTechnique, JointTechnique, Technique

logger = logging.getLogger("axfpga.explore")

CATALOG_FAMILIES = {
    "out_prune": "output-bit pruning of the relaxed bus",
}
GOAL_ORDER = {"area": (0, 1, 2), "power": (1, 0, 2), "timing": (2, 0, 1)}      # objective indices, most important first
WCE_ORDER = {g: (0, 1, 2) for g in WCE_GOALS}         # (metric, primary error, 0)

MAX_JOINT_SITES = 40                     # joint genome sites per merged Cone part



def goal_order(goal: str) -> Dict[str, Tuple[int, ...]]:
    """The corners of the front that exist for a goal's objectives."""
    return {goal: WCE_ORDER[goal]} if goal in WCE_GOALS else GOAL_ORDER


def objective_names(goal: str, primary: str = "wce") -> List[str]:
    return [WCE_GOALS[goal], primary, "-"] if goal in WCE_GOALS else ["cost", "power_mw", "depth"]


def goal_key(row: Dict[str, Any], goal: str, primary: str = "wce") -> Tuple[Any, ...]:
    """Sort key of a feasible point for a goal: its objective, then the other two, then the error."""
    o = row["objectives"]
    return tuple(o[i] for i in {**GOAL_ORDER, **WCE_ORDER}[goal]) + ((row.get("errors") or {}).get(primary, 0.0), str(row.get("id", "")))


def list_cone_sites(cone_v: Path, module: str, out_wire: Optional[str], work: Path, parts: int = 1,
                    gate_sites: str = "auto") -> List[Dict[str, Any]]:
    work.mkdir(parents=True, exist_ok=True)
    sp, rp = work / "sites_spec.json", work / "sites.json"
    sp.write_text(json.dumps({"cone": str(cone_v), "module": module, "out_wire": out_wire, "list_sites": True,
                              "max_wire_sites": MAX_WIRE_SITES * parts, "gate_sites": gate_sites, "genomes": {},
                              "out_dir": str(work)}))
    proc = subprocess.run([sys.executable, "-m", "axfpga.explore.ops", str(sp), str(rp)], capture_output=True, text=True,
                          timeout=float(os.environ.get("AXFPGA_SITES_TIMEOUT_S", "7200")))
    if proc.returncode != 0 or not rp.exists():
        raise RuntimeError(f"site listing failed: {proc.stderr[-400:]}")
    return json.loads(rp.read_text())["sites"]


def joint_technique(ev: Any, work: Path, only: Optional[Sequence[str]] = None,
                    gate_sites: str = "auto", stack: bool = False) -> Optional[JointTechnique]:
    """The joint per-site genome of the Cone; None when it has no Site."""
    try:
        sites = list_cone_sites(ev.exact_v, ev.top, ev.rel, work / "sites", parts=getattr(ev, "parts", 1),
                                gate_sites=gate_sites)
    except Exception as exc:
        logger.warning("site listing failed: %s", exc)
        return None
    t = JointTechnique(sites, ev.exact_v, ev.top, ev.rel, max_sites=MAX_JOINT_SITES * getattr(ev, "parts", 1), only=only,
                       stack=stack)
    return t if t.genes else None


def catalog_techniques(ev: Any, cone_v: Path, meta_json: Optional[Path], work: Path, bound: float,
                       only: Optional[Sequence[str]] = None) -> List[Technique]:
    """Whole-Cone candidate families (output pruning) with at least one candidate."""
    fams = [f for f in CATALOG_FAMILIES if only is None or f in only]
    if not fams:
        return []
    try:
        from axfpga.explore.out_prune import out_prune_candidates
        cands = out_prune_candidates(cone_v, meta_json, work / "catalog", exact_cone_path=ev.exact_v)
    except Exception as exc:
        logger.warning("whole-cone catalog failed: %s", exc)
        return []
    techs: List[Technique] = []
    for fam in fams:
        mine = sorted((c["name"], Path(c["path"])) for c in cands if c.get("family") == fam)
        if mine:
            techs.append(CatalogTechnique(fam, CATALOG_FAMILIES[fam], mine))
    return techs


def _search(tech: Technique, ev: Any, work: Path, cfg: RunConfig, primary: str) -> Optional[Tuple[Exploration, Dict[str, Any]]]:
    t0 = time.time()
    try:
        ex = Exploration(tech, ev, work / tech.name, algorithm=cfg.algorithm, budget_fe=cfg.budget_fe,
                         budget_s=cfg.budget_s, seed=cfg.seed, jobs=cfg.jobs, primary=primary, population=cfg.population,
                         islands=cfg.islands)
        s = ex.run()
    except Exception as exc:
        logger.warning("exploration of %s failed: %s", tech.name, exc)
        return None
    b = s["best"]
    logger.info("[Explore] %-13s %-11s space %-10s evals %4d  best cost %s (base %d)  %s  %.0fs", tech.name, s["strategy"],
                s["space_size"], s["evaluations"], b["cost"] if b else "-", ev.base_cost,
                (b["describe"][:70] if b else "no feasible point"), time.time() - t0)
    return ex, s


def explore(techs: Sequence[Technique], evaluators: Dict[str, Any], work: Path, cfg: RunConfig,
            primary: str) -> List[Dict[str, Any]]:
    """One search per technique, each against the evaluator of its level; one summary per technique."""
    out = []
    for t in techs:
        res = _search(t, evaluators[t.level], work, cfg, primary)
        if res is not None:
            out.append(res[1])
    return out



def explore_cone(ev: Any, cone_v: Path, meta_json: Optional[Path], work: Path, cfg: RunConfig, bound: float,
                 primary: str) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Summary of the Cone exploration and every evaluated row (joint search, whole-Cone candidates)."""
    t0 = time.time()
    only = list(cfg.techniques) if cfg.techniques else None
    rows: List[Dict[str, Any]] = []
    parts: List[Dict[str, Any]] = []
    summary: Optional[Dict[str, Any]] = None

    def add(tag: str, archive: Sequence[Dict[str, Any]]) -> None:
        for r in archive:
            r["id"] = f"{tag}:{r['n']}"
            rows.append(r)

    joint = joint_technique(ev, work, only, cfg.gate_sites, cfg.stack)
    if joint is not None:
        res = _search(joint, ev, work, cfg, primary)
        if res is not None:
            summary = res[1]
            add("joint", res[0].archive)
    for tech in catalog_techniques(ev, cone_v, meta_json, work, bound, only):
        res = _search(tech, ev, work, cfg, primary)
        if res is not None:
            add(tech.name, res[0].archive)
            parts.append({k: res[1][k] for k in ("technique", "description", "strategy", "evaluations", "best",
                                                 "feasible_points")})
    if not rows:
        return None, rows
    front = sorted(front_of(rows), key=lambda r: goal_key(r, cfg.goal, primary))
    feas = [r for r in rows if r.get("objectives") is not None]
    reference = list(getattr(ev, "base_objectives", (float(ev.base_cost), 0.0, 0.0)))

    def slim(r: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        return None if r is None else {"id": r["id"], **{k: r.get(k) for k in SLIM_KEYS}}

    if summary is None:
        summary = {"technique": "joint", "description": "whole-Cone candidates only (the Cone has no Site)", "level": "cone",
                   "strategy": "exhaustive", "algorithm": "exhaustive", "seed": cfg.seed, "stalled": False,
                   "space_size": len(rows), "dims": 0, "base_cost": ev.base_cost, "explanation": None}
    best = min(feas, key=lambda r: goal_key(r, cfg.goal if cfg.goal in WCE_GOALS else "area", primary), default=None)
    arch = work / "archive.jsonl"
    with open(arch, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary.update(
        technique="joint", level="cone", goal=cfg.goal, evaluations=len(rows), time_s=round(time.time() - t0, 1),
        best=slim(best), feasible_points=len(feas), front=[slim(r) for r in front],
        hypervolume=round(front_hypervolume(front, reference), 5), reference=reference,
        objectives=objective_names(cfg.goal, primary),
        corners={g: slim(min(front, key=lambda r: goal_key(r, g, primary))) for g in goal_order(cfg.goal)} if front else {},
        ranked=[slim(r) for r in sorted(feas, key=lambda r: goal_key(r, cfg.goal, primary))[:8]],
        whole_cone_candidates=parts, archive=str(arch),
        failed_evaluations=sum(1 for r in rows if r.get("errors") is None),
        power_estimate_failures=int(getattr(ev, "power_failures", 0)))
    return summary, rows
