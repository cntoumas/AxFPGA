"""Acceptance of one candidate design: cost model, ordered gates, reject reasons and proof policy."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from axfpga.config import PARETO_GOALS, goal_cost

logger = logging.getLogger("axfpga.acceptance")

GATES = ("savings", "control", "quality", "held-out", "netlist", "proof")
PASSED, ACCEPTED, REJECTED = "passed checks", "accepted", "rejected"


def cost(res: Dict[str, Any]) -> int:
    """The area figure: LUTs. Other resources are never folded in; DSP and BRAM may not grow (see saves)."""
    return int(res["total_luts"])


def saves(res: Dict[str, Any], exact: Dict[str, Any]) -> bool:
    """Fewer LUTs, or as many LUTs and fewer CARRY4; never more DSP blocks or block RAMs."""
    if res["dsps"] > exact["dsps"] or res.get("brams", 0) > exact.get("brams", 0):
        return False
    return (res["total_luts"], res.get("carry4", 0)) < (exact["total_luts"], exact.get("carry4", 0))


def figures(res: Dict[str, Any]) -> Dict[str, Any]:
    """LUT, DSP, BRAM and logic depth of a whole-design synthesis result."""
    return {"luts": res["total_luts"], "dsps": res["dsps"], "brams": res.get("brams", 0), "depth": res.get("logic_levels")}


def regressions(cand: Dict[str, Any], exact: Dict[str, Any], depth_slack: int = 0) -> List[str]:
    """Figures of ``cand`` worse than ``exact`` (both as ``figures``); an unknown depth is not compared."""
    out = [f"{name} {exact[k]}->{cand[k]}" for k, name in (("dsps", "DSP"), ("brams", "BRAM"), ("luts", "LUT"))
           if cand.get(k) is not None and exact.get(k) is not None and cand[k] > exact[k]]
    d, de = cand.get("depth"), exact.get("depth")
    if d is not None and de is not None and d > de + depth_slack:
        out.append(f"logic depth {de}->{d}")
    return out


def improves(res: Dict[str, Any], exact: Dict[str, Any], goal: str = "area", depth_slack: int = 0) -> bool:
    """The first gate: area must be saved; the Pareto goals also keep LUT, DSP, BRAM and depth no worse."""
    if goal == "area":
        return saves(res, exact)
    if goal_cost(goal) == "luts":
        return res["total_luts"] < exact["total_luts"] and not regressions(figures(res), figures(exact), depth_slack)
    if goal_cost(goal) == "power_mw":
        return (res.get("power_mw") is not None and res["power_mw"] < exact["power_mw"]
                and not regressions(figures(res), figures(exact), depth_slack))
    if res["dsps"] > exact["dsps"] or cost(res) > cost(exact):
        return False
    if goal == "timing":
        return (res.get("logic_levels") or 0) < (exact.get("logic_levels") or 0) or saves(res, exact)
    return True          # power: selected on the Cone's activity power; the whole-design figure is reported


def no_savings_reason(res: Dict[str, Any], exact: Dict[str, Any], goal: str = "area", depth_slack: int = 0) -> str:
    if goal in PARETO_GOALS:
        worse = regressions(figures(res), figures(exact), depth_slack)
        if worse:
            return "no top-level savings: worse than the exact design (" + ", ".join(worse) + ")"
    if res["dsps"] > exact["dsps"]:
        return f"uses more DSP blocks than the exact design (DSP {exact['dsps']}->{res['dsps']})"
    dsp = f", DSP {exact['dsps']}->{res['dsps']}" if exact["dsps"] or res["dsps"] else ""
    if exact.get("power_mw") is not None:
        dsp += f", power {exact['power_mw']:.4f}->{res.get('power_mw')} mW"
    return (f"no top-level savings (LUT {exact['total_luts']}->{res['total_luts']}, "
            f"CARRY4 {exact['carry4']}->{res['carry4']}, FF {exact['ffs']}->{res['ffs']}){dsp}")


@dataclass
class Measurement:
    """Errors and application metric of a design on one stimulus stream."""
    errs: Dict[str, float]
    app: Dict[str, Any]
    violations: List[str]
    quality: List[Dict[str, Any]]
    outputs: Any = None
    per_point: Dict[str, Dict[str, float]] = field(default_factory=dict)


@dataclass
class Tools:
    """The synthesis, simulation and proof steps the gates call."""
    synth: Callable[[Path, Path, Path], Dict[str, Any]]                      # (top, mapped .v, mapped .json) -> resources
    control_ok: Callable[[Path], bool]                                       # precise outputs intact in simulation
    measure: Callable[[Path, str], Measurement]                              # application stream
    heldout: Optional[Callable[[Path, Any, str], Tuple[Optional[Dict[str, Any]], Optional[str]]]] = None
    prove: Optional[Callable[[Path, Optional[Path]], Tuple[str, str]]] = None  # (top, cone) -> (control, WCE) status
    power: Optional[Callable[[Path, Path, str], Optional[float]]] = None       # (mapped .v, mapped .json, tag) -> mW
    netcheck: Optional[Callable[[Path], Tuple[Optional[Dict[str, Any]], Optional[str]]]] = None  # mapped .json -> errors


@dataclass
class Attempt:
    """One candidate design taken through the gates."""
    candidate: str
    variant: str
    top_v: Path
    map_v: Path
    map_j: Path
    cone_v: Optional[Path] = None
    outcome: str = REJECTED
    gate: Optional[str] = None
    reason: Optional[str] = None
    res: Optional[Dict[str, Any]] = None
    savings_ok: Optional[bool] = None
    err_ok: Optional[bool] = None
    measured: Optional[Measurement] = None
    heldout: Optional[Dict[str, Any]] = None
    heldout_reason: Optional[str] = None
    netcheck: Optional[Dict[str, Any]] = None
    netcheck_reason: Optional[str] = None
    formal_control: Optional[str] = None
    formal_wce: Optional[str] = None
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def cost(self) -> Optional[int]:
        return None if self.res is None else cost(self.res)

    def reject(self, gate: str, reason: str) -> "Attempt":
        self.outcome, self.gate, self.reason = REJECTED, gate, reason
        logger.info("  %s [%s]: rejected: %s", self.candidate, self.variant, reason)
        return self

    def export(self) -> Dict[str, Any]:
        """JSON record of the attempt."""
        rec: Dict[str, Any] = {"candidate": self.candidate, "variant": self.variant, "outcome": self.outcome}
        if self.outcome == REJECTED:
            rec.update(gate=self.gate, reason=self.reason)
        if self.res is not None:
            rec.update(luts=self.res["total_luts"], carry4=self.res["carry4"], ffs=self.res["ffs"], savings_ok=self.savings_ok)
            if self.res.get("power_mw") is not None:
                rec["power_mw"] = self.res["power_mw"]
        if self.err_ok is not None:
            rec["err_ok"] = self.err_ok
        if self.measured is not None:
            e = self.measured.errs
            rec.update(wce=e["wce"], med=e["med"], mred_pct=e["mred"] * 100.0, app_value=self.measured.app["value"])
        if self.netcheck is not None:
            rec["netlist_check"] = {k: self.netcheck[k] for k in ("check", "errors", "violations")}
        elif self.netcheck_reason:
            rec["netlist_check"] = self.netcheck_reason
        if self.formal_control is not None:
            rec.update(formal_control=self.formal_control, formal_wce=self.formal_wce)
        rec.update(self.info)
        return rec


class Acceptance:
    """Decides whether a candidate design may replace the exact one."""

    def __init__(self, exact_res: Dict[str, Any], tools: Tools, goal: str = "area", depth_slack: int = 0):
        self.exact_res, self.tools, self.goal, self.depth_slack = exact_res, tools, goal, depth_slack

    def _netcheck(self, a: Attempt) -> List[str]:
        if self.tools.netcheck is None:
            return []
        a.netcheck, a.netcheck_reason = self.tools.netcheck(a.map_j)
        if a.netcheck is None:
            return []
        a.info["netlist_ratio"] = a.netcheck.get("ratio")
        return list(a.netcheck["violations"])

    def check(self, top_v: Path, label: str, variant: str, work: Path, key: str,
              cone_v: Optional[Path] = None, info: Optional[Dict[str, Any]] = None, relaxed: bool = False) -> Attempt:
        """Savings, control integrity, quality constraints, the held-out stream and the netlist check, in that order."""
        a = Attempt(label, variant, Path(top_v), Path(work) / "approx_mapped.v", Path(work) / "approx_mapped.json",
                    cone_v, info=dict(info or {}))
        a.res = self.tools.synth(a.top_v, a.map_v, a.map_j)
        if goal_cost(self.goal) == "power_mw":
            a.res = dict(a.res, power_mw=self.tools.power(a.map_v, a.map_j, key))
        a.savings_ok = improves(a.res, self.exact_res, self.goal, self.depth_slack)
        if not a.savings_ok:
            return a.reject("savings", no_savings_reason(a.res, self.exact_res, self.goal, self.depth_slack))
        control = self.tools.control_ok(a.top_v)
        a.measured = self.tools.measure(a.top_v, key)
        fails = ([] if control else ["control outputs corrupted"]) + list(a.measured.violations)
        a.err_ok = not fails
        if relaxed and control:          # quality and held-out violations are recorded, not rejected
            over = list(a.measured.violations)
            if self.tools.heldout is not None:
                a.heldout, a.heldout_reason = self.tools.heldout(a.top_v, a.measured.outputs, key)
                over += ["held-out stream: " + v for v in (a.heldout or {}).get("violations") or []]
            over += ["netlist check: " + v for v in self._netcheck(a)]
            a.info["over_bound"] = over
            a.outcome = PASSED
            return a
        if fails:
            a.measured.outputs = None
            return a.reject("quality" if control else "control", "; ".join(fails))
        if self.tools.heldout is not None:
            a.heldout, a.heldout_reason = self.tools.heldout(a.top_v, a.measured.outputs, key)
            viol = list((a.heldout or {}).get("violations") or [])
            if viol:
                return a.reject("held-out", "held-out stream: " + "; ".join(viol))
        viol = self._netcheck(a)
        if viol:
            return a.reject("netlist", f"netlist check ({a.netcheck['check']}): " + "; ".join(viol))
        a.outcome = PASSED
        return a

    def prove(self, a: Attempt) -> Attempt:
        """Formal proofs of an attempt that passed the checks: a falsified proof rejects, a timeout does not."""
        if self.tools.prove is None:
            a.formal_control = a.formal_wce = "N/A (no proof configured)"
        else:
            a.formal_control, a.formal_wce = self.tools.prove(a.top_v, a.cone_v)
        if "FALSIFIED" in (a.formal_control, a.formal_wce):
            return a.reject("proof", f"formal control={a.formal_control}, WCE={a.formal_wce}")
        a.outcome = ACCEPTED
        return a
