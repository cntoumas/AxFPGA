"""Relaxed signals of a design and their errors flattened into one dict for checks and searches."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

METRIC_KEY = {"WCE": "wce", "MED": "med", "MRED": "mred", "ER": "er"}


@dataclass
class RelaxedSignal:
    """One relaxed signal: a top output, a measured internal wire, or a fallback output (no bound)."""
    name: str
    kind: str
    width: int
    metric: str = "WCE"
    bound: Optional[float] = None
    instances: List[str] = field(default_factory=list)
    cone_ports: List[str] = field(default_factory=list)
    quality: Optional[dict] = None

    @property
    def key(self) -> str:
        return METRIC_KEY.get(str(self.metric).upper(), str(self.metric).lower())


def signals_from_meta(meta: Dict[str, Any]) -> List[RelaxedSignal]:
    """Measured signals of the Cone metadata: outputs and bounded internal wires first, fallback outputs last."""
    out, fallback = [], []
    for s in meta.get("relaxed_signals") or []:
        kind = s.get("kind") or ("region" if s.get("internal") else "output")
        if kind == "region":
            continue
        rs = RelaxedSignal(name=s["wire"], kind=kind, width=int(s.get("width") or 0), metric=s.get("metric") or "WCE",
                           bound=s.get("bound"), instances=list(s.get("instances") or [s["wire"]]),
                           cone_ports=list(s.get("cone_ports") or []), quality=s.get("quality"))
        (fallback if kind == "fallback" else out).append(rs)
    return out + fallback


def bounded(signals: List[RelaxedSignal]) -> List[RelaxedSignal]:
    return [s for s in signals if s.kind != "fallback" and s.bound is not None]


def points(signal: RelaxedSignal) -> List[str]:
    """Measured point names of a signal."""
    return [signal.name] if len(signal.instances) <= 1 else [f"{signal.name}@{i}" for i in signal.instances]


def _single(signals: List[RelaxedSignal]) -> bool:
    return len(signals) == 1 and len(points(signals[0])) == 1 and signals[0].kind != "fallback"


def flat_errors(per_point: Dict[str, Dict[str, float]], signals: List[RelaxedSignal]) -> Dict[str, float]:
    """One signal: its errors unchanged. Several: "<metric>@<point>" keys and nerr, the worst error / bound."""
    if _single(signals):
        return dict(per_point[points(signals[0])[0]])
    out: Dict[str, float] = {}
    worst = 0.0
    for s in signals:
        for p in points(s):
            errs = per_point.get(p) or {}
            out.update({f"{k}@{p}": v for k, v in errs.items()})
            if s in bounded(signals) and s.key in errs:
                e = float(errs[s.key])
                worst = max(worst, e / s.bound if s.bound > 0 else (0.0 if e == 0 else e + 1e6))
    out["nerr"] = worst
    return out


def flat_limits(signals: List[RelaxedSignal], per_signal_limits: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Limits under the keys of flat_errors; fallback outputs get none."""
    if _single(signals):
        return dict(per_signal_limits.get(signals[0].name) or {})
    out: Dict[str, float] = {}
    for s in bounded(signals):
        for p in points(s):
            out.update({f"{k}@{p}": v for k, v in (per_signal_limits.get(s.name) or {}).items()})
    return out


def primary_key(signals: List[RelaxedSignal], legacy_primary: str) -> str:
    """The search error axis: the legacy metric for one signal, else nerr."""
    return legacy_primary if _single(signals) else "nerr"
