"""lut_wce and power_wce goals: (metric, error) objectives, widened search region, metric-only acceptance, front spread."""

from axfpga.acceptance import improves
from axfpga.config import RunConfig
from axfpga.explore.evaluate import ERR_CAP, GoalMixin
import pytest
from axfpga.pipeline import _spread, _within


class FakeEv(GoalMixin):
    def __init__(self):
        self.limits = {"wce": 10.0, "med": 2.0}
        self.search_limits = dict(self.limits)
        self.base = {"luts": 100, "cost": 120, "power_mw": 2.0}
        self.err_width = 8


def rec(luts, wce, med=0.0, feasible=True, power=None):
    return {"feasible": feasible, "luts": luts, "cost": luts, "power_mw": power, "errors": {"wce": wce, "med": med},
            "violation": 0.0, "objectives": [luts, wce, 0.0]}


def test_configure_widens_search_region_and_sets_reference():
    ev = FakeEv()
    ev.configure("lut_wce", "wce")
    assert ev.search_limits == {"wce": 10.0 * ERR_CAP, "med": 2.0 * ERR_CAP}
    assert ev.limits == {"wce": 10.0, "med": 2.0}
    assert ev.base_objectives == (100.0, 10.0 * ERR_CAP, 0.0)


def test_default_goal_keeps_real_limits():
    ev = FakeEv()
    ev.configure("area", "wce")
    assert ev.search_limits == ev.limits


def test_wce_fitness_prefers_points_within_real_limits():
    ev = FakeEv()
    ev.configure("lut_wce", "wce")
    inside, outside = ev.wce_fitness(rec(60, 9.0)), ev.wce_fitness(rec(20, 30.0))
    assert inside == 60.0
    assert outside > ev.base["luts"] * 2
    assert ev.wce_fitness(rec(None, 0.0, feasible=False)) > outside


def test_improves_lut_wce_needs_fewer_luts_and_nothing_worse():
    exact = {"total_luts": 50, "dsps": 2, "estimated_lcs": 60, "logic_levels": 8}
    assert improves({"total_luts": 40, "dsps": 2, "estimated_lcs": 55, "logic_levels": 8}, exact, "lut_wce")
    assert not improves({"total_luts": 50, "dsps": 1, "estimated_lcs": 40}, exact, "lut_wce")
    assert not improves({"total_luts": 40, "dsps": 3, "estimated_lcs": 40}, exact, "lut_wce")
    assert not improves({"total_luts": 40, "dsps": 2, "estimated_lcs": 70}, exact, "lut_wce")       # CARRY4 grew
    assert not improves({"total_luts": 40, "dsps": 2, "estimated_lcs": 55, "logic_levels": 9}, exact, "lut_wce")
    assert improves({"total_luts": 40, "dsps": 2, "estimated_lcs": 55, "logic_levels": 9}, exact, "lut_wce", depth_slack=1)
    assert improves({"total_luts": 40, "dsps": 2, "estimated_lcs": 55, "logic_levels": None}, exact, "lut_wce")


def test_no_savings_reason_names_the_worse_figures():
    from axfpga.acceptance import no_savings_reason
    exact = {"total_luts": 50, "dsps": 2, "estimated_lcs": 60, "logic_levels": 8}
    why = no_savings_reason({"total_luts": 40, "dsps": 2, "estimated_lcs": 70, "logic_levels": 12}, exact, "lut_wce")
    assert why.startswith("no top-level savings") and "LC 60->70" in why and "logic depth 8->12" in why


def test_within_uses_real_limits():
    assert _within(rec(1, 10.0, 2.0), {"wce": 10.0, "med": 2.0})
    assert not _within(rec(1, 10.5), {"wce": 10.0})


def test_spread_keeps_ends_and_count():
    front = [rec(100 - i, float(i)) for i in range(20)]
    picks = _spread(front, 5, "wce")
    assert len(picks) == 5
    assert picks[0]["errors"]["wce"] == 0.0 and picks[-1]["errors"]["wce"] == 19.0
    assert _spread(front[:3], 5, "wce") == sorted(front[:3], key=lambda r: r["errors"]["wce"])


def test_config_env(monkeypatch):
    monkeypatch.setenv("AXFPGA_GOAL", "lut_wce")
    monkeypatch.setenv("AXFPGA_PROVE", "0")
    monkeypatch.setenv("AXFPGA_FRONT_POINTS", "8")
    cfg = RunConfig.from_env()
    assert (cfg.goal, cfg.prove, cfg.front_points) == ("lut_wce", False, 8)


def test_power_wce_objectives_and_reference():
    ev = FakeEv()
    ev.configure("power_wce", "wce")
    assert ev.base_objectives == (2.0, 10.0 * ERR_CAP, 0.0)
    assert ev.wce_objectives(rec(60, 9.0, power=1.5)) == (1.5, 9.0, 0.0)
    assert ev.wce_objectives(rec(60, 9.0, power=None)) == (2.0, 9.0, 0.0)      # no power estimate: no credit
    assert ev.wce_fitness(rec(60, 9.0, power=1.5)) == 1.5
    assert ev.wce_fitness(rec(20, 30.0, power=0.1)) > 2.0 * 2


def test_power_wce_needs_exact_power():
    ev = FakeEv()
    ev.base = {"luts": 100, "cost": 120, "power_mw": None}
    with pytest.raises(RuntimeError):
        ev.configure("power_wce", "wce")


def test_improves_power_wce_needs_less_power_and_nothing_worse():
    exact = {"total_luts": 50, "dsps": 2, "estimated_lcs": 60, "power_mw": 3.0}
    assert improves({"total_luts": 50, "dsps": 2, "estimated_lcs": 60, "power_mw": 2.5}, exact, "power_wce")
    assert not improves({"total_luts": 60, "dsps": 2, "estimated_lcs": 70, "power_mw": 2.5}, exact, "power_wce")
    assert not improves({"total_luts": 52, "dsps": 2, "estimated_lcs": 58, "power_mw": 2.5}, exact, "power_wce")
    assert not improves({"total_luts": 40, "dsps": 2, "estimated_lcs": 40, "power_mw": 3.0}, exact, "power_wce")
    assert not improves({"total_luts": 40, "dsps": 3, "estimated_lcs": 40, "power_mw": 1.0}, exact, "power_wce")
    assert not improves({"total_luts": 40, "dsps": 2, "estimated_lcs": 40, "power_mw": None}, exact, "power_wce")


def test_search_gate_marks_worse_points_infeasible():
    from axfpga.explore.evaluate import GoalMixin
    ev = GoalMixin()
    ev.metric, ev.depth_slack = "luts", 0
    ev.base = {"lcs": 60, "luts": 50, "dsps": 0, "depth": 8}
    ok = {"feasible": True, "cost": 1, "lcs": 55, "luts": 45, "dsps": 0, "depth": 8, "violations": []}
    bad = dict(ok, lcs=61, depth=9)
    ev.gate(ok)
    ev.gate(bad)
    assert ok["feasible"] and not bad["feasible"]
    assert "LC 60->61" in bad["violations"][0] and "logic depth 8->9" in bad["violations"][0]


def test_power_wce_config_env(monkeypatch):
    monkeypatch.setenv("AXFPGA_GOAL", "power_wce")
    assert RunConfig.from_env().goal == "power_wce"


def test_design_front_always_holds_the_champion():
    from types import SimpleNamespace
    from axfpga.acceptance import Measurement
    from axfpga.pipeline import _front_with_champion
    d = SimpleNamespace(ports={"outputs": [("S", 17)]}, bench={"relax_wire": "S"})
    exact = {"total_luts": 50, "power_mw": 2.0}
    a = SimpleNamespace(info={"technique": "ppg_design"}, candidate="ppg_design: depth 3", variant="design",
                        res={"total_luts": 30, "ffs": 0, "dsps": 0, "carry4": 0, "estimated_lcs": 30, "logic_levels": 4},
                        measured=Measurement({"wce": 7.0, "med": 1.0, "mred": 0.0}, {"value": 1.0}, [], []), netcheck=None)
    info = {"design_front": [{"luts": 40, "wce": 3.0, "lcs": 40}]}
    _front_with_champion(info, a, d, exact)
    assert [r["accepted"] for r in info["design_front"]] == [False, True]
    _front_with_champion(info, a, d, exact)
    assert len(info["design_front"]) == 2
