"""Only the goal's error metric rejects; the other constraints are reported."""

import shutil

import pytest

from axfpga.acceptance import improves
from axfpga.config import GOALS, RunConfig, goal_cost, goal_error
from axfpga.quality import QualitySpec

SPEC = "wce<=10; med<=2; mred<=1%"


def test_gating_reports_other_metrics():
    q = QualitySpec.parse(SPEC).gating("wce")
    fails, recs = q.evaluate({"wce": 5.0, "med": 3.0, "mred": 0.05})
    assert fails == []
    assert {r["metric"]: r["pass"] for r in recs} == {"wce": True, "med": False, "mred": False}


def test_gating_rejects_on_its_metric():
    fails, _ = QualitySpec.parse(SPEC).gating("mred").evaluate({"wce": 5.0, "med": 1.0, "mred": 0.05})
    assert len(fails) == 1 and fails[0].startswith("MRED")


def test_gating_adds_missing_constraint_from_bound():
    q = QualitySpec.parse("wce<=10").gating("med", 4.0)
    assert q.get("med").threshold == 4.0
    assert q.evaluate({"wce": 1.0, "med": 5.0})[0]


def test_ungated_spec_rejects_everything():
    fails, _ = QualitySpec.parse(SPEC).evaluate({"wce": 5.0, "med": 3.0, "mred": 0.05})
    assert len(fails) == 2


def test_new_goals():
    for g in ("lut_med", "lut_mred", "power_med", "power_mred"):
        assert g in GOALS
        RunConfig(goal=g)
    assert (goal_cost("lut_mred"), goal_error("lut_mred")) == ("luts", "mred")
    assert (goal_cost("power_med"), goal_error("power_med")) == ("power_mw", "med")
    assert goal_error("area") is None


def test_lut_goals_share_the_savings_gate():
    exact = {"total_luts": 10, "estimated_lcs": 12, "dsps": 0, "logic_levels": 3}
    cand = {"total_luts": 9, "estimated_lcs": 11, "dsps": 0, "logic_levels": 3}
    assert all(improves(cand, exact, g) for g in ("lut_wce", "lut_med", "lut_mred"))


ADD = """module f(input [7:0] a, input [7:0] b,
  (* axc_relax, axc_bound = 4, axc_quality = "wce<=4; mred<=0.1%" *) output [8:0] y);
  assign y = a + b;
endmodule
"""


def _tools(tmp_path, goal):
    from axfpga.cone_extractor import ConeExtractor
    from axfpga.estimator import FpgaEstimator
    from axfpga.pipeline import DesignSpec, _prepare, _tools as tools_of
    from axfpga.signals import bounded, signals_from_meta
    rtl = tmp_path / "f.v"
    rtl.write_text(ADD)
    scan = ConeExtractor(rtl, top_module="f").extract_safe_cone(
        out_submod_path=tmp_path / "scan" / "c.v", out_top_path=tmp_path / "scan" / "t.v",
        out_meta_path=tmp_path / "scan" / "m.json")
    first = bounded(signals_from_meta(scan))[0]
    spec = DesignSpec(id="f", top="f", files=[rtl], relax_wire=first.name, bound=first.bound, metric="WCE",
                      annotated=True, med_limit=None, mred_limit=None, samples=400)
    est = FpgaEstimator(family="xc7", device="xc7z010")
    cfg = RunConfig(goal=goal, prove=False)
    d = _prepare(spec, est, cfg, tmp_path / "work", None)
    return d, tools_of(d, est, cfg)


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")
@pytest.mark.parametrize("goal,rejected", [("lut_wce", False), ("lut_mred", True)])
def test_mred_breaking_candidate(tmp_path, monkeypatch, goal, rejected):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    d, tools = _tools(tmp_path, goal)
    cand = tmp_path / "cand.v"
    cand.write_text(ADD.replace("assign y = a + b;", "assign y = (a + b) & 9'h1fe;"))
    m = tools.measure(cand, "c")
    assert m.errs["wce"] <= 4 and m.errs["mred"] > 0.001
    assert bool(m.violations) is rejected
    assert {r["metric"] for r in m.quality} >= {"wce", "mred"}


TWO = """module f(input [7:0] a, input [7:0] b, input [7:0] c, input [7:0] d,
  (* axc_relax, axc_bound = 4 *) output [8:0] y, (* axc_relax, axc_bound = 3, axc_metric = "WCE" *) output [8:0] z);
  assign y = a + b;
  assign z = c + d;
endmodule
"""


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")
def test_goal_metric_wins_for_every_signal(tmp_path, monkeypatch):
    from axfpga.cone_extractor import ConeExtractor
    from axfpga.estimator import FpgaEstimator
    from axfpga.pipeline import DesignSpec, _prepare, _search_limits
    from axfpga.signals import bounded, signals_from_meta
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    rtl = tmp_path / "f.v"
    rtl.write_text(TWO)
    scan = ConeExtractor(rtl, top_module="f").extract_safe_cone(
        out_submod_path=tmp_path / "s" / "c.v", out_top_path=tmp_path / "s" / "t.v", out_meta_path=tmp_path / "s" / "m.json")
    sig = signals_from_meta(scan)
    spec = DesignSpec(id="f", top="f", files=[rtl], relax_wire=sig[0].name, bound=sig[0].bound, metric="WCE",
                      signals=sig, annotated=True, med_limit=None, mred_limit=None, samples=200)
    d = _prepare(spec, FpgaEstimator(family="xc7", device="xc7z010"), RunConfig(goal="lut_med", prove=False),
                 tmp_path / "work", None)
    assert all(s.metric == "MED" for s in bounded(d.signals))
    assert all(ev.quality.gate == ("med",) for ev in d.evaluators.values())
    limits, primary = _search_limits(d)
    assert primary == "nerr" and set(limits) == {"med@y", "med@z", "nerr"}


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")
def test_area_goal_keeps_every_constraint(tmp_path, monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    d, tools = _tools(tmp_path, "area")
    assert d.quality.gate is None
    cand = tmp_path / "cand.v"
    cand.write_text(ADD.replace("assign y = a + b;", "assign y = (a + b) & 9'h1fe;"))
    assert tools.measure(cand, "c").violations
