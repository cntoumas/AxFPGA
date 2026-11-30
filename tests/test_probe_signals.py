"""The search measures every relaxed signal: flat errors with nerr, limits and the nerr objective."""

import shutil

import pytest

from axfpga.explore.evaluate import ERR_CAP, GoalMixin
from axfpga.pipeline import _design_probe, _search_limits
from test_multi_signal_acceptance import INTERNAL, TWO, prepared

pytestmark = pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")


def test_probe_two_signals_flat_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    d, _ = prepared(tmp_path, TWO)
    probe = _design_probe(d, tmp_path / "probe")
    probe.reference(d.cone_v)
    errs = probe.errors(d.cone_v)
    assert {"wce@Y", "wce@Cb", "nerr"} <= set(errs) and errs["nerr"] == 0


def test_probe_reads_internal_wire(tmp_path, monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    d, _ = prepared(tmp_path, INTERNAL)
    probe = _design_probe(d, tmp_path / "probe")
    probe.reference(d.cone_v)
    errs = probe.errors(d.cone_v)
    assert {"wce@w", "wce@out", "nerr"} <= set(errs)


def test_search_limits_for_several_signals(tmp_path, monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    d, _ = prepared(tmp_path, TWO)
    limits, primary = _search_limits(d)
    assert primary == "nerr" and limits["wce@Y"] == 4 and limits["wce@Cb"] == 3 and limits["nerr"] == 1.0


def test_nerr_objective_and_limits():
    ev = GoalMixin()
    ev.limits = {"wce@Cb": 3.0, "nerr": 1.0}
    ev.base, ev.err_width = {"luts": 20}, 9
    ev.configure("lut_wce", "nerr")
    assert ev.base_objectives[1] == ERR_CAP
    rec = {"feasible": True, "cost": 1, "luts": 10, "errors": {"wce@Cb": 9.0, "nerr": 3.0}}
    assert ev.wce_fitness(rec) > 20 * 2


ASYNC = """module f(input clk, input rst_n, input [7:0] a, input [7:0] b, input [7:0] c, input [7:0] d,
  (* axc_relax, axc_bound = 4 *) output reg [8:0] Y, (* axc_relax, axc_bound = 3 *) output reg [8:0] Cb);
  always @(posedge clk or negedge rst_n)
    if (!rst_n) begin Y <= 0; Cb <= 0; end
    else begin Y <= a + b; Cb <= c + d; end
endmodule
"""


def test_search_costs_the_unexposed_shell(tmp_path, monkeypatch):
    from axfpga.explore.evaluate import ConeEvaluator
    from axfpga.estimator import FpgaEstimator
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    d, _ = prepared(tmp_path, ASYNC)
    probe = _design_probe(d, tmp_path / "probe")
    assert not probe.cost_shell_v.name.endswith("_exposed.v")
    est = FpgaEstimator(family="xc7", device="xc7z010")
    ev = ConeEvaluator(d.cone_v, d.cone_meta, tmp_path / "cone", est, {"wce@Y": 4.0}, probe=probe)
    both = tmp_path / "both.v"
    both.write_text(probe.cost_shell_v.read_text() + "\n" + d.cone_v.read_text())
    ref = est.evaluate_netlist(both, top_module="f", verify=False)
    assert ev.base["luts"] == ref["total_luts"] and ev.base["luts"] >= 9
