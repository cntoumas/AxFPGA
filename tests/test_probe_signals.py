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
