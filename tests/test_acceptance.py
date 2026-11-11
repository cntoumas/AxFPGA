"""Acceptance gates on fake tools: order, reject reasons, savings rule and proof policy."""
from pathlib import Path

import pytest

from axfpga.acceptance import ACCEPTED, PASSED, REJECTED, Acceptance, Measurement, Tools, cost, saves

EXACT = {"estimated_lcs": 100, "total_luts": 80, "dsps": 2}


def _res(lcs=90, luts=70, dsps=2):
    return {"estimated_lcs": lcs, "total_luts": luts, "dsps": dsps}


def _tools(calls, res=None, control=True, violations=(), heldout=(), proof=("PROVEN", "PROVEN")):
    def synth(top, map_v, map_j):
        calls.append("synth")
        return res or _res()

    def control_ok(top):
        calls.append("control")
        return control

    def measure(top, key):
        calls.append("measure")
        return Measurement({"wce": 3.0, "med": 1.0, "mred": 0.01}, {"value": 1.0}, list(violations), [], outputs=[1])

    def held(top, out, key):
        calls.append("heldout")
        return {"violations": list(heldout)}, None

    def prove(top, cone):
        calls.append("prove")
        return proof

    return Tools(synth=synth, control_ok=control_ok, measure=measure, heldout=held, prove=prove)


def _check(tmp_path, **kw):
    calls = []
    acc = Acceptance(EXACT, _tools(calls, **kw))
    return acc, acc.check(Path("top.v"), "cand", "raw", tmp_path, "k"), calls


def test_cost_weights_dsp_blocks():
    assert cost(_res(32, 0, 26)) < cost(_res(1229, 1200, 0))


@pytest.mark.parametrize("res, ok", [
    (_res(90, 70, 2), True),            # fewer Logic Cells
    (_res(100, 79, 2), True),           # fewer LUTs at the same Logic Cells
    (_res(100, 80, 2), False),          # nothing saved
    (_res(110, 90, 1), True),           # one DSP block traded for 10 Logic Cells
    (_res(130, 110, 1), False),         # ... but not for 30
    (_res(10, 10, 3), False),           # more DSP blocks is never a saving
])
def test_savings_rule(res, ok):
    assert saves(res, EXACT) is ok


def test_all_gates_pass_in_order(tmp_path):
    acc, a, calls = _check(tmp_path)
    assert a.outcome == PASSED and calls == ["synth", "control", "measure", "heldout"]
    assert acc.prove(a).outcome == ACCEPTED and a.formal_control == "PROVEN"
    assert a.export()["outcome"] == ACCEPTED and "gate" not in a.export()


def test_no_savings_stops_before_simulation(tmp_path):
    _, a, calls = _check(tmp_path, res=_res(100, 80, 2))
    assert (a.outcome, a.gate, calls) == (REJECTED, "savings", ["synth"])
    assert a.reason.startswith("no top-level savings")


def test_more_dsp_blocks_is_a_savings_reject(tmp_path):
    _, a, _ = _check(tmp_path, res=_res(10, 10, 3))
    assert a.gate == "savings" and a.reason.startswith("uses more DSP blocks")


def test_control_and_quality_failures_are_reported_together(tmp_path):
    _, a, calls = _check(tmp_path, control=False, violations=["WCE 9 > 4"])
    assert a.gate == "control" and a.reason == "control outputs corrupted; WCE 9 > 4"
    assert "heldout" not in calls and a.err_ok is False


def test_quality_reject(tmp_path):
    _, a, _ = _check(tmp_path, violations=["WCE 9 > 4"])
    assert (a.gate, a.reason) == ("quality", "WCE 9 > 4")


def test_heldout_reject(tmp_path):
    _, a, _ = _check(tmp_path, heldout=["WCE 7 > 4"])
    assert a.gate == "held-out" and a.reason == "held-out stream: WCE 7 > 4"


@pytest.mark.parametrize("proof, outcome", [(("PROVEN", "PROVEN"), ACCEPTED), (("PROVEN", "TIMEOUT"), ACCEPTED),
                                            (("FALSIFIED", "PROVEN"), REJECTED), (("PROVEN", "FALSIFIED"), REJECTED)])
def test_proof_policy(tmp_path, proof, outcome):
    acc, a, _ = _check(tmp_path, proof=proof)
    assert acc.prove(a).outcome == outcome
    assert (a.gate == "proof") is (outcome == REJECTED)
