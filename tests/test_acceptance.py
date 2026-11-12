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


def _walk_setup(tmp_path, verdicts, proofs=None):
    """Points p0..pn with errors 8, 6, 4, 2, 1; verdicts[i] is the gate that rejects point i (None passes)."""
    from axfpga.acceptance import Attempt
    from axfpga.pipeline import _walk
    rows = [{"name": f"p{i}", "errors": {"wce": e}} for i, e in enumerate((8, 6, 4, 2, 1))]
    proofs = proofs or {}
    acc = Acceptance(EXACT, Tools(synth=None, control_ok=None, measure=None,
                                  prove=lambda top, cone: proofs.get(top.name, ("PROVEN", "PROVEN"))))
    seen = []

    def check(row, i):
        seen.append(row["name"])
        a = Attempt(row["name"], "raw", Path(row["name"]), tmp_path / "m.v", tmp_path / "m.json")
        gate = verdicts.get(row["name"])
        if gate:
            return a.reject(gate, f"{gate} failed")
        a.outcome = PASSED
        return a

    return lambda tries=5: _walk(rows, check, acc, tries, "wce"), seen


def test_walk_takes_the_first_point_that_passes(tmp_path):
    walk, seen = _walk_setup(tmp_path, {})
    a, out = walk()
    assert a.candidate == "p0" and a.outcome == ACCEPTED and seen == ["p0"] and out["passed"]


def test_walk_halves_the_error_after_a_quality_failure(tmp_path):
    walk, seen = _walk_setup(tmp_path, {"p0": "quality"})
    a, _ = walk()
    assert seen == ["p0", "p2"] and a.candidate == "p2"          # p1 (error 6) is above half of 8


def test_walk_halves_the_error_after_a_falsified_proof(tmp_path):
    walk, seen = _walk_setup(tmp_path, {}, proofs={"p0": ("PROVEN", "FALSIFIED")})
    a, out = walk()
    assert seen == ["p0", "p2"] and a.candidate == "p2"          # p1 (error 6) is above half of 8
    assert out["reasons"] == ["formal control=PROVEN, WCE=FALSIFIED"]


def test_walk_never_rechecks_the_error_of_a_falsified_point(tmp_path):
    walk, seen = _walk_setup(tmp_path, {}, proofs={f"p{i}": ("PROVEN", "FALSIFIED") for i in range(4)})
    a, out = walk()
    assert seen == ["p0", "p2", "p3", "p4"] and a.candidate == "p4"    # errors 8, 4, 2, 1: each at most half of the last


def test_walk_moves_to_the_next_point_after_no_savings(tmp_path):
    walk, seen = _walk_setup(tmp_path, {"p0": "savings"})
    a, out = walk()
    assert seen == ["p0", "p1"] and a.candidate == "p1" and out["reasons"] == ["savings failed"]


def test_walk_stops_after_the_allowed_tries(tmp_path):
    walk, seen = _walk_setup(tmp_path, {f"p{i}": "savings" for i in range(5)})
    a, out = walk(tries=3)
    assert a is None and seen == ["p0", "p1", "p2"] and out["tries"] == 3 and not out["passed"]


@pytest.mark.parametrize("goal, res, ok", [
    ("timing", {"estimated_lcs": 100, "total_luts": 80, "dsps": 2, "logic_levels": 5}, True),     # shallower, same area
    ("timing", {"estimated_lcs": 101, "total_luts": 80, "dsps": 2, "logic_levels": 3}, False),    # never at more area
    ("timing", {"estimated_lcs": 100, "total_luts": 80, "dsps": 2, "logic_levels": 9}, False),
    ("power", {"estimated_lcs": 100, "total_luts": 80, "dsps": 2, "logic_levels": 9}, True),
    ("area", {"estimated_lcs": 100, "total_luts": 80, "dsps": 2, "logic_levels": 5}, False),
])
def test_first_gate_follows_the_goal(goal, res, ok):
    from axfpga.acceptance import improves
    assert improves(res, dict(EXACT, logic_levels=9), goal) is ok
