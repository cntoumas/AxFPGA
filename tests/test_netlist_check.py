"""Netlist check: bit-parallel simulation of mapped xc7 netlists, their errors, and the acceptance gate it feeds."""
from pathlib import Path

import numpy as np
import pytest

from axfpga.acceptance import PASSED, REJECTED, Acceptance, Measurement, Tools
from axfpga.estimator import FpgaEstimator
from axfpga.netsim import MappedNetlist, OutputSpec, check_errors
from axfpga.pipeline import _walk
from axfpga.quality.formats import NumberFormat

EXACT_V = """module t (input [5:0] a, input [4:0] b, output [10:0] y, output [6:0] z);
  assign y = a * b;
  assign z = a - b;
endmodule
"""
APPROX_V = EXACT_V.replace("assign y = a * b;", "assign y = (a * b) & 11'h7fc;")


def _mapped(tmp_path, name, text):
    src = tmp_path / f"{name}.v"
    src.write_text(text)
    j = tmp_path / f"{name}.json"
    FpgaEstimator(nodsp=True).evaluate_netlist(src, top_module="t", out_mapped_vlog=tmp_path / f"{name}_m.v",
                                               out_mapped_json=j, verify=False)
    return MappedNetlist(j, "t")


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    d = tmp_path_factory.mktemp("nets")
    return _mapped(d, "exact", EXACT_V), _mapped(d, "approx", APPROX_V)


def test_simulation_matches_the_operations(nets):
    exact, _ = nets
    x = np.arange(1 << 11, dtype=np.int64)
    a, b = x & 63, x >> 6
    out = exact.run({"a": a, "b": b})
    assert exact.luts > 0
    assert np.array_equal(out["y"], a * b)
    assert np.array_equal(out["z"], (a - b) & 127)


def test_errors_exhaustive_and_sampled(nets):
    exact, approx = nets
    y = OutputSpec("y", NumberFormat("u").bind(11))
    z = OutputSpec("z", NumberFormat("s").bind(7))
    full = check_errors(exact, approx, [y, z], max_bits=24)
    assert full["y"]["exhaustive"] and full["y"]["samples"] == 1 << 11 and full["y"]["check"] == "exhaustive 2^11"
    assert full["y"]["wce"] == 3.0 and full["z"]["wce"] == 0.0
    a, b = np.meshgrid(np.arange(64), np.arange(32))
    p = (a * b).ravel()
    assert full["y"]["med"] == pytest.approx(float((p & 3).mean()))
    part = check_errors(exact, approx, [y], max_bits=8, samples=5000)
    assert not part["y"]["exhaustive"] and part["y"]["samples"] == 5000 and part["y"]["wce"] <= 3.0


def _tools(netcheck):
    return Tools(synth=lambda t, v, j: {"total_luts": 5, "carry4": 0, "ffs": 0, "dsps": 0},
                 control_ok=lambda t: True,
                 measure=lambda t, k: Measurement({"wce": 2.0, "med": 1.0, "mred": 0.0}, {"value": 0.0}, [], [], outputs=[1]),
                 heldout=lambda t, o, k: ({"violations": []}, None), netcheck=netcheck)


def test_gate_rejects_a_sampled_pass_the_netlist_check_fails(tmp_path):
    nc = {"check": "exhaustive 2^22", "errors": {"O": {"wce": 4.0}}, "violations": ["WCE 4 > 3"], "ratio": 0.75}
    acc = Acceptance({"total_luts": 10, "carry4": 0, "ffs": 0, "dsps": 0}, _tools(lambda j: (nc, None)))
    a = acc.check(Path("top.v"), "cand", "raw", tmp_path, "k")
    assert a.outcome == REJECTED and a.gate == "netlist" and "exhaustive 2^22" in a.reason
    assert a.info["netlist_ratio"] == 0.75 and a.export()["netlist_check"]["violations"] == ["WCE 4 > 3"]
    over = acc.check(Path("top.v"), "cand", "raw", tmp_path, "k2", relaxed=True)
    assert over.outcome == PASSED and over.info["over_bound"] == ["netlist check: WCE 4 > 3"]
    skipped = Acceptance({"total_luts": 10, "carry4": 0, "ffs": 0, "dsps": 0}, _tools(lambda j: (None, "not run: x")))
    s = skipped.check(Path("top.v"), "cand", "raw", tmp_path, "k3")
    assert s.outcome == PASSED and s.export()["netlist_check"] == "not run: x"


def test_walk_scales_the_error_cap_after_a_netlist_reject(tmp_path):
    seen = []

    class Acc:
        def prove(self, a):
            a.outcome = "accepted"
            return a

    def check(row, i):
        seen.append(row["errors"]["wce"])
        a = Acceptance({"total_luts": 10, "carry4": 0, "ffs": 0, "dsps": 0}, _tools(
            lambda j: ({"check": "c", "errors": {}, "violations": ["v"], "ratio": 0.9}, None) if row["errors"]["wce"] > 90
            else ({"check": "c", "errors": {}, "violations": [], "ratio": 1.0}, None)))
        return a.check(Path("t.v"), "c", "raw", tmp_path, f"k{i}")

    rows = [{"errors": {"wce": w}} for w in (100, 95, 89, 60)]
    a, out = _walk(rows, check, Acc(), 12, "wce")
    assert seen == [100, 89] and a is not None and out["passed"]
