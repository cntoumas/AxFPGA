"""A relaxed internal wire must show up in the headline output port's error (the 47%-at-0.0-error doubt)."""

import shutil

import pytest

from tests.test_multi_signal_acceptance import prepared, variant

pytestmark = pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")

HIER = """module f(input [7:0] a, input [7:0] b, input [7:0] c,
  (* axc_relax, axc_bound = 40 *) output [9:0] out, (* axc_precise *) output [7:0] p);
  (* axc_relax, axc_bound = 100 *) wire [8:0] w;
  assign w = a + b;
  assign out = w + c;
  assign p = a ^ c;
endmodule
"""


def test_internal_trim_raises_output_error(tmp_path, monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    d, tools = prepared(tmp_path, HIER)
    exact = tools.measure(variant(tmp_path, HIER, "assign w = a + b;", "assign w = a + b;", "e.v"), "e")
    small = tools.measure(variant(tmp_path, HIER, "assign w = a + b;", "assign w = (a + b) & 9'h1fe;", "s.v"), "s")
    big = tools.measure(variant(tmp_path, HIER, "assign w = a + b;", "assign w = (a + b) & 9'h1c0;", "b.v"), "b")
    assert exact.per_point["out"]["wce"] == 0
    assert 0 < small.per_point["out"]["wce"] < big.per_point["out"]["wce"]
    assert big.per_point["out"]["mred"] > small.per_point["out"]["mred"] > 0
