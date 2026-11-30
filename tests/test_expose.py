"""Simulation-only exposure of measured points: internal wires and Cone ports become extra top outputs."""

import random
import shutil

import pytest

from axfpga.activity_power import run_vector_sim
from axfpga.cone_extractor import ConeExtractor
from axfpga.expose import expose_cone_ports, expose_wires, port_name

pytestmark = pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")

SUB = """module sub(input [7:0] a, input [7:0] b, output [8:0] y);
  wire [8:0] w;
  assign w = a + b;
  assign y = w ^ 9'h1;
endmodule
module top(input [7:0] a, input [7:0] b, output [8:0] y);
  sub u0(.a(a), .b(b), .y(y));
endmodule
"""

FALLBACK = """module f(input [7:0] a, input [7:0] b, input [7:0] d, input [7:0] e, output [16:0] out);
  (* axc_relax, axc_bound = 8 *) wire [8:0] w;
  assign w = a + b;
  assign out = w + d * e;
endmodule
"""

REG = """module f(input clk, input [7:0] a, input [7:0] b, input [7:0] c, output reg [9:0] out);
  (* axc_relax, axc_bound = 8 *) reg [8:0] w;
  always @(posedge clk) begin
    w <= a + b;
    out <= w + c;
  end
endmodule
"""


def vecs(n, names, seed=1):
    rnd = random.Random(seed)
    return [{k: rnd.getrandbits(8) for k in names} for _ in range(n)]


def sim(src, top, ins, outs, vectors, work, clk=None):
    return run_vector_sim([src], top=top, inputs=ins, outputs=outs, vectors=vectors, work_dir=work, clk=clk,
                          use_cache=False)["outputs"]


def test_port_name():
    assert port_name("u0.w") == "axm_u0_w"


def test_expose_wires_reads_internal_value(tmp_path):
    src = tmp_path / "top.v"
    src.write_text(SUB)
    out = expose_wires(src, "top", {"u0.w": "u0.w"}, tmp_path / "top.v")
    assert out.name.endswith("_exposed.v")
    v = vecs(50, ["a", "b"])
    rows = sim(out, "top", [("a", 8), ("b", 8)], [("y", 9), ("axm_u0_w", 9)], v, tmp_path / "s")
    assert [r["axm_u0_w"] for r in rows] == [x["a"] + x["b"] for x in v]


def _extract(tmp_path, src):
    v = tmp_path / "f.v"
    v.write_text(src)
    meta = ConeExtractor(v, top_module="f").extract_safe_cone(
        out_submod_path=tmp_path / "c.v", out_top_path=tmp_path / "t.v", out_meta_path=tmp_path / "m.json")
    both = tmp_path / "both.v"
    both.write_text((tmp_path / "t.v").read_text() + "\n" + (tmp_path / "c.v").read_text())
    w = next(s for s in meta["relaxed_signals"] if s["kind"] == "internal")
    return v, both, meta["submodule_module"], w


def test_expose_cone_ports_matches_wire(tmp_path):
    rtl, both, cone, w = _extract(tmp_path, FALLBACK)
    by_port = expose_cone_ports(both, "f", cone, {"w": w["cone_ports"][0]}, tmp_path / "both.v")
    by_name = expose_wires(rtl, "f", {"w": "w"}, tmp_path / "rtl.v")
    assert by_port.name.endswith("_exposed.v")
    v = vecs(60, ["a", "b", "d", "e"])
    ins = [("a", 8), ("b", 8), ("d", 8), ("e", 8)]
    a = sim(by_port, "f", ins, [("axm_w", 9)], v, tmp_path / "s1")
    b = sim(by_name, "f", ins, [("axm_w", 9)], v, tmp_path / "s2")
    assert [r["axm_w"] for r in a] == [r["axm_w"] for r in b] == [x["a"] + x["b"] for x in v]


def test_registered_point_aligns(tmp_path):
    rtl, both, cone, w = _extract(tmp_path, REG)
    assert w["cone_ports"] == []                        # driven by a flip-flop in the shell, read there by name
    by_port = expose_wires(both, "f", {"w": "w"}, tmp_path / "both.v")
    by_name = expose_wires(rtl, "f", {"w": "w"}, tmp_path / "rtl.v")
    v = vecs(60, ["a", "b", "c"])
    ins = [("a", 8), ("b", 8), ("c", 8)]
    a = sim(by_port, "f", ins, [("axm_w", 9)], v, tmp_path / "s1", clk="clk")
    b = sim(by_name, "f", ins, [("axm_w", 9)], v, tmp_path / "s2", clk="clk")
    assert a == b
