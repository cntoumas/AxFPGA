"""Relaxed-signal kinds, fallback outputs and measured Cone ports in the extractor."""

from pathlib import Path

from axfpga.cone_extractor import ConeExtractor
from axfpga.cone_interface import parse_cone_interface

FALLBACK = """module f(input [7:0] a, input [7:0] b, input [7:0] d, input [7:0] e, output [16:0] out);
  (* axc_relax, axc_bound = 8 *) wire [8:0] w;
  assign w = a + b;
  assign out = w + d * e;
endmodule
"""

PRECISE = """module f(input [7:0] a, input [7:0] b, input [7:0] d, input [7:0] e, output [16:0] out,
                (* axc_precise *) output [8:0] p);
  (* axc_relax, axc_bound = 8 *) wire [8:0] w;
  assign w = a + b;
  assign out = w + d * e;
  assign p = w;
endmodule
"""

REGION = """module f(input [7:0] a, input [7:0] b, input [7:0] c, (* axc_relax, axc_bound = 4 *) output [9:0] out);
  (* axc_relax *) wire [8:0] w;
  assign w = a + b;
  assign out = w + c;
endmodule
"""

TWO = """module sub(input [7:0] a, input [7:0] b, output [8:0] y);
  (* axc_relax, axc_bound = 3 *) wire [8:0] w;
  assign w = a + b;
  assign y = w;
endmodule
module f(input [7:0] a, input [7:0] b, input [7:0] c, output [9:0] out);
  wire [8:0] y0, y1;
  sub u0(.a(a), .b(b), .y(y0));
  sub u1(.a(b), .b(c), .y(y1));
  assign out = y0 + y1;
endmodule
"""


def extract(tmp_path: Path, src: str):
    v = tmp_path / "f.v"
    v.write_text(src)
    return ConeExtractor(v, top_module="f").extract_safe_cone(
        out_submod_path=tmp_path / "c.v", out_top_path=tmp_path / "t.v", out_meta_path=tmp_path / "m.json")


def kinds(meta):
    return {s["wire"]: s["kind"] for s in meta["relaxed_signals"]}


def test_bounded_internal_wire_makes_fallback_output(tmp_path):
    meta = extract(tmp_path, FALLBACK)
    assert kinds(meta) == {"w": "internal", "out": "fallback"}
    fb = next(s for s in meta["relaxed_signals"] if s["kind"] == "fallback")
    assert fb["bound"] is None
    assert meta["cell_types"].get("$add") == 1 and "$mul" not in meta["cell_types"]


def test_precise_output_wins_over_fallback(tmp_path):
    meta = extract(tmp_path, PRECISE)
    assert meta["status"] == "TAINTED_EMPTY_SAFE_SET"
    assert "p" not in {s["wire"] for s in meta["relaxed_signals"] if s.get("kind") == "fallback"}


def test_unbounded_internal_wire_is_region(tmp_path):
    meta = extract(tmp_path, REGION)
    assert kinds(meta) == {"w": "region", "out": "output"}


def test_internal_wire_in_two_instances(tmp_path):
    meta = extract(tmp_path, TWO)
    internal = sorted(s["wire"] for s in meta["relaxed_signals"] if s["kind"] == "internal")
    assert internal == ["u0.w", "u1.w"]
    assert all(len(s["cone_ports"]) == 1 for s in meta["relaxed_signals"] if s["kind"] == "internal")


def test_measured_wire_is_cone_port(tmp_path):
    meta = extract(tmp_path, FALLBACK)
    w = next(s for s in meta["relaxed_signals"] if s["kind"] == "internal")
    outs = parse_cone_interface(tmp_path / "c.v")["outputs"]
    assert w["cone_ports"][0] in outs


SPLIT = """module tab_lut(input [8:0] i, output [7:0] o);
  assign o = i[7:0] ^ 8'h5a;
endmodule
module f(input [7:0] a, input [7:0] b, input [7:0] c, input [7:0] d, (* axc_relax, axc_bound = 4 *) output [23:0] y);
  wire [7:0] t;
  tab_lut u(.i(a + b), .o(t));
  assign y = {t, c * d};
endmodule
"""

TWO_OUT = """module f(input [7:0] a, input [7:0] b, input [7:0] c, input [7:0] d,
                (* axc_relax, axc_bound = 4 *) output [8:0] y, (* axc_relax, axc_bound = 9 *) output [15:0] z);
  assign y = a + b;
  assign z = c * d;
endmodule
"""


def test_two_relaxed_outputs_share_one_cone(tmp_path):
    meta = extract(tmp_path, TWO_OUT)
    assert len(meta["cones"]) == 1 and meta["parts"] == 2
    assert "$add" in meta["cell_types"] and "$mul" in meta["cell_types"]


def test_single_signal_split_by_a_table_is_one_cone(tmp_path):
    meta = extract(tmp_path, SPLIT)
    assert len(meta["cones"]) == 1 and meta["parts"] == 2


REGION_AND_FALLBACK = """module f(input [7:0] a, input [7:0] b, input [7:0] c, input [7:0] d, output [16:0] out);
  (* axc_relax, axc_bound = 3 *) wire [8:0] w;
  (* axc_relax *) wire [15:0] r;
  assign w = a + b;
  assign r = c * d;
  assign out = w + r;
endmodule
"""


def test_fallback_does_not_free_an_unbounded_region(tmp_path):
    meta = extract(tmp_path, REGION_AND_FALLBACK)
    assert "$mul" not in meta["cell_types"] and meta["cell_types"].get("$add") == 1
