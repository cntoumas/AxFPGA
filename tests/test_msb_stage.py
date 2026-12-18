"""Exact msb stage: range OR -> depth, held-out give-back, a trimmed Cone that simulates like the exact one."""

import shutil
from pathlib import Path

import pytest

from axfpga.explore import msb_stage as msb
from axfpga.explore.techniques import JointTechnique

SITES = [{"id": "wire@a", "kind": "wire", "y_width": 16, "ops": ["wire", "msb"]},
         {"id": "wire@p0.x+wire@p1.x", "kind": "wire", "y_width": 8, "ops": ["wire", "msb"],
          "members": ["wire@p0.x", "wire@p1.x"]},
         {"id": "wire@full", "kind": "wire", "y_width": 4, "ops": ["wire", "msb"]},
         {"id": "mul@m", "kind": "mul", "y_width": 16, "ops": ["trunc"]}]


def test_or_values_skips_reset_rows():
    rows = [{"pa": 0xFFFF}, {"pa": 3}, {"pa": 8}]
    assert msb.or_values(rows, {"a": "pa"}, skip=1) == {"a": 11}


def test_trim_depths_keep_every_set_bit_and_tie_members():
    ors = {"a": 0x00F0, "p0.x": 0x03, "p1.x": 0x10, "full": 0xF}
    d = msb.trim_depths(msb.msb_sites(SITES), ors)
    assert d == {"wire@a": 8, "wire@p0.x+wire@p1.x": 3}        # a: bits 15..8 never set; tied: OR of both members
    assert msb.trim_depths(msb.msb_sites(SITES), {"a": 0}) == {"wire@a": 15}   # a wire stays at least one bit wide


def test_give_back_only_what_the_other_stream_needs():
    depths = {"wire@a": 8, "wire@p0.x+wire@p1.x": 3}
    new, given = msb.give_back(depths, SITES, {"a": 0x0300, "p0.x": 0x1})
    assert new == {"wire@a": 6, "wire@p0.x+wire@p1.x": 3} and given == {"wire@a": 2}
    assert msb.genome(new)["wire@a"] == {"op": "msb", "k": 6, "comp": "zero"}


def test_sweep_tries_heavy_sites_at_both_depths_first():
    sites = [{"id": f"wire@w{i}", "kind": "wire", "y_width": 8, "ops": ["wire", "msb"], "max_k": 7, "max_msb": 7,
              "weight": w} for i, w in enumerate((1, 50, 9))]
    t = JointTechnique(sites, Path("unused.v"), "m", None, only=["msb"])
    first = [(next(iter(g)), next(iter(g.values()))["k"]) for g in t.single_site_genomes()[:4]]
    assert first == [("wire@w1", 1), ("wire@w1", 4), ("wire@w2", 1), ("wire@w2", 4)]


CONE = """module cone(input [7:0] a, input [7:0] b, output [15:0] p);
  assign p = a * b;
endmodule
"""


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")
def test_trimmed_cone_is_exact_on_its_stream(tmp_path):
    from axfpga.activity_power import run_vector_sim
    src = tmp_path / "cone.v"
    src.write_text(CONE)
    vecs = [{"a": i % 16, "b": (7 * i) % 256} for i in range(200)]     # a never sets its upper 4 bits
    sites = [{"id": "wire@a", "kind": "wire", "y_width": 8, "ops": ["wire", "msb"]}]
    depths = msb.trim_depths(sites, {"a": msb.or_values(vecs, {"a": "a"})["a"]})
    assert depths == {"wire@a": 4}
    cut = msb.apply_to_cone(src, "cone", msb.genome(depths), tmp_path / "out")
    kw = dict(top="cone", inputs=[("a", 8), ("b", 8)], outputs=[("p", 16)], work_dir=tmp_path / "sim", use_cache=False)
    exact = run_vector_sim([src], vectors=vecs, tag="e", **kw)["outputs"]
    trimmed = run_vector_sim([cut], vectors=vecs, tag="t", **kw)["outputs"]
    assert trimmed == exact
    wide = [{"a": 200, "b": 3}]
    assert run_vector_sim([cut], vectors=wide, tag="w", **kw)["outputs"] != run_vector_sim([src], vectors=wide, tag="we", **kw)["outputs"]


def test_precise_cone_input_takes_only_the_range_trim(tmp_path):
    from axfpga.operators import core
    from axfpga.explore.ops import list_sites
    src = tmp_path / "c.v"
    src.write_text("module c(input [7:0] a, (* axc_precise *) input [7:0] fb, output [8:0] y);\n"
                   "  assign y = a + fb;\nendmodule\n")
    _, m = core.load(str(src), "c")
    ops = {s["id"]: s["ops"] for s in list_sites(m, "y") if s["kind"] == "wire"}
    assert ops == {"wire@a": ["wire", "msb"], "wire@fb": ["msb"]}


def test_expose_existing_keeps_new_ports(tmp_path):
    from axfpga.expose import expose_existing, port_name
    from axfpga.activity_power import run_vector_sim
    src = tmp_path / "t.v"
    src.write_text("module sub(input [3:0] a, output [4:0] y); wire [4:0] s = a + 1; assign y = s; endmodule\n"
                   "module t(input [3:0] a, output [4:0] y); sub u(.a(a), .y(y)); endmodule\n")
    out, found = expose_existing(src, "t", {"u.s": "u.s", "u.nope": "u.nope"}, tmp_path / "x.v")
    assert found == {"u.s": 5}
    kw = dict(top="t", inputs=[("a", 4)], outputs=[(port_name("u.s"), 5)], work_dir=tmp_path / "sim", use_cache=False)
    rows = run_vector_sim([out], vectors=[{"a": 3}, {"a": 15}], tag="x", **kw)["outputs"]
    assert [r[port_name("u.s")] for r in rows] == [4, 16]


def test_exact_wires_hold_their_driver_and_take_only_msb(tmp_path, monkeypatch):
    from axfpga.operators import core
    from axfpga.explore.ops import list_sites
    src = tmp_path / "c.v"
    src.write_text("module c(input [7:0] a, input [7:0] b, input [8:0] acc, output [9:0] y);\n"
                   "  wire [8:0] \\pe.sum = a + b;\n  wire \\pe.greater = a > b;\n"
                   "  wire [9:0] \\fb.sum = \\pe.sum + acc;\n  assign y = \\pe.greater ? \\fb.sum : 10'd0;\nendmodule\n")
    _, m = core.load(str(src), "c")
    free = {s["id"]: s for s in list_sites(m, "y")}
    monkeypatch.setenv("AXFPGA_EXACT_WIRES", "fb.sum,greater")
    held = {s["id"]: s for s in list_sites(m, "y")}
    assert sum(s["kind"] == "add" for s in free.values()) == 2 and sum(s["kind"] == "cmp" for s in free.values()) == 1
    assert sum(s["kind"] == "add" for s in held.values()) == 1 and not any(s["kind"] == "cmp" for s in held.values())
    assert held["wire@pe.sum"]["ops"] == ["wire", "msb"] and held["wire@fb.sum"]["ops"] == ["msb"]
    assert free["wire@fb.sum"]["ops"] == ["wire", "msb"]
    monkeypatch.setenv("AXFPGA_EXACT_WIRES", "")
    monkeypatch.setenv("AXFPGA_EXACT_KINDS", "cmp")
    assert [s["kind"] for s in list_sites(m, "y") if s["kind"] in ("add", "cmp")] == ["add", "add"]
