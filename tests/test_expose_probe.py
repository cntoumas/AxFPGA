"""The one-session probe exposure simulates like the flat shell read back and exposed."""

import random
import shutil

import pytest

from axfpga.activity_power import run_vector_sim
from axfpga.explore.probe import write_probe_shell
from axfpga.expose import expose_probe_design, expose_probe_shell, port_name

CONE = "module cone(input [3:0] a, input [3:0] b, output [4:0] s);\n  assign s = a + b;\nendmodule\n"
TOP = ("module top(input clk, input rst, input [3:0] a, output reg [5:0] y);\n"
       "  reg [3:0] r; reg [3:0] mem [0:3]; reg [1:0] p; wire [4:0] s; wire [5:0] t = s + mem[p];\n"
       "  cone u(.a(a), .b(r), .s(s));\n"
       "  always @(posedge clk) begin\n    if (rst) begin r <= 0; y <= 0; p <= 0; end\n"
       "    else begin r <= a; y <= t; mem[p] <= a; p <= p + 1; end\n  end\nendmodule\n")


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog missing")
def test_probe_design_matches_flat_shell(tmp_path):
    cone_v, top_v = tmp_path / "cone.v", tmp_path / "top.v"
    cone_v.write_text(CONE)
    top_v.write_text(CONE + TOP)
    ports, names = {"cs": "s"}, {"t": "t"}
    shell = write_probe_shell(top_v, "top", "cone", tmp_path / "probe_shell.v")
    old = expose_probe_shell(shell, cone_v, "top", "cone", ports, names, tmp_path / "old.v")
    new = expose_probe_design(top_v, "top", "cone", ports, names, tmp_path / "new.v")
    assert "module cone" not in new.read_text()
    rnd = random.Random(1)
    vecs = [{"a": rnd.randrange(16)} for _ in range(40)]
    kw = dict(top="top", inputs=[("a", 4)], outputs=[("y", 6), (port_name("cs"), 5), (port_name("t"), 6)],
              vectors=vecs, clk="clk", rst="rst", use_cache=False)
    a = run_vector_sim([old, cone_v], work_dir=tmp_path / "so", tag="o", **kw)["outputs"]
    b = run_vector_sim([new, cone_v], work_dir=tmp_path / "sn", tag="n", **kw)["outputs"]
    assert a == b and any(r[port_name("t")] for r in a)
