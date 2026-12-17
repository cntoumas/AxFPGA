"""scripts/koios_share.py: instance counting, share arithmetic and the markdown table (no synthesis)."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("pyosys")
_spec = importlib.util.spec_from_file_location("koios_share", Path(__file__).resolve().parent.parent / "scripts" / "koios_share.py")
ks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ks)

FAKE = """
module pe(input clk, input [7:0] a, output [7:0] y); assign y = a * a; endmodule
module mm #(parameter N = 2) (input clk, input [7:0] a, output [7:0] y);
  wire [7:0] t;
  pe p0 (.clk(clk), .a(a), .y(t));
  pe p1 (clk, t, y);
endmodule
// mm commented (.a(a));
module top(input clk, input [7:0] a, output [7:0] y, z, w);
  mm #(.N(4)) u0 (.clk(clk), .a(a), .y(y));
  mm u1 (.clk(clk), .a(a), .y(z));
  /* mm u9 (.clk(clk)); */
  always @(posedge clk) begin end
  mm u2 (.clk(clk), .a(a), .y(w));
endmodule
"""


def test_count_instances():
    assert ks.count_instances(FAKE, "top", "mm") == 3
    assert ks.count_instances(FAKE, "top", "pe") == 6
    assert ks.count_instances(FAKE, "mm", "pe") == 2
    assert ks.count_instances(FAKE, "top", "top") == 1


def test_share_figures():
    f = ks.share_figures(total_lut=100_000, cone_lut=8_000, instances=7)
    assert f["share_pct"] == 56.0 and f["required_in_cone_pct"] == pytest.approx(14.29, abs=0.01) and f["reachable"]
    f = ks.share_figures(total_lut=100_000, cone_lut=10_000, instances=1)
    assert f["required_in_cone_pct"] == 80.0 and not f["reachable"]
    f = ks.share_figures(total_lut=100, cone_lut=0, instances=3)
    assert f["required_in_cone_pct"] is None and not f["reachable"]


def test_markdown_no_logic_cells():
    res = {k: 1 for k, _ in ks.RES}
    row = {"id": "fake", "instances": 2, "modes": {"nodsp": dict(device="xc7z020", fits=True, total=res, cone=res,
                                                                   **ks.share_figures(10, 4, 2))}}
    md = ks.markdown([row], pending=["other"])
    assert "| fake | nodsp | xc7z020 (yes)" in md and "80.0%" in md and "pending skylla" in md
    assert "Logic Cell" not in md and "LC" not in md.split("|")
