"""Functional BRAM models: Yosys-mapped ROMs and RAMs simulate like their RTL."""

import shutil

import pytest

from axfpga.dsp_guard import same_function
from axfpga.estimator import FpgaEstimator

pytestmark = pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")

ROM = """
module rom(input clk, input [10:0] a, input [10:0] b, output reg [17:0] q, output reg [8:0] r);
  reg [17:0] t [0:2047];
  reg [8:0] s [0:2047];
  integer i;
  initial for (i = 0; i < 2048; i = i + 1) begin t[i] = (i * 2654435761) >> 7; s[i] = i * 37 + 5; end
  always @(posedge clk) begin q <= t[a]; r <= s[b]; end
endmodule
"""

RAM = """
module ram(input clk, input we, input [9:0] wa, input [9:0] ra, input [35:0] d, output reg [35:0] q);
  reg [35:0] m [0:1023];
  integer i;
  initial for (i = 0; i < 1024; i = i + 1) m[i] = 0;
  always @(posedge clk) begin
    if (we) m[wa] <= d;
    q <= m[ra];
  end
endmodule
"""


@pytest.mark.parametrize("src, top", [(ROM, "rom"), (RAM, "ram")])
def test_mapped_bram_matches_rtl(tmp_path, monkeypatch, src, top):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    rtl = tmp_path / f"{top}.v"
    rtl.write_text(src)
    mapped = tmp_path / f"{top}_mapped.v"
    res = FpgaEstimator(family="xc7", device="xc7z010").evaluate_netlist(rtl, top_module=top, out_mapped_vlog=mapped,
                                                                          verify=False)
    assert res["brams"] >= 1
    assert same_function(rtl, mapped, top, tmp_path / "g") is True
