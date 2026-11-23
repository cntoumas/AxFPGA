"""Yosys xilinx_dsp cascade bug on the iir_biquad Cone: the guard catches it and the fallback mapping is right."""

import shutil
import subprocess
from pathlib import Path

import pytest

from axfpga.config import yosys_cmd
from axfpga.dsp_guard import cascade_used, same_function
from axfpga.estimator import FpgaEstimator
from axfpga.explore.evaluate import remap

CONE = Path(__file__).parent / "data" / "dsp_cascade" / "iir_cone.v"
TOP = "iir_biquad_iir_biquad_axc_cone_0"

pytestmark = pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")


def _plain_remap(out: Path) -> Path:
    cmd = (f"read_verilog -sv {CONE}; hierarchy -check -auto-top; opt_clean -purge; opt -mux_undef -mux_bool -undriven -fine; "
           f"synth_xilinx -family xc7 -noiopad -run begin:check; opt_clean -purge; write_verilog -noattr {out}")
    subprocess.run(yosys_cmd() + ["-q", "-p", cmd], check=True, capture_output=True)
    return out


def test_unguarded_remap_drops_a_product(tmp_path):
    bad = _plain_remap(tmp_path / "bad.v")
    assert cascade_used(bad.read_text())
    assert same_function(CONE, bad, TOP, tmp_path / "g") is False


def test_guarded_remap_keeps_the_function(tmp_path, monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    out = remap(CONE, FpgaEstimator(family="xc7", device="xc7z010"), tmp_path / "remap.v")
    assert out == tmp_path / "remap.v"
    assert out.read_text().count("DSP48E1 #") == 5
    assert same_function(CONE, out, TOP, tmp_path / "g") is True


def test_dsp_level_sets_the_widest_dsp_use(monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    est = FpgaEstimator(family="xc7", device="xc7z010")
    full = est.evaluate_netlist(CONE, top_module=TOP)
    assert full["mapping_check"] in ("match", "fallback") and full["dsps"] == 5
    narrow = est.evaluate_netlist(CONE, top_module=TOP, dsp_level="nodsp")
    assert narrow["dsp_packing"] == "nodsp" and narrow["dsps"] == 0 and narrow["mapping_check"] == "not run"
