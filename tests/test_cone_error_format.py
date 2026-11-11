"""Cone error is measured on the decoded value of an explicit axc_format."""

import json
import shutil
from pathlib import Path

import pytest

from axfpga.cone_interface import parse_cone_interface
from axfpga.estimator import FpgaEstimator
from axfpga.explore.evaluate import DSP_LC_WEIGHT, ConeEvaluator, error_metrics, remap

needs_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")

CONE = "module cone(a, y);\n  input [15:0] a;\n  output [15:0] y;\n  assign y = a;\nend" + "module\n"


def _meta(tmp_path, fmt):
    q = {"format": fmt} if fmt else {}
    m = {"relaxed_signals": [{"wire": "y", "width": 16, "quality": q}]}
    p = tmp_path / "meta.json"
    p.write_text(json.dumps(m))
    return p


def _cone(tmp_path, name, expr):
    p = tmp_path / f"{name}.v"
    p.write_text(f"module cone(a, y);\n  input [15:0] a;\n  output [15:0] y;\n  assign y = {expr};\nendmodule\n")
    return p


@pytest.mark.parametrize("fmt, kind, width, frac", [("s16", "s", 16, 0), ("sm16q9", "sm", 16, 9), ("u", "u", 16, 0), ("u8", "u", 8, 0)])
def test_interface_reports_explicit_format(tmp_path, fmt, kind, width, frac):
    iface = parse_cone_interface(_cone(tmp_path, "c", "a"), _meta(tmp_path, fmt))
    assert iface["relaxed_format"] == {"kind": kind, "width": width, "frac": frac}


def test_interface_without_format_keeps_legacy(tmp_path):
    iface = parse_cone_interface(_cone(tmp_path, "c", "a"), _meta(tmp_path, None))
    assert iface["relaxed_format"] is None


def _wce(tmp_path, fmt, exact_expr, approx_expr, stim_vals):
    """WCE of the approximate cone over the exhaustive 16-bit stimulus (it contains ``stim_vals``)."""
    exact, approx = _cone(tmp_path, "exact", exact_expr), _cone(tmp_path, "approx", approx_expr)
    ev = ConeEvaluator(exact, _meta(tmp_path, fmt), tmp_path / "run", FpgaEstimator(family="xc7", device="xc7z010"), {})
    return error_metrics(ev.exact_vals, ev._simulate(approx, "approx"), ev.fmt_width)


@needs_iverilog
def test_signed_format_error_is_the_decoded_difference(tmp_path):
    # exact 0x7FFF (+32767) against approx 0x8000 (-32768 in s16): decoded error 65535; read as unsigned words it is 1.
    (tmp_path / "f").mkdir()
    (tmp_path / "g").mkdir()
    approx = "(a == 16'h7FFF) ? 16'h8000 : a"
    assert _wce(tmp_path / "f", "s16", "a", approx, [0x7FFF, 5])["wce"] == 65535.0
    assert _wce(tmp_path / "g", None, "a", approx, [0x7FFF, 5])["wce"] == 1.0


@needs_iverilog
@pytest.mark.parametrize("fmt", [None, "u16", "s16"])
def test_error_of_a_candidate_above_the_exact_value_is_its_difference(tmp_path, fmt):
    (tmp_path / "x").mkdir()
    assert _wce(tmp_path / "x", fmt, "a", "(a == 16'd5) ? 16'd9 : a", [5, 100])["wce"] == 4.0
    (tmp_path / "y").mkdir()
    assert _wce(tmp_path / "y", fmt, "a", "(a == 16'd5) ? 16'd2 : a", [5, 100])["wce"] == 3.0


@needs_iverilog
def test_sign_magnitude_format_error_is_the_decoded_difference(tmp_path):
    (tmp_path / "f").mkdir()
    # -0 (0x8000) against +0: decoded error 0; mag 3 negative against positive: error 6
    r = _wce(tmp_path / "f", "sm16q9", "a", "(a == 16'd0) ? 16'h8000 : (a == 16'd3) ? 16'h8003 : a", [0, 3, 9])
    assert r["wce"] == 6.0


def test_dsp_weighted_cost_never_prefers_logic_over_dsp_blocks():
    """A LUT-mapped candidate of a DSP cone (no DSP, +1200 LC) must not look cheaper than the DSP cone, while a candidate"""
    def cost(lcs, dsps):
        return lcs + DSP_LC_WEIGHT * dsps
    assert cost(1229, 0) > cost(32, 26)                      # fft64: 26 DSP blocks + 32 LC against a 1229-LC soft version
    assert cost(80, 1) < cost(71, 4)                         # multiplier 32b: narrowed to one block for a few more LC
    assert cost(300, 0) > cost(71, 4)                        # ... but not by swapping them for 300 LC of logic


@pytest.mark.parametrize("nodsp, expect_dsp", [(False, True), (True, False)])
def test_remap_follows_the_dsp_setting(tmp_path, nodsp, expect_dsp):
    cone = tmp_path / "m.v"
    cone.write_text("module m(a, b, y);\n  input [15:0] a;\n  input [15:0] b;\n  output [31:0] y;\n  assign y = a * b;\nendmodule\n")
    out = remap(cone, FpgaEstimator(family="xc7", device="xc7z010", nodsp=nodsp), tmp_path / "remapped.v")
    assert ("DSP48E1" in out.read_text()) == expect_dsp
