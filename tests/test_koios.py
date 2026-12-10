"""Koios support: lane formats, internal relaxed wires, --no-exact-fallback, context-time override, suite group."""

import sys
from pathlib import Path

import pytest

from axfpga.acceptance import ACCEPTED, PASSED, Acceptance, Attempt, Measurement, Tools
from axfpga.config import RunConfig
from axfpga.explore.evaluate import CONTEXT_MAX_S, context_max_s
from axfpga.pipeline import _annotate_internal, _over_bound, _violation
from axfpga.quality import QualityError
from axfpga.quality.formats import NumberFormat
from axfpga.quality.metrics import decoded, error_stats

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- lane formats
def test_lane_format_parses_and_round_trips():
    for text in ("s8x16", "u16x4", "s16q12x8", "sm16q9"):
        assert str(NumberFormat.parse(text)) == text
    f = NumberFormat.parse("s16q12x8")
    assert (f.kind, f.width, f.frac, f.lanes) == ("s", 16, 12, 8)


def test_lane_format_bind_checks_total_width():
    assert NumberFormat.parse("s8x16").bind(128).width == 8
    assert NumberFormat.parse("sx4").bind(64).width == 16
    with pytest.raises(QualityError):
        NumberFormat.parse("s8x16").bind(120)
    with pytest.raises(QualityError):
        NumberFormat.parse("s8x0")


def test_decode_lanes_lane_zero_in_lsbs():
    f = NumberFormat.parse("s8x4").bind(32)
    assert f.decode_lanes(0xFF7F0180) == [-128, 1, 127, -1]
    assert NumberFormat.parse("u4x2").bind(8).decode_lanes(0x3A) == [10, 3]


def test_lane_errors_over_lanes_and_samples():
    f = NumberFormat.parse("s8x4").bind(32)
    exact = [{"w": 0x01020304}, {"w": 0x10101010}]
    approx = [{"w": 0x01020306}, {"w": 0x10101011}]     # lane 0: +2 then +1
    st = error_stats(f, exact, approx, "w", 0)
    assert st["wce"] == 2.0
    assert st["med"] == pytest.approx(3.0 / 8)
    assert st["mred"] == pytest.approx((2 / 4 + 1 / 16) / 8)
    assert st["er"] == pytest.approx(2 / 8)
    assert st["samples"] == 8
    assert decoded(f, exact, "w", 0).tolist() == [4, 3, 2, 1, 16, 16, 16, 16]


def test_lane_error_is_not_the_word_error():
    f = NumberFormat.parse("u8x2").bind(16)
    st = error_stats(f, [{"w": 0x0100}], [{"w": 0x0200}], "w", 0)
    assert st["wce"] == 1.0                               # one LSB of lane 1, not 256


def test_non_lane_formats_unchanged():
    f = NumberFormat.parse("s16").bind(16)
    exact = [{"w": v} for v in (5, 0xFFFF, 100, 0)]
    approx = [{"w": v} for v in (7, 0xFFFE, 90, 3)]
    st = error_stats(f, exact, approx, "w", 0)
    assert st == {"wce": 10.0, "med": 4.0, "mred": pytest.approx((2 / 5 + 1 / 1 + 10 / 100) / 3), "er": 1.0, "wcre": 1.0,
                  "samples": 4, "format": "s16"}


# ---------------------------------------------------------------- internal relaxed wires
def test_annotate_internal_wire_reg_and_output_port():
    text = ("module seq_mac(a);\nwire [2*`DWIDTH-1:0] mul_out;\nreg [7:0] acc;\nendmodule\n"
            "module qadd2(\n input [15:0] a,\n output [15:0] c\n);\nassign c = a;\nendmodule\n"
            "module other;\nwire [7:0] mul_out;\nendmodule\n")
    out, n = _annotate_internal(text, "seq_mac", "mul_out")
    assert n == 1 and "(* axc_relax, axc_internal *) wire [2*`DWIDTH-1:0] mul_out;" in out
    assert "module other;\nwire [7:0] mul_out;" in out
    out, n = _annotate_internal(out, "qadd2", "c")
    assert n == 1 and "(* axc_relax, axc_internal *) output [15:0] c" in out
    assert "assign c = a;" in out
    assert _annotate_internal(text, "seq_mac", "missing")[1] == 0


def test_annotate_internal_every_definition():
    text = "module m;\nwire [3:0] p;\nendmodule\nmodule m;\nwire [3:0] p;\nendmodule\n"
    out, n = _annotate_internal(text, "m", "p")
    assert n == 2 and out.count("axc_internal") == 2


# ---------------------------------------------------------------- no exact fallback
def _row(wce, med, cost):
    return {"errors": {"wce": wce, "med": med}, "cost": cost, "describe": f"{wce}/{med}/{cost}", "genome": [wce, med, cost]}


class _A:
    def __init__(self, row, ok):
        self.row, self.outcome, self.candidate = row, PASSED if ok else "rejected", row["describe"]
        self.info = {"over_bound": ["WCE too big"]} if ok else {}
        self.formal_control = self.formal_wce = None
        self.top_v = self.cone_v = None

    def reject(self, gate, reason):
        self.outcome = "rejected"
        return self


def test_violation_is_largest_relative_excess():
    assert _violation(_row(20, 1, 0), {"wce": 10.0, "med": 2.0}) == pytest.approx(1.0)
    assert _violation(_row(5, 3, 0), {"wce": 10.0, "med": 2.0}) == pytest.approx(0.5)
    assert _violation(_row(5, 1, 0), {"wce": 10.0, "med": 2.0}) == pytest.approx(-0.5)


def test_over_bound_takes_least_violating_point_that_passes():
    limits = {"wce": 10.0, "med": 2.0}
    rows = [_row(40, 1, 50), _row(12, 1, 80), _row(15, 1, 60), _row(12, 1, 80)]
    tried = []

    def check(s, row, i, relaxed=False):
        assert relaxed
        tried.append(row["describe"])
        return _A(row, ok=row["errors"]["wce"] != 12)    # the least-violating point does not save
    a = _over_bound([({"technique": "cone"}, rows)], check, limits, RunConfig(tries=5))
    assert tried == ["12/1/80", "15/1/60"]                # duplicates checked once, in violation order
    assert a.candidate == "15/1/60" and a.outcome == ACCEPTED
    assert a.formal_wce.startswith("N/A")


def test_over_bound_skips_falsified_control_proof():
    rows = [_row(12, 1, 80), _row(15, 1, 60)]
    calls = []

    def prove(top, cone):
        calls.append(top)
        return ("FALSIFIED", "x") if len(calls) == 1 else ("PROVEN", "x")
    a = _over_bound([({"technique": "cone"}, rows)], lambda s, r, i, relaxed=False: _A(r, True), {"wce": 10.0},
                    RunConfig(), prove)
    assert a.candidate == "15/1/60" and a.formal_control == "PROVEN" and len(calls) == 2


def test_over_bound_none_when_nothing_saves():
    a = _over_bound([({"technique": "cone"}, [_row(20, 1, 5)])], lambda s, r, i, relaxed=False: _A(r, False),
                    {"wce": 10.0}, RunConfig())
    assert a is None


def _tools(violations):
    def m(t, k):
        return Measurement({"wce": 20.0, "med": 1.0, "mred": 0.0, "er": 0.1}, {"value": None}, list(violations), [],
                           outputs=[1])
    return Tools(synth=lambda t, v, j: {"estimated_lcs": 5, "total_luts": 5, "ffs": 0, "dsps": 0, "carry4": 0},
                 control_ok=lambda t: True, measure=m,
                 heldout=lambda t, o, k: ({"violations": ["WCE 30 > 10"]}, None))


def test_relaxed_check_records_violations_instead_of_rejecting(tmp_path):
    exact = {"estimated_lcs": 10, "total_luts": 10, "ffs": 0, "dsps": 0, "carry4": 0}
    acc = Acceptance(exact, _tools(["WCE 20 > 10"]))
    strict = acc.check(tmp_path / "t.v", "c", "raw", tmp_path, "k")
    assert strict.outcome != PASSED and strict.gate == "quality"
    loose = acc.check(tmp_path / "t.v", "c", "raw", tmp_path, "k", relaxed=True)
    assert loose.outcome == PASSED
    assert loose.info["over_bound"] == ["WCE 20 > 10", "held-out stream: WCE 30 > 10"]
    assert loose.measured.outputs == [1]


def test_no_exact_fallback_from_env(monkeypatch):
    assert RunConfig.from_env().no_exact_fallback is False
    monkeypatch.setenv("AXFPGA_NO_EXACT_FALLBACK", "1")
    assert RunConfig.from_env().no_exact_fallback is True


def test_context_max_s_env(monkeypatch):
    monkeypatch.delenv("AXFPGA_CONTEXT_MAX_S", raising=False)
    assert context_max_s() == CONTEXT_MAX_S
    monkeypatch.setenv("AXFPGA_CONTEXT_MAX_S", "600")
    assert context_max_s() == 600.0


# ---------------------------------------------------------------- suite registration
def test_koios_group_kept_out_of_all():
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_pyals_yosys_suite as suite
    koios = suite.select_suite(None, "koios")
    assert {b["id"] for b in koios} == {"koios_tpu_small_os", "koios_conv_layer", "koios_lstm"}
    assert not any(b["group"] == "koios" for b in suite.select_suite(None, "all"))
    tpu = next(b for b in koios if b["id"] == "koios_tpu_small_os")
    assert tpu["bound"] == 8.0 and tpu["relax_internal"] and len(tpu["patches"]) == 1
    assert tpu["quality_attrs"]["format"] == "s8x16"


# ---------------------------------------------------------------- don't-care outputs, internal Cone, Vivado lanes
_MAC = """module mac(input clk, input rst, input [7:0] a, input [7:0] b, output [15:0] y, output [15:0] z);
  reg [7:0] ar, br;
  reg [15:0] acc, zr;
  wire [15:0] prod;
  assign prod = ar * br;
  always @(posedge clk) begin
    if (rst) begin ar <= 0; br <= 0; acc <= 0; zr <= 0; end
    else begin ar <= a; br <= b; acc <= acc + prod; zr <= prod; end
  end
  assign y = acc;
  assign z = zr;
endmodule
"""


def _extract(tmp_path, dont_care):
    from axfpga.cone_extractor import ConeExtractor
    from axfpga.pipeline import annotate_verilog
    src = tmp_path / "mac.v"
    src.write_text(_MAC)
    files = annotate_verilog(input_files=[src], output_dir=tmp_path / "ann", top_module="mac", relax_wire="y",
                             precise_signals=[], bound=8, attrs={"format": "u", "quality": "wce<=8"}, clock="clk",
                             reset="rst", internal=["mac.prod"], dont_care=dont_care)
    return ConeExtractor(files, top_module="mac", fold_resets=True).extract_safe_cone(
        out_submod_path=tmp_path / "cone.v", out_top_path=tmp_path / "shell.v", out_meta_path=tmp_path / "meta.json")


def test_internal_wire_puts_multiplier_in_cone(tmp_path):
    meta = _extract(tmp_path, ["z"])
    assert meta["status"] == "SUCCESS" and meta["cell_types"].get("$mul") == 1
    assert meta["dont_care"] == ["z"]
    assert [s["wire"] for s in meta["relaxed_signals"] if s.get("internal")] == ["prod"]


def test_annotate_dont_care_needs_an_output(tmp_path):
    with pytest.raises(ValueError):
        _extract(tmp_path, ["nope"])


def test_vivado_lane_decode():
    sys.path.insert(0, str(ROOT / "scripts"))
    import vivado_edif as ve
    assert ve._lanes("ff01", 16, "s8x2") == [1, -1]
    assert ve._lanes("ff01", 16, "s16") == [-255]
    assert ve._lanes("ff01", 16, None) == [0xFF01]
