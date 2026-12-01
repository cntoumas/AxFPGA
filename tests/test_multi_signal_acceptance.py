"""Acceptance measures every relaxed signal at its own point; exposed copies are never costed."""

import shutil
from pathlib import Path

import pytest

from axfpga.cone_extractor import ConeExtractor
from axfpga.config import RunConfig
from axfpga.estimator import FpgaEstimator
from axfpga.pipeline import DesignSpec, _prepare, _reintegrate, _tools
from axfpga.signals import bounded, signals_from_meta

pytestmark = pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")

TWO = """module f(input [7:0] a, input [7:0] b, input [7:0] c, input [7:0] d,
  (* axc_relax, axc_bound = 4 *) output [8:0] Y, (* axc_relax, axc_bound = 3 *) output [8:0] Cb);
  assign Y = a + b;
  assign Cb = c + d;
endmodule
"""

INTERNAL = """module f(input [7:0] a, input [7:0] b, input [7:0] c, output [9:0] out, (* axc_precise *) output [7:0] p);
  (* axc_relax, axc_bound = 3 *) wire [8:0] w;
  assign w = a + b;
  assign out = w + c;
  assign p = a ^ c;
endmodule
"""


def prepared(tmp_path, src, monkeypatch=None, seen=None):
    rtl = tmp_path / "f.v"
    rtl.write_text(src)
    scan = ConeExtractor(rtl, top_module="f").extract_safe_cone(
        out_submod_path=tmp_path / "scan" / "c.v", out_top_path=tmp_path / "scan" / "t.v",
        out_meta_path=tmp_path / "scan" / "m.json")
    signals = signals_from_meta(scan)
    first = bounded(signals)[0]
    spec = DesignSpec(id="f", top="f", files=[rtl], relax_wire=first.name, bound=first.bound, metric="WCE",
                      signals=signals, annotated=True, med_limit=None, mred_limit=None, samples=200)
    est = FpgaEstimator(family="xc7", device="xc7z010")
    if seen is not None:
        orig = FpgaEstimator.evaluate_netlist

        def record(self, netlist, *a, **k):
            seen.append(str(netlist))
            return orig(self, netlist, *a, **k)

        monkeypatch.setattr(FpgaEstimator, "evaluate_netlist", record)
    cfg = RunConfig(goal="lut_wce", prove=False)
    d = _prepare(spec, est, cfg, tmp_path / "work", None)
    return d, _tools(d, est, cfg)


def variant(tmp_path, src, old, new, name):
    p = tmp_path / name
    p.write_text(src.replace(old, new))
    return p


def test_two_outputs_each_bound_enforced(tmp_path, monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    d, tools = prepared(tmp_path, TWO)
    cand = variant(tmp_path, TWO, "assign Cb = c + d;", "assign Cb = (c + d) & 9'h1f0;", "cand.v")
    m = tools.measure(cand, "c1")
    assert any(v.startswith("Cb: ") for v in m.violations)
    assert not any(v.startswith("Y: ") for v in m.violations)
    assert m.per_point["Y"]["wce"] == 0 and m.per_point["Cb"]["wce"] > 3


def test_internal_wire_measured_at_wire(tmp_path, monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    d, tools = prepared(tmp_path, INTERNAL)
    ok = variant(tmp_path, INTERNAL, "assign w = a + b;", "assign w = (a + b) & 9'h1fe;", "ok.v")
    bad = variant(tmp_path, INTERNAL, "assign w = a + b;", "assign w = (a + b) & 9'h1f0;", "bad.v")
    m = tools.measure(ok, "ok")
    assert m.per_point["w"]["wce"] <= 3 and "out" in m.per_point and not m.violations
    assert any(v.startswith("w: ") for v in tools.measure(bad, "bad").violations)


def test_internal_wire_measured_through_cone_port(tmp_path, monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    d, tools = prepared(tmp_path, INTERNAL)
    top = tmp_path / "exact_top.v"
    _reintegrate(d.bench, tmp_path, d.shell_v, d.cone_v, d.cone_v, top)
    m = tools.measure(top, "re")
    assert m.per_point["w"]["wce"] == 0 and not m.violations


def test_precise_output_passes_control(tmp_path, monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    d, tools = prepared(tmp_path, INTERNAL)
    cand = variant(tmp_path, INTERNAL, "assign w = a + b;", "assign w = (a + b) & 9'h1fe;", "cand.v")
    assert tools.control_ok(cand)


def test_exposed_copy_never_costed(tmp_path, monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    seen = []
    d, tools = prepared(tmp_path, INTERNAL, monkeypatch, seen)
    cand = variant(tmp_path, INTERNAL, "assign w = a + b;", "assign w = (a + b) & 9'h1fe;", "cand.v")
    tools.measure(cand, "c")
    tools.synth(cand, tmp_path / "m.v", tmp_path / "m.json")
    assert seen and not any(Path(s).name.endswith("_exposed.v") for s in seen)


def test_heldout_checks_every_signal(tmp_path, monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    d, tools = prepared(tmp_path, INTERNAL)
    bad = variant(tmp_path, INTERNAL, "assign w = a + b;", "assign w = (a + b) & 9'h1f0;", "bad.v")
    m = tools.measure(bad, "hb")
    h, why = tools.heldout(bad, m.outputs, "hb")
    assert why is None and set(h["signals"]) == {"w", "out"}
    assert any(v.startswith("w: ") for v in h["violations"]) and not h["within_limits"]


DONT_CARE = """module f(input [7:0] a, input [7:0] b, input [7:0] c, (* axc_dont_care *) output [9:0] out);
  (* axc_relax, axc_bound = 3 *) wire [8:0] w;
  assign w = a + b;
  assign out = w + c;
endmodule
"""

PLUGIN = """
def metric(stream, vectors, exact, approx, ctx):
    d = [abs(a[ctx.relax_wire] - e[ctx.relax_wire]) for e, a in zip(exact, approx)]
    return {"name": "mean", "value": sum(d) / len(d), "unit": ""}
"""


def run_flow(tmp_path, src, monkeypatch):
    import json
    from axfpga.flow import AxcFlow
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    monkeypatch.setenv("AXFPGA_PROVE", "0")
    v = tmp_path / "f.v"
    v.write_text(src)
    AxcFlow(v, tmp_path / "out", config=RunConfig(goal="lut_wce", prove=False, budget_fe=40)).run()
    return json.loads((tmp_path / "out" / "result.json").read_text())[0]


def test_flow_with_internal_wire_completes(tmp_path, monkeypatch):
    r = run_flow(tmp_path, INTERNAL, monkeypatch)
    assert set(r["signals"]) == {"w", "out"} and r["signals"]["w"]["wce"] <= 3


def test_single_internal_wire_without_fallback_runs(tmp_path, monkeypatch):
    r = run_flow(tmp_path, DONT_CARE, monkeypatch)
    assert set(r["signals"]) == {"w"} and r["signals"]["w"]["wce"] <= 3


def test_plugin_on_internal_signal_reads_its_value(tmp_path, monkeypatch):
    monkeypatch.setenv("AXFPGA_NO_CACHE", "1")
    (tmp_path / "plug.py").write_text(PLUGIN)
    src = INTERNAL.replace("(* axc_relax, axc_bound = 3 *)", f'(* axc_relax, axc_bound = 3, axc_plugin = "{tmp_path / "plug.py"}" *)')
    d, tools = prepared(tmp_path, src)
    cand = variant(tmp_path, src, "assign w = a + b;", "assign w = (a + b) & 9'h1fe;", "cand.v")
    m = tools.measure(cand, "p")
    assert 0 < m.app["value"] <= 1
