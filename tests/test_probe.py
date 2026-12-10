"""Design probe: the error of a Cone is measured on the relaxed wire of the design, not on a Cone port."""

from pathlib import Path

from axfpga.explore.evaluate import ConeEvaluator
from axfpga.explore.probe import DesignProbe, probe_vectors, write_probe_shell
from axfpga.quality.formats import NumberFormat

# the Cone has two outputs and neither is the relaxed wire: p is built from both in the top
DESIGN = """module top(a, b, p);
  input [3:0] a;
  input [3:0] b;
  output [7:0] p;
  wire [3:0] lo;
  wire [7:0] hi;
  top_cone u (.a(a), .b(b), .lo(lo), .hi(hi));
  assign p = {hi[7:4], lo};
endmodule
"""
CONE = """module top_cone(a, b, lo, hi);
  input [3:0] a;
  input [3:0] b;
  output [3:0] lo;
  output [7:0] hi;
  wire [7:0] m;
  assign m = a * b;
  assign lo = m[3:0];
  assign hi[7:4] = m[7:4];
endmodule
"""


class _Estimator:
    family, nodsp = "xc7", False

    def evaluate_netlist(self, netlist, top_module=None, out_mapped_vlog=None, out_mapped_json=None, **_):
        raise RuntimeError("no synthesis in this test")


def _probe(tmp_path: Path) -> DesignProbe:
    (tmp_path / "cone.v").write_text(CONE)
    (tmp_path / "design.v").write_text(DESIGN + CONE)
    shell = write_probe_shell(tmp_path / "design.v", "top", "top_cone", tmp_path / "probe_shell.v")
    assert "module top_cone" not in shell.read_text()
    vectors = [{"a": a, "b": b} for a in range(16) for b in range(16)]
    kw = {"top": "top", "inputs": [("a", 4), ("b", 4)], "outputs": [("p", 8)], "clk": None, "rst": None,
          "rst_active_low": False}
    return DesignProbe(shell, kw, vectors, NumberFormat("u", 8), "p", 0, tmp_path / "sim")


def test_probe_measures_the_relaxed_wire(tmp_path):
    probe = _probe(tmp_path)
    probe.reference(tmp_path / "cone.v")
    assert probe.errors(tmp_path / "cone.v")["wce"] == 0
    # an error on the narrow output: the widest Cone port (hi) does not see it
    (tmp_path / "lo.v").write_text(CONE.replace("assign lo = m[3:0];", "assign lo = {m[3:1], 1'b0};"))
    assert probe.errors(tmp_path / "lo.v")["wce"] == 1
    (tmp_path / "hi.v").write_text(CONE.replace("assign hi[7:4] = m[7:4];", "assign hi[7:4] = {m[7:5], 1'b0};"))
    assert probe.errors(tmp_path / "hi.v")["wce"] == 16
    (tmp_path / "bad.v").write_text("module top_cone(a); input a; endmodule\n")
    assert probe.errors(tmp_path / "bad.v") is None


def test_probe_round_trip(tmp_path):
    probe = _probe(tmp_path)
    probe.save(tmp_path)
    again = DesignProbe.load(tmp_path, tmp_path / "sim2")
    again.reference(tmp_path / "cone.v")
    (tmp_path / "lo.v").write_text(CONE.replace("assign lo = m[3:0];", "assign lo = {m[3:1], 1'b0};"))
    assert again.errors(tmp_path / "lo.v")["wce"] == 1
    assert DesignProbe.load(tmp_path / "sim2", tmp_path / "sim3") is None


def test_cone_evaluator_uses_the_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(ConeEvaluator, "_cost", lambda self, v, tag, **_: {"lcs": 4, "luts": 4, "dsps": 0, "carry4": 0,
                                                                     "cost": 4, "depth": 1, "power_mw": 1.0})
    (tmp_path / "cone.v").write_text(CONE)
    (tmp_path / "lo.v").write_text(CONE.replace("assign lo = m[3:0];", "assign lo = {m[3:1], 1'b0};"))
    blind = ConeEvaluator(tmp_path / "cone.v", None, tmp_path / "blind", _Estimator(), {"wce": 0.0})
    assert blind.evaluate(tmp_path / "lo.v")["errors"]["wce"] == 0          # judged on hi only
    ev = ConeEvaluator(tmp_path / "cone.v", None, tmp_path / "ev", _Estimator(), {"wce": 0.0}, probe=_probe(tmp_path))
    rec = ev.evaluate(tmp_path / "lo.v")
    assert rec["errors"]["wce"] == 1 and not rec["feasible"]


def test_cone_cost_in_design_context(tmp_path):
    from axfpga.estimator import FpgaEstimator
    # the design keeps only lo: the upper product bits are dead in context but cost LUTs on the isolated Cone
    (tmp_path / "cone.v").write_text(CONE)
    (tmp_path / "design.v").write_text(DESIGN.replace("assign p = {hi[7:4], lo};", "assign p = {4'b0, lo};") + CONE)
    shell = write_probe_shell(tmp_path / "design.v", "top", "top_cone", tmp_path / "probe_shell.v")
    kw = {"top": "top", "inputs": [("a", 4), ("b", 4)], "outputs": [("p", 8)], "clk": None, "rst": None,
          "rst_active_low": False}
    probe = DesignProbe(shell, kw, [{"a": a, "b": b} for a in range(16) for b in range(16)], NumberFormat("u", 8), "p", 0,
                        tmp_path / "sim")
    est = FpgaEstimator(family="xc7", device="xc7z010", nodsp=True)
    blind = ConeEvaluator(tmp_path / "cone.v", None, tmp_path / "blind", est, {"wce": 0.0})
    ev = ConeEvaluator(tmp_path / "cone.v", None, tmp_path / "ev", est, {"wce": 0.0}, probe=probe)
    assert blind.cost_scope == "cone" and ev.cost_scope == "design"
    assert ev.base["luts"] < blind.base["luts"]


def test_search_cost_checks_dsp_mappings(tmp_path):
    # the context timing is unchecked; the exact design's checked DSP use is where every candidate starts
    calls = []

    class Est(_Estimator):
        def evaluate_netlist(self, netlist, top_module=None, verify=True, dsp_level="full", **_):
            calls.append((verify, dsp_level))
            return {"estimated_lcs": 4, "total_luts": 4, "dsps": 1, "carry4": 0, "logic_levels": 1,
                    "synth_time_sec": 0.1, "dsp_packing": "multonly"}

    ev = ConeEvaluator(tmp_path / "cone.v", None, tmp_path / "ev", Est(), {"wce": 0.0}, probe=_probe(tmp_path))
    assert ev.cost_scope == "design"
    assert calls[:2] == [(False, "full"), (True, "full")] and ev.dsp_level == "multonly"
    assert ev._cost(tmp_path / "cone.v", "cand")["dsp_packing"] == "multonly"
    assert calls[-1] == (True, "multonly")


def test_probe_vectors_cover_every_input_bit():
    table = [{"B": x & 63, "A": x >> 6} for x in range(1 << 14)]   # exhaustive table, B in the low bits
    vecs = probe_vectors(table, sequential=False)
    assert len(vecs) == 4096 and len({v["A"] for v in vecs}) == 256 and {v["B"] & 1 for v in vecs} == {0, 1}
    assert vecs == probe_vectors(table, sequential=False)


def test_probe_vectors_keep_a_sequential_stream_in_order():
    stream = [{"x": i} for i in range(10000)]
    assert probe_vectors(stream, sequential=True) == stream[:4096]
    assert probe_vectors(stream[:100], sequential=False) == stream[:100]

