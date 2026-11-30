"""Relaxed-signal model: flat errors, limits, primary key, and the bound rules of the flow."""

import pytest

from axfpga.signals import RelaxedSignal, bounded, flat_errors, flat_limits, points, primary_key, signals_from_meta


def sig(name, kind="output", bound=4.0, metric="WCE"):
    return RelaxedSignal(name=name, kind=kind, width=8, metric=metric, bound=bound, instances=[name], cone_ports=[],
                         quality=None)


def test_signals_from_meta_drops_regions_and_orders_fallbacks_last():
    meta = {"relaxed_signals": [
        {"wire": "out", "width": 9, "metric": "WCE", "bound": None, "kind": "fallback", "instances": ["out"]},
        {"wire": "w", "width": 9, "metric": "WCE", "bound": 8.0, "kind": "internal", "instances": ["w"],
         "cone_ports": ["w"]},
        {"wire": "r", "width": 9, "metric": "WCE", "bound": None, "kind": "region", "instances": ["r"]}]}
    s = signals_from_meta(meta)
    assert [x.name for x in s] == ["w", "out"]
    assert [x.name for x in bounded(s)] == ["w"]


def test_flat_errors_single_signal_is_unchanged():
    errs = {"wce": 3.0, "med": 1.0, "mred": 0.01, "er": 0.5}
    assert flat_errors({"Y": errs}, [sig("Y")]) == errs


def test_nerr_is_worst_normalized_error():
    s = [sig("Y", bound=4.0), sig("Cb", bound=8.0, metric="MED")]
    flat = flat_errors({"Y": {"wce": 2.0, "med": 1.0}, "Cb": {"wce": 9.0, "med": 6.0}}, s)
    assert flat["wce@Y"] == 2.0 and flat["med@Cb"] == 6.0
    assert flat["nerr"] == pytest.approx(0.75)


def test_fallback_reported_but_unlimited():
    s = [sig("w", kind="internal", bound=3.0), sig("out", kind="fallback", bound=None)]
    flat = flat_errors({"w": {"wce": 1.5}, "out": {"wce": 40.0}}, s)
    assert flat["wce@out"] == 40.0 and flat["nerr"] == pytest.approx(0.5)
    lim = flat_limits(s, {"w": {"wce": 3.0}, "out": {"wce": 1.0}})
    assert lim == {"wce@w": 3.0}


def test_primary_key():
    assert primary_key([sig("Y")], "wce") == "wce"
    assert primary_key([sig("Y"), sig("Cb")], "wce") == "nerr"
    assert primary_key([sig("w", kind="internal"), sig("out", kind="fallback", bound=None)], "med") == "nerr"


def test_points_names():
    assert points(sig("Y")) == ["Y"]


TWO = """module f(input [7:0] a, input [7:0] b, input [7:0] c, input [7:0] d,
  (* axc_relax, axc_bound = 4 *) output [8:0] y, (* axc_relax, axc_bound = 9 *) output [15:0] z);
  assign y = a + b;
  assign z = c * d;
endmodule
"""

REGION_ONLY = """module f(input [7:0] a, input [7:0] b, input [7:0] c, output [9:0] out);
  (* axc_relax *) wire [8:0] w;
  assign w = a + b;
  assign out = w + c;
endmodule
"""

INTERNAL = """module f(input [7:0] a, input [7:0] b, input [7:0] c, output [9:0] out);
  (* axc_relax, axc_bound = 2 *) wire [8:0] w;
  assign w = a + b;
  assign out = w + c;
endmodule
"""


def _flow(tmp_path, src, **kw):
    from axfpga.flow import AxcFlow
    v = tmp_path / "f.v"
    v.write_text(src)
    return AxcFlow(v, tmp_path / "out", **kw)


def test_bound_override_with_two_signals_raises(tmp_path):
    with pytest.raises(ValueError, match="--bound needs exactly one bounded signal"):
        _flow(tmp_path, TWO, override_bound=5).run()


def test_only_unbounded_internal_stops(tmp_path):
    out = _flow(tmp_path, REGION_ONLY).run()
    assert out["flow_status"] == "STOPPED" and out["reason"] == "NO_BOUNDED_SIGNAL"


def test_internal_signal_no_longer_stops(tmp_path, monkeypatch):
    import axfpga.flow as flow
    seen = {}

    def fake_run(spec, *a, **k):
        seen["spec"] = spec
        raise RuntimeError("stop here")

    monkeypatch.setattr(flow, "run_design", fake_run)
    with pytest.raises(RuntimeError, match="stop here"):
        _flow(tmp_path, INTERNAL).run()
    assert [s.name for s in seen["spec"].signals] == ["w", "out"]
    assert seen["spec"].relax_wire == "w" and seen["spec"].bound == 2.0
