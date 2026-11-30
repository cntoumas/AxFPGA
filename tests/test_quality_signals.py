"""One quality evaluator per relaxed signal: own context, plugin on its own signal only, one stimulus owner."""

from types import SimpleNamespace

import pytest

from axfpga.pipeline import _quality_evaluators, stimulus_owner
from axfpga.signals import RelaxedSignal

PLUGIN = """
calls = []
def metric(stream, vectors, exact, approx, ctx):
    calls.append(ctx.relax_wire)
    return {"name": "m", "value": 1.0, "unit": ""}
"""


def sig(name, **q):
    quality = {"wire": name, "width": 9, "format": None, "quality": None, "constraints": None, "stimulus": None,
               "plugin": None, "seed": 1, "samples": None, "bound": 4.0, "reserved": {}}
    quality.update(q)
    return RelaxedSignal(name=name, kind="output", width=9, bound=4.0, instances=[name], quality=quality)


def build(tmp_path, signals):
    (tmp_path / "f.v").write_text("module f; endmodule\n")
    spec = SimpleNamespace(id="f", top="f", stimulus=None, plugin=None, seed=None, search_dirs=[], samples=100,
                           signed=False)
    bench = {"files": [tmp_path / "f.v"], "bound": 4.0}
    ports = {"inputs": [("a", 8)], "outputs": [(s.name, 9) for s in signals], "clk": None}
    return _quality_evaluators(spec, bench, {"relaxed_signals": []}, ports, signals)


def test_plugin_called_once_per_signal_that_names_it(tmp_path):
    (tmp_path / "plug.py").write_text(PLUGIN)
    evs = build(tmp_path, [sig("Y", plugin=str(tmp_path / "plug.py")), sig("Cb")])
    rows = [{"Y": 1, "Cb": 2}]
    for ev in evs.values():
        ev.app_metrics_for("tuning", [{"a": 0}], rows, rows)
    assert evs["Y"].plugin._m.calls == ["Y"]
    assert evs["Cb"].plugin is None


def test_signals_listed_in_context(tmp_path):
    evs = build(tmp_path, [sig("Y"), sig("Cb")])
    assert evs["Cb"].ctx.relax_wire == "Cb" and evs["Cb"].ctx.signals == ["Y", "Cb"]


def test_conflicting_stimulus_raises(tmp_path):
    evs = build(tmp_path, [sig("Y", seed=3), sig("Cb", seed=5)])
    with pytest.raises(ValueError, match="Y.*Cb"):
        stimulus_owner(evs)


def test_stimulus_owner_is_first_declaring(tmp_path):
    evs = build(tmp_path, [sig("Y"), sig("Cb", seed=5)])
    assert stimulus_owner(evs) is evs["Cb"]
