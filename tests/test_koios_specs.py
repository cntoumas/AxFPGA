"""Every Koios spec loads, its patches apply to the source, and its plugin produces deterministic stimulus."""

import importlib.util
import pathlib
import types

import pytest

from axfpga.quality.stimulus import SEED_HELDOUT, SEED_TUNING

KOIOS = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "koios"


def _mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SPECS = _mod(KOIOS / "specs.py", "koios_specs_test")


def test_ids_unique_and_annotated():
    ids = [s["id"] for s in SPECS.SPECS]
    assert len(ids) == len(set(ids))
    for i in ids:
        assert i in SPECS.ANNOTATIONS
        assert (KOIOS / SPECS.ANNOTATIONS[i]["plugin"]).is_file()
    for i in SPECS.SITES:
        assert i in ids and "output" in SPECS.SITES[i]
    assert [b["id"] for b in SPECS.suite()] == ids


@pytest.mark.parametrize("spec", SPECS.SPECS, ids=lambda s: s["id"])
def test_patches_apply(spec):
    src = SPECS.KOIOS_ROOT / spec["file"]
    if not src.is_file():
        pytest.skip(f"Koios source missing: {src}")
    text = src.read_text()
    for name, old, _new in spec.get("patches", []):
        assert name == spec["file"] and text.count(old) == 1


@pytest.mark.parametrize("spec", SPECS.SPECS, ids=lambda s: s["id"])
def test_plugin_stimulus(spec, monkeypatch):
    if spec["id"] == "koios_lstm":
        pytest.skip("lstm stimulus needs the port widths of the elaborated top")
    p = _mod(KOIOS / SPECS.ANNOTATIONS[spec["id"]]["plugin"], f"plug_{spec['id']}")
    ctx = types.SimpleNamespace(seed=2026, inputs=[])
    st = p.stimulus(SEED_TUNING, ctx)
    assert st.vectors and all(isinstance(v, dict) for v in st.vectors)
    assert all(isinstance(x, int) and x >= 0 for v in st.vectors for x in v.values())
    assert p.stimulus(SEED_TUNING, ctx).vectors == st.vectors
    assert p.stimulus(SEED_HELDOUT, ctx).vectors != st.vectors
    assert callable(p.metric)


@pytest.mark.parametrize("spec", [s for s in SPECS.SPECS if s.get("patches")], ids=lambda s: s["id"])
def test_patched_source_elaborates(spec, tmp_path):
    import shutil
    import subprocess
    src = SPECS.KOIOS_ROOT / spec["file"]
    if not src.is_file() or shutil.which("iverilog") is None:
        pytest.skip("Koios source or iverilog missing")
    text = src.read_text()
    for _name, old, new in spec["patches"]:
        text = text.replace(old, new)
    out = tmp_path / spec["file"]
    out.write_text(text)
    r = subprocess.run(["iverilog", "-g2012", "-s", spec["top"], "-o", str(tmp_path / "a.vvp"), str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
