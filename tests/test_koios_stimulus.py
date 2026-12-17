"""Koios stimulus profiles (KOIOS_STIM=int8|tiny): operand ranges, zero share, determinism."""

import importlib.util
import pathlib
import types

import numpy as np
import pytest

from axfpga.quality.stimulus import SEED_HELDOUT, SEED_TUNING

KOIOS = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "koios"


def _load(name, monkeypatch, stim):
    monkeypatch.setenv("KOIOS_STIM", stim)
    spec = importlib.util.spec_from_file_location(f"koios_{name}_{stim}", KOIOS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lanes(vecs, key, lanes, w):
    return np.array([(v[key] >> (i * w)) & ((1 << w) - 1) for v in vecs if key in v for i in range(lanes)])


@pytest.mark.parametrize("name,lanes,w", [("conv_layer", 4, 16), ("tpu_like_small_os", 16, 8)])
def test_int8_profile_ranges(monkeypatch, name, lanes, w):
    mod = _load(name, monkeypatch, "int8")
    assert mod.C.STIM == "int8"
    ctx = types.SimpleNamespace(seed=2026)
    st = mod.stimulus(SEED_TUNING, ctx)
    a, b = _lanes(st.vectors, "a_data", lanes, w), _lanes(st.vectors, "b_data", lanes, w)
    assert a.max() <= 127 and b.max() <= 127
    assert 0.4 < (a == 0).mean() < 0.6                     # ReLU: about half zero
    assert "int8" in st.note
    # held-out differs, same seed reproduces
    assert mod.stimulus(SEED_TUNING, ctx).vectors == st.vectors
    assert mod.stimulus(SEED_HELDOUT, ctx).vectors != st.vectors


def test_int8_conv_wider_than_tiny(monkeypatch):
    ctx = types.SimpleNamespace(seed=2026)
    b8 = _lanes(_load("conv_layer", monkeypatch, "int8").stimulus(SEED_TUNING, ctx).vectors, "b_data", 4, 16)
    bt = _lanes(_load("conv_layer", monkeypatch, "tiny").stimulus(SEED_TUNING, ctx).vectors, "b_data", 4, 16)
    assert bt.max() <= 63 and b8.max() > 63


def test_bad_profile(monkeypatch):
    with pytest.raises(ValueError):
        _load("_common", monkeypatch, "fp32")


def test_operand_bits_in_suite():
    import sys
    sys.path.insert(0, str(KOIOS))
    spec = importlib.util.spec_from_file_location("koios_specs_t", KOIOS / "specs.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ob = {b["id"]: b.get("operand_bits") for b in m.suite()}
    assert ob["koios_conv_layer"] == 8 and ob["koios_tpu_small_os"] == 8 and ob["koios_lstm"] == 16
