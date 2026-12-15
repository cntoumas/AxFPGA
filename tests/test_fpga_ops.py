"""FPGA-native operators of the joint search: LUT-predicted adder (lpa), LUT-unit partial-product pruning (ppl),
CSD digit dropping of constant multipliers (csd). Each is checked against a bit-exact Python model."""

import json
import random
import shutil
import subprocess
import sys

import pytest

from test_operators import _simulate

needs_tools = pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")

ADD = """module a8(a, b, y);
  input [7:0] a;
  input [7:0] b;
  output [8:0] y;
  assign y = a + b;
endmodule
"""
MUL = """module m6(a, b, y);
  input [5:0] a;
  input [5:0] b;
  output [11:0] y;
  assign y = a * b;
endmodule
"""
CMUL = """module c8(x, y);
  input [7:0] x;
  output [15:0] y;
  assign y = x * 8'd119;
endmodule
"""


def _ops(tmp_path, src, module, genomes, sites=False):
    cone = tmp_path / f"{module}.v"
    cone.write_text(src)
    sp, rp = tmp_path / "spec.json", tmp_path / "res.json"
    sp.write_text(json.dumps({"cone": str(cone), "module": module, "out_wire": "y", "list_sites": sites,
                              "genomes": genomes, "out_dir": str(tmp_path)}))
    subprocess.run([sys.executable, "-m", "axfpga.explore.ops", str(sp), str(rp)], check=True, capture_output=True)
    res = json.loads(rp.read_text())
    assert not res["errors"], res["errors"]
    return res


def _site(res, kind):
    return next(s for s in res["sites"] if s["kind"] == kind)


def lpa_model(a, b, k, w=8):
    bit = lambda x, i: (x >> i) & 1 if i >= 0 else 0

    def c(i):
        g1, p1, g2 = bit(a, i - 1) & bit(b, i - 1), bit(a, i - 1) ^ bit(b, i - 1), bit(a, i - 2) & bit(b, i - 2)
        return g1 | (p1 & g2)
    lo = sum((bit(a, i) ^ bit(b, i) ^ c(i)) << i for i in range(k))
    hi = ((a >> k) + (b >> k) + c(k)) << k
    return (lo + hi) & ((1 << (w + 1)) - 1)


def ppl_model(a, b, k, n=6, m=6):
    from axfpga.explore.ops import _ppl_units
    drop = set(_ppl_units(n, m)[:k])
    out = 0
    for j in range(m):
        for i in range(n):
            if (j // 2, i + j) not in drop:
                out += ((a >> i) & 1) * ((b >> j) & 1) << (i + j)
    return out & 0xFFF


def test_csd_digits_reconstruct_the_constant():
    from axfpga.explore.ops import _csd
    for v in list(range(-300, 300)) + [119, 255, 0x5555]:
        d = _csd(v)
        assert sum(s << p for p, s in d) == v
        assert all(d[i + 1][0] - d[i][0] >= 2 for i in range(len(d) - 1))     # no two adjacent nonzero digits


@needs_tools
@pytest.mark.parametrize("k", [1, 2, 4, 7])
def test_lpa_matches_model(tmp_path, k):
    res = _ops(tmp_path, ADD, "a8", {}, sites=True)
    s = _site(res, "add")
    assert "lpa" in s["ops"] and s["max_lpa"] >= 7
    r = _ops(tmp_path, ADD, "a8", {"g": {s["id"]: {"op": "lpa", "k": k, "comp": "zero"}}})
    vecs = [{"a": a, "b": b} for a in range(0, 256, 7) for b in range(0, 256, 5)]
    got = _simulate(tmp_path, r["written"]["g"], "a8", {"a": 8, "b": 8}, "y", 9, vecs, f"lpa{k}")
    assert got == [lpa_model(v["a"], v["b"], k) for v in vecs]


@needs_tools
def test_lpa_is_more_accurate_than_loa_at_equal_depth():
    rnd = random.Random(1)
    vs = [(rnd.getrandbits(8), rnd.getrandbits(8)) for _ in range(4000)]
    k = 4
    loa = lambda a, b: ((a | b) & ((1 << k) - 1)) + ((((a >> k) + (b >> k) + ((a >> (k - 1)) & (b >> (k - 1)) & 1)) << k))
    med = lambda f: sum(abs(f(a, b) - (a + b)) for a, b in vs) / len(vs)
    assert med(lambda a, b: lpa_model(a, b, k)) < med(loa)


@needs_tools
@pytest.mark.parametrize("k", [1, 3, 8, 15])
def test_ppl_matches_model(tmp_path, k):
    res = _ops(tmp_path, MUL, "m6", {}, sites=True)
    s = _site(res, "mul")
    assert "ppl" in s["ops"] and s["max_ppl"] == 2 * 7      # pairs 0 and 1 of 3, 7 columns each; the top pair kept
    r = _ops(tmp_path, MUL, "m6", {"g": {s["id"]: {"op": "ppl", "k": k, "comp": "zero"}}})
    vecs = [{"a": a, "b": b} for a in range(64) for b in range(0, 64, 3)]
    got = _simulate(tmp_path, r["written"]["g"], "m6", {"a": 6, "b": 6}, "y", 12, vecs, f"ppl{k}")
    assert got == [ppl_model(v["a"], v["b"], k) for v in vecs]


@needs_tools
@pytest.mark.parametrize("k", [1, 2])
def test_csd_matches_model(tmp_path, k):
    from axfpga.explore.ops import _csd
    res = _ops(tmp_path, CMUL, "c8", {}, sites=True)
    s = _site(res, "mul")
    digits = _csd(119)                                   # 119 = 128 - 8 - 1: three digits
    assert "csd" in s["ops"] and s["max_csd"] == len(digits) - 1
    r = _ops(tmp_path, CMUL, "c8", {"g": {s["id"]: {"op": "csd", "k": k, "comp": "zero"}}})
    c = sum(sg << p for p, sg in digits[k:])
    vecs = [{"x": x} for x in range(256)]
    got = _simulate(tmp_path, r["written"]["g"], "c8", {"x": 8}, "y", 16, vecs, f"csd{k}")
    assert got == [(v["x"] * c) & 0xFFFF for v in vecs]


def ppl_bias(k, n=6, m=6):
    from axfpga.explore.ops import _ppl_units
    drop = set(_ppl_units(n, m)[:k])
    lost = sum(1 << (i + j) for j in range(m) for i in range(n) if (j // 2, i + j) in drop)
    return (lost + 2) // 4


@needs_tools
@pytest.mark.parametrize("k", [3, 10])
def test_ppl_mid_adds_expected_loss(tmp_path, k):
    res = _ops(tmp_path, MUL, "m6", {}, sites=True)
    s = _site(res, "mul")
    r = _ops(tmp_path, MUL, "m6", {"g": {s["id"]: {"op": "ppl", "k": k, "comp": "mid"}}})
    vecs = [{"a": a, "b": b} for a in range(64) for b in range(0, 64, 5)]
    got = _simulate(tmp_path, r["written"]["g"], "m6", {"a": 6, "b": 6}, "y", 12, vecs, f"pplm{k}")
    assert got == [(ppl_model(v["a"], v["b"], k) + (ppl_bias(k) if v["a"] and v["b"] else 0)) & 0xFFF for v in vecs]
    exact = [v["a"] * v["b"] for v in vecs]
    bias_zero = sum(e - ppl_model(v["a"], v["b"], k) for e, v in zip(exact, vecs)) / len(vecs)
    bias_mid = sum(e - g for e, g in zip(exact, got)) / len(vecs)
    assert abs(bias_mid) < abs(bias_zero)


WMUL = """module w8(a, b, y);
  input [7:0] a;
  input [7:0] b;
  output [15:0] y;
  wire [7:0] x;
  assign x = a + 8'd1;
  assign y = x * b;
endmodule
"""


@needs_tools
def test_msb_trim_exact_in_range(tmp_path):
    res = _ops(tmp_path, WMUL, "w8", {}, sites=True)
    s = next(x for x in res["sites"] if x["id"] == "wire@x")
    assert "msb" in s["ops"] and s["max_msb"] == 7
    r = _ops(tmp_path, WMUL, "w8", {"g": {"wire@x": {"op": "msb", "k": 3}}})
    vecs = [{"a": a, "b": b} for a in range(0, 256, 3) for b in range(0, 256, 7)]
    got = _simulate(tmp_path, r["written"]["g"], "w8", {"a": 8, "b": 8}, "y", 16, vecs, "msb3")
    assert got == [(((v["a"] + 1) & 255) & 31) * v["b"] for v in vecs]   # exact while a + 1 < 32


@needs_tools
@pytest.mark.parametrize("op,k,comp", [("ppl", 3, "zero"), ("ppl", 10, "mid"), ("ppl", 14, "mid"), ("ppg", 4, "zero")])
def test_multiplier_operators_keep_x_times_zero(tmp_path, op, k, comp):
    """A*0 = 0*B = 0 exhaustively (Survey 4.3): ReLU activations are zero half of the time."""
    res = _ops(tmp_path, MUL, "m6", {}, sites=True)
    s = _site(res, "mul")
    r = _ops(tmp_path, MUL, "m6", {"g": {s["id"]: {"op": op, "k": k, "comp": comp}}})
    vecs = [{"a": a, "b": 0} for a in range(64)] + [{"a": 0, "b": b} for b in range(64)]
    got = _simulate(tmp_path, r["written"]["g"], "m6", {"a": 6, "b": 6}, "y", 12, vecs, f"zero{op}{k}{comp}")
    assert got == [0] * len(vecs)
