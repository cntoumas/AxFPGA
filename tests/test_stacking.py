"""Stacked operators: one gene per operator of a site, composed in a fixed order, checked exhaustively."""
from pathlib import Path

import numpy as np
import pytest

from axfpga.estimator import FpgaEstimator
from axfpga.explore import ops
from axfpga.explore.techniques import STACK, JointTechnique
from axfpga.netsim import MappedNetlist, OutputSpec, check_errors
from axfpga.operators import core
from axfpga.quality.formats import NumberFormat
from test_gate_sites import _array_multiplier

ADD = "module ad (input [7:0] a, input [7:0] b, output [8:0] y);\n  assign y = a + b;\nendmodule\n"
MUL = "module mu (input [5:0] a, input [5:0] b, output [11:0] y);\n  assign y = a * b;\nendmodule\n"


def _sites(v: Path, top: str, out: str):
    _, m = core.load(str(v), top)
    return ops.list_sites(m, out)


def _run(d: Path, v: Path, top: str, out: str, genomes):
    res = ops.run_batch({"cone": str(v), "module": top, "out_wire": out, "genomes": genomes, "out_dir": str(d)})
    assert not res["errors"], res["errors"]
    nets = {}
    for name, p in res["written"].items():
        j = d / f"{name}.json"
        FpgaEstimator(nodsp=True).evaluate_netlist(Path(p), top_module=top, out_mapped_vlog=d / f"{name}_m.v",
                                                   out_mapped_json=j, verify=False)
        nets[name] = MappedNetlist(j, top)
    return nets


def _model(a, b, tr, loa, nib):
    """trunc, then lower-part OR on the truncated operands, then carry cuts on the upper adder; 9-bit sum."""
    a, b = (a >> tr) << tr, (b >> tr) << tr
    if not loa:
        return (a + b) & 511
    lo = (a | b) & ((1 << loa) - 1)
    c = (a >> (loa - 1)) & (b >> (loa - 1)) & 1
    ah, bh, w = a >> loa, b >> loa, 9 - loa
    if nib:
        k = min(nib, (w - 1) // 4)
        s = 0
        for i in range(k):
            s |= (((ah >> 4 * i) & 15) + ((bh >> 4 * i) & 15) & 15) << 4 * i
        s |= ((ah >> 4 * k) + (bh >> 4 * k)) << 4 * k
    else:
        s = ah + bh
    return (lo | (((s + c) & ((1 << w) - 1)) << loa)) & 511


@pytest.fixture(scope="module")
def adder(tmp_path_factory):
    d = tmp_path_factory.mktemp("ad")
    v = d / "ad.v"
    v.write_text(ADD)
    sid = next(s["id"] for s in _sites(v, "ad", "y") if s["kind"] == "add")
    return d, v, sid


def test_stacked_add_operators_match_the_model_exhaustively(adder):
    d, v, sid = adder
    cases = {"t2l4": (2, 4, 0), "l4n1": (0, 4, 1), "t1l3n1": (1, 3, 1), "t3": (3, 0, 0)}
    genomes = {n: {f"{sid}{STACK}{op}": {"op": op, "k": k, "comp": "zero"}
                   for op, k in zip(("trunc", "loa", "nibble"), ks) if k} for n, ks in cases.items()}
    nets = _run(d, v, "ad", "y", genomes)
    x = np.arange(1 << 16, dtype=np.int64)
    a, b = x & 255, x >> 8
    for n, ks in cases.items():
        assert np.array_equal(nets[n].run({"a": a, "b": b})["y"], _model(a, b, *ks)), n


def test_unstacked_genome_still_applies_one_operator(adder):
    d, v, sid = adder
    nets = _run(d, v, "ad", "y", {"loa3": {sid: {"op": "loa", "k": 3, "comp": "zero"}}})
    x = np.arange(1 << 16, dtype=np.int64)
    a, b = x & 255, x >> 8
    assert np.array_equal(nets["loa3"].run({"a": a, "b": b})["y"], _model(a, b, 0, 3, 0))


def test_stacked_genes_and_canonical(adder, tmp_path):
    _, v, sid = adder
    sites = _sites(v, "ad", "y")
    t = JointTechnique(sites, v, "ad", "y", stack=True)
    assert {g["site"] for g in t.genes if g["base"] == sid} == {f"{sid}{STACK}{op}" for op in ("trunc", "loa", "lpa", "nibble")}
    assert all("ops" not in g for g in t.genes)
    g = {f"{sid}{STACK}trunc": {"op": "trunc", "k": 3, "comp": "zero"},
         f"{sid}{STACK}loa": {"op": "loa", "k": 2, "comp": "zero"},
         f"{sid}{STACK}nibble": {"op": "nibble", "k": 1, "comp": "zero"}}
    assert set(t.canonical(g)) == {f"{sid}{STACK}trunc", f"{sid}{STACK}nibble"}
    g[f"{sid}{STACK}trunc"]["k"] = 4
    assert set(t.canonical(g)) == {f"{sid}{STACK}trunc"}
    g[f"{sid}{STACK}loa"]["k"] = 5
    assert set(t.canonical(g)) == set(g)
    assert JointTechnique(sites, v, "ad", "y").canonical(g) == g

    m = tmp_path / "mu.v"
    m.write_text(MUL)
    msid = next(s["id"] for s in _sites(m, "mu", "y") if s["kind"] == "mul")
    tm = JointTechnique(_sites(m, "mu", "y"), m, "mu", "y", stack=True)
    gm = {f"{msid}{STACK}trunc": {"op": "trunc", "k": 2, "comp": "zero"},
          f"{msid}{STACK}ppg": {"op": "ppg", "k": 2, "comp": "zero"}}
    assert set(tm.canonical(gm)) == {f"{msid}{STACK}trunc"}
    gm[f"{msid}{STACK}ppg"]["k"] = 4
    assert set(tm.canonical(gm)) == set(gm)


def test_stacked_mul_trunc_and_ppg(tmp_path):
    v = tmp_path / "mu.v"
    v.write_text(MUL)
    sid = next(s["id"] for s in _sites(v, "mu", "y") if s["kind"] == "mul")
    nets = _run(tmp_path, v, "mu", "y", {"s": {f"{sid}{STACK}trunc": {"op": "trunc", "k": 1, "comp": "zero"},
                                               f"{sid}{STACK}ppg": {"op": "ppg", "k": 4, "comp": "zero"}}})
    x = np.arange(1 << 12, dtype=np.int64)
    a, b = x & 63, x >> 6
    at, bt = a & ~1, b & ~1
    want = sum(((at >> i) & 1) * ((bt >> j) & 1) << (i + j) for i in range(6) for j in range(6) if i + j >= 4)
    assert np.array_equal(nets["s"].run({"a": a, "b": b})["y"], want)


def test_stacked_gate_columns(tmp_path):
    v = tmp_path / "gm.v"
    v.write_text(_array_multiplier())
    sites = ops.gate_sites(str(v), "gm", "y")
    t = JointTechnique(sites, v, "gm", "y", stack=True)
    assert {g["site"] for g in t.genes} == {"gate@pp|gppg", "gate@col|gtrunc", "gate@col|gloa", "gate@col|gcut"}
    g = {"gate@col|gtrunc": {"op": "gtrunc", "k": 2}, "gate@col|gloa": {"op": "gloa", "k": 2},
         "gate@col|gcut": {"op": "gcut", "k": 1}}
    assert set(t.canonical(g)) == {"gate@col|gtrunc", "gate@col|gcut"}
    pp = {"gate@pp|gppg": {"op": "gppg", "k": 3}, "gate@col|gtrunc": {"op": "gtrunc", "k": 2}}
    assert set(t.canonical(pp)) == {"gate@col|gtrunc"}                    # weights 0, 1, 1: all below column 2
    pp["gate@pp|gppg"]["k"] = 4
    assert set(t.canonical(pp)) == set(pp)
    genomes = {"pp3tr2": {"gate@pp|gppg": {"op": "gppg", "k": 3}, "gate@col|gtrunc": {"op": "gtrunc", "k": 2}},
               "all": {"gate@pp|gppg": {"op": "gppg", "k": 1}, "gate@col|gcut": {"op": "gcut", "k": 1},
                       "gate@col|gloa": {"op": "gloa", "k": 4}, "gate@col|gtrunc": {"op": "gtrunc", "k": 2}}}
    nets = _run(tmp_path, v, "gm", "y", genomes)
    (tmp_path / "x").mkdir()
    exact = _run(tmp_path / "x", v, "gm", "y", {"x": {}})["x"]
    spec = [OutputSpec("y", NumberFormat("u").bind(8))]
    assert check_errors(exact, nets["pp3tr2"], spec)["y"]["wce"] == 5      # the pruned products lie below column 2
    assert 0 < check_errors(exact, nets["all"], spec)["y"]["wce"] < 1 << 8
