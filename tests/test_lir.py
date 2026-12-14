"""LUT input removal (lir): the netlist operator on the LUT6 mapping of a cone, on a 6x6 multiplier."""

import json
import os
import shutil
import subprocess
import sys

import pytest

from test_operators import _simulate

needs_tools = pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")

MUL = """module m6(a, b, y);
  input [5:0] a;
  input [5:0] b;
  output [11:0] y;
  assign y = a * b;
endmodule
"""
VECS = [{"a": a, "b": b} for a in range(64) for b in range(64)]


def _ops(tmp_path, genomes, sites=False, techniques="lir"):
    cone = tmp_path / "m6.v"
    cone.write_text(MUL)
    sp, rp = tmp_path / "spec.json", tmp_path / "res.json"
    sp.write_text(json.dumps({"cone": str(cone), "module": "m6", "out_wire": "y", "list_sites": sites,
                              "genomes": genomes, "out_dir": str(tmp_path)}))
    env = dict(os.environ, AXFPGA_TECHNIQUES=techniques)
    subprocess.run([sys.executable, "-m", "axfpga.explore.ops", str(sp), str(rp)], check=True, capture_output=True,
                   env=env)
    res = json.loads(rp.read_text())
    assert not res["errors"], res["errors"]
    return res


def _luts(path) -> int:
    from pyosys import libyosys as ys
    d = ys.Design()
    ys.run_pass(f"read_verilog -sv {path}; synth_xilinx -nodsp -noiopad -top m6; opt_clean", d)
    m = d.module(ys.IdString("\\m6"))
    return sum(1 for c in m.cells_.values() if c.type.str().startswith("\\LUT"))


def _sim(tmp_path, path, tag):
    """Exhaustive outputs of a cone that may instantiate LUT primitives (cells_sim.v appended)."""
    from axfpga.config import xilinx_sim_lib
    full = tmp_path / f"full_{tag}.v"
    full.write_text(open(path).read() + open(xilinx_sim_lib()).read())
    return _simulate(tmp_path, full, "m6", {"a": 6, "b": 6}, "y", 12, VECS, tag)


@needs_tools
def test_lir_k0_mapping_is_bit_exact(tmp_path):
    from axfpga.explore import lir
    from axfpga.operators import core
    (tmp_path / "m6.v").write_text(MUL)
    d, m = core.load(str(tmp_path / "m6.v"), "m6")
    assert lir.apply(d, m, 0) == []
    core.write(d, str(tmp_path / "k0.v"))
    assert "LUT6" in (tmp_path / "k0.v").read_text()
    assert _sim(tmp_path, tmp_path / "k0.v", "k0") == [v["a"] * v["b"] for v in VECS]


def test_lut_site_listed_only_with_lir(tmp_path):
    on = _ops(tmp_path, {}, sites=True)
    s = next(s for s in on["sites"] if s["id"] == "lut@cone")
    assert s["kind"] == "lut" and s["ops"] == ["lir"] and s["max_k"] >= 6
    off = _ops(tmp_path, {}, sites=True, techniques="")
    assert not any(s["id"] == "lut@cone" for s in off["sites"])


@needs_tools
def test_lir_exact_at_zero_then_smaller_with_monotone_error(tmp_path):
    ks = [0, 1, 2, 4, 6]
    res = _ops(tmp_path, {f"k{k}": {"lut@cone": {"op": "lir", "k": k}} for k in ks})
    exact = [v["a"] * v["b"] for v in VECS]
    base = _luts(tmp_path / "m6.v")
    med, luts = [], []
    for k in ks:
        p = res["written"][f"k{k}"]
        got = _sim(tmp_path, p, f"lir{k}")
        med.append(sum(abs(g - e) for g, e in zip(got, exact)) / len(exact))
        if k == 0:
            assert got == exact
        else:
            luts.append(_luts(p))
            assert luts[-1] < base, k
    assert all(x <= y for x, y in zip(med, med[1:])), med
    assert all(x >= y for x, y in zip(luts, luts[1:])), luts
    assert med[-1] > 0
