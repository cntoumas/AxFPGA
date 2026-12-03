"""Gate-level arithmetic cones: column weights, gate sites and the gate operators, checked exhaustively."""
from pathlib import Path

import pytest

from axfpga.estimator import FpgaEstimator
from axfpga.explore import gates, ops
from axfpga.netsim import MappedNetlist, OutputSpec, check_errors
from axfpga.operators import core
from axfpga.quality.formats import NumberFormat

N = 4


def _array_multiplier() -> str:
    """4x4 unsigned array multiplier from AND gates and ripple rows of full adders, as one-bit assigns."""
    lines, n = [], [0]

    def new():
        n[0] += 1
        lines.append(f"  wire s{n[0]};")
        return f"s{n[0]}"

    def fa(a, b, c):
        s, co = new(), new()
        lines.append(f"  assign {s} = {a} ^ {b} ^ {c};")
        lines.append(f"  assign {co} = ({a} & {b}) | ({b} & {c}) | ({a} & {c});")
        return s, co

    pp = {}
    for j in range(N):
        for i in range(N):
            pp[i, j] = new()
            lines.append(f"  assign {pp[i, j]} = a[{i}] & b[{j}];")
    out = [pp[0, 0]]
    row = [pp[i, 0] for i in range(1, N)] + ["1'b0"]
    for j in range(1, N):
        carry, nxt = "1'b0", []
        for i in range(N):
            s, carry = fa(row[i], pp[i, j], carry)
            nxt.append(s)
        out.append(nxt[0])
        row = nxt[1:] + [carry]
    out += row
    lines += [f"  assign y[{k}] = {v};" for k, v in enumerate(out)]
    return "module gm (input [3:0] a, input [3:0] b, output [7:0] y);\n" + "\n".join(lines) + "\nendmodule\n"


@pytest.fixture(scope="module")
def cone(tmp_path_factory):
    d = tmp_path_factory.mktemp("gm")
    v = d / "gm.v"
    v.write_text(_array_multiplier())
    return d, v


def _mapped(d: Path, v: Path, tag: str) -> MappedNetlist:
    j = d / f"{tag}.json"
    FpgaEstimator(nodsp=True).evaluate_netlist(v, top_module="gm", out_mapped_vlog=d / f"{tag}_m.v", out_mapped_json=j,
                                               verify=False)
    return MappedNetlist(j, "gm")


def test_weights_of_an_array_multiplier(cone):
    _, v = cone
    design, m = core.load(str(v), "gm")
    gates.to_gates(design)
    view = gates.analyze(m)
    assert view is not None and view.mode == "mul" and len(view.pps) == N * N
    assert [p[1] for p in view.pps] == sorted(p[1] for p in view.pps)
    assert view.weighted == view.gates and view.top == 2 * N - 1
    sites = {s["id"]: s for s in ops.gate_sites(str(v), "gm", "y")}
    assert sites["gate@pp"]["max_gppg"] == N * N and sites["gate@col"]["max_gcut"] == 1


def test_gate_operators_exhaustively(cone):
    d, v = cone
    exact = _mapped(d, v, "exact")
    assert check_errors(exact, exact, [OutputSpec("y", NumberFormat("u").bind(8))])["y"]["wce"] == 0
    genomes = {"pp3": {"gate@pp": {"op": "gppg", "k": 3}}, "tr2": {"gate@col": {"op": "gtrunc", "k": 2}},
               "loa3": {"gate@col": {"op": "gloa", "k": 3}}, "cut1": {"gate@col": {"op": "gcut", "k": 1}},
               "both": {"gate@pp": {"op": "gppg", "k": 1}, "gate@col": {"op": "gloa", "k": 3}}}
    res = ops.run_batch({"cone": str(v), "module": "gm", "out_wire": "y", "genomes": genomes, "out_dir": str(d)})
    assert not res["errors"]
    wce = {}
    for name, p in res["written"].items():
        wce[name] = check_errors(exact, _mapped(d, Path(p), name), [OutputSpec("y", NumberFormat("u").bind(8))])["y"]["wce"]
    assert wce["pp3"] == 1 + 2 + 2           # a0b0 (weight 0), then a0b1 and a1b0 (weight 1)
    assert wce["tr2"] == 1 + 2 + 2           # every product below column 2, with the carries they make
    assert 0 < wce["loa3"] < 1 << 4 and 0 < wce["cut1"] and 0 < wce["both"]


def test_no_gate_sites_on_word_level_cones(tmp_path):
    v = tmp_path / "w.v"
    v.write_text("module w (input [3:0] a, input [3:0] b, output [7:0] y);\n  assign y = a * b;\nendmodule\n")
    assert ops.gate_sites(str(v), "w", "y") == []
    assert ops.gate_sites(str(v), "w", "y", "on") == []


def test_gate_sites_beside_word_level_arithmetic_only_when_on(cone, tmp_path):
    _, gv = cone
    v = tmp_path / "mix.v"
    v.write_text(gv.read_text().replace("module gm (input [3:0] a, input [3:0] b, output [7:0] y);",
                                        "module gm (input [3:0] a, input [3:0] b, input [7:0] c, output [7:0] y, output [7:0] z);\n"
                                        "  assign z = y + c;"))
    assert ops.gate_sites(str(v), "gm", "y") == []
    assert {s["id"] for s in ops.gate_sites(str(v), "gm", "y", "on")} == {"gate@pp", "gate@col"}
    assert ops.gate_sites(str(v), "gm", "y", "off") == []
