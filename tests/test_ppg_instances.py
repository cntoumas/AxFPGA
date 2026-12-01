"""Per-instance pruning of UB1BPPG array multipliers, checked exhaustively on a 4x4 multiplier."""

import shutil
from pathlib import Path

import pytest

from axfpga.ppg_instances import Hierarchy, compensation, diagonal_cells, fanin_instances, prune_instances

N = 4
CELLS = "\n".join(f"module UB1BPPG_{i}_{j}(O, IN1, IN2);\n  output O;\n  input IN1;\n  input IN2;\n"
                  f"  assign O = IN1 & IN2;\nendmodule" for i in range(N) for j in range(N))
ROWS = "\n".join(
    f"module ROW_{j}(O, IN1, IN2);\n  output [{N - 1}:0] O;\n  input [{N - 1}:0] IN1;\n  input IN2;\n"
    + "\n".join(f"  UB1BPPG_{i}_{j} U{i} (O[{i}], IN1[{i}], IN2);" for i in range(N)) + "\nendmodule"
    for j in range(N))
MUL = (f"module MUL(P, IN1, IN2);\n  output [{2 * N - 1}:0] P;\n  input [{N - 1}:0] IN1, IN2;\n"
       + "".join(f"  wire [{N - 1}:0] R{j};\n  ROW_{j} W{j} (R{j}, IN1, IN2[{j}]);\n" for j in range(N))
       + "  assign P = " + " + ".join(f"({{4'b0, R{j}}} << {j})" for j in range(N)) + ";\nendmodule")
TOP = """module qm(input [3:0] a, input [3:0] b, output [7:0] p);
  // MUL commented (p, a, b);
  MUL m0 (p, a, b);
endmodule
module top(input [3:0] a, input [3:0] b, input [3:0] c, output [7:0] y, output [7:0] z);
  qm u0 (.a(a), .b(b), .p(y));
  qm u1 (.a(b), .b(c), .p(z));
endmodule
"""
CODE = "\n".join([CELLS, ROWS, MUL, TOP])
VECTORS = [{"a": a, "b": b, "c": (a * 7 + b) % 16} for a in range(16) for b in range(16)]


def sim(tmp_path: Path, code: str, tag: str):
    from axfpga.activity_power import run_vector_sim
    src = tmp_path / f"{tag}.v"
    src.write_text(code)
    out = run_vector_sim([src], top="top", inputs=[("a", 4), ("b", 4), ("c", 4)], outputs=[("y", 8), ("z", 8)],
                         vectors=VECTORS, work_dir=tmp_path / tag, tag=tag)["outputs"]
    return [(int(o["y"]), int(o["z"])) for o in out]


def test_multiplier_instances_and_matrix():
    h = Hierarchy(CODE)
    assert h.multipliers("top") == {"u0": "qm", "u1": "qm"}
    cells = h.matrix("qm")
    assert len(cells) == 16 and cells[:3] == [(0, 0), (1, 0), (0, 1)]
    assert diagonal_cells(cells, 2) == 3


def test_fanin_keeps_only_the_relaxed_instance(tmp_path):
    src = tmp_path / "d.v"
    src.write_text(CODE)
    assert fanin_instances([src], "top", ["y"], ["u0", "u1"]) == {"u0"}


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")
def test_empty_plan_is_the_original(tmp_path):
    assert sim(tmp_path, prune_instances(CODE, "top", {}), "same") == sim(tmp_path, CODE, "orig")


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")
def test_partial_diagonal_error_and_other_instance_untouched(tmp_path):
    cells = Hierarchy(CODE).matrix("qm")
    dropped = cells[:diagonal_cells(cells, 2) + 2]          # diagonals 0, 1 and two cells of diagonal 2
    out = sim(tmp_path, prune_instances(CODE, "top", {"u0": {c: 0 for c in dropped}}), "p")
    exact = sim(tmp_path, CODE, "e")
    errs = [e[0] - o[0] for e, o in zip(exact, out)]
    assert max(errs) == sum(1 << (i + j) for i, j in dropped) and min(errs) == 0
    assert [o[1] for o in out] == [e[1] for e in exact]


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")
def test_compensation_reduces_mean_error(tmp_path):
    cells = Hierarchy(CODE).matrix("qm")
    dropped = cells[:diagonal_cells(cells, 3)]
    ones = compensation(dropped)
    assert ones and sum(1 << (i + j) for i, j in ones) <= sum(1 << (i + j) for i, j in dropped)
    exact = sim(tmp_path, CODE, "e")
    plain = sim(tmp_path, prune_instances(CODE, "top", {"u0": {c: 0 for c in dropped}}), "z")
    comp = sim(tmp_path, prune_instances(CODE, "top", {"u0": {c: int(c in ones) for c in dropped}}), "c")
    mean = lambda out: abs(sum(e[0] - o[0] for e, o in zip(exact, out)) / len(exact))
    assert mean(comp) < mean(plain)


def test_technique_genes_and_uniform_starts(tmp_path):
    from axfpga.explore.techniques import PpgDesignTechnique
    cells = Hierarchy(CODE).matrix("qm")
    t = PpgDesignTechnique(CODE, 7, None, top="top", instances={"u0": cells}, partial=True)
    assert [g["site"] for g in t.genes] == ["ppg@u0"] and t.genes[0]["max_k"] == 16 and t.method == "search"
    starts = t.single_site_genomes()
    assert starts[0] == {"ppg@u0": {"op": "cells", "k": 1, "comp": "zero"}}
    plan = t.plan({"ppg@u0": {"op": "cells", "k": 4, "comp": "zero"}})
    assert list(plan["u0"]) == cells[:4]
    d = PpgDesignTechnique(CODE, 7, None, top="top", instances={"u0": cells})
    assert len(d.plan({"ppg@u0": {"op": "depth", "k": 2, "comp": "zero"}})["u0"]) == 3
    assert PpgDesignTechnique(CODE, 7, None).method == "bisect"


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")
def test_row_perforation(tmp_path):
    from axfpga.explore.techniques import PpgDesignTechnique
    cells = Hierarchy(CODE).matrix("qm")
    t = PpgDesignTechnique(CODE, 7, None, top="top", instances={"u0": cells}, rows=True)
    choices = t.row_choices["u0"]
    assert len(choices) == 10 and choices[0] == (0, 1)
    k = choices.index((1, 2)) + 1
    plan = t.plan({"ppg@u0": {"op": "rows", "k": k, "comp": "zero"}})["u0"]
    assert sorted(plan) == sorted(c for c in cells if c[1] in (1, 2))
    out = sim(tmp_path, prune_instances(CODE, "top", {"u0": plan}), "r")
    exact = sim(tmp_path, CODE, "e")
    assert max(e[0] - o[0] for e, o in zip(exact, out)) == sum(1 << (i + j) for i, j in plan)
    assert t.genes[0]["ops"] == [("depth", 7), ("rows", 10)]
