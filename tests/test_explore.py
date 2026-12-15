"""Design-space exploration (axfpga.explore): per-site operators, evaluator metrics, search strategies, Pareto."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from axfpga.explore.evaluate import error_metrics, violations
from axfpga.explore.search import Exploration, front_of, hypervolume, pareto
from axfpga.explore.stage import goal_key
from axfpga.explore.techniques import COMP_SET, CatalogTechnique, JointTechnique, genome_key

TOY = """module toy(a, b, sa, sb, p, s, sp);
  input [5:0] a;
  input [5:0] b;
  input signed [5:0] sa;
  input signed [5:0] sb;
  output [11:0] p;
  output [6:0] s;
  output signed [11:0] sp;
  assign s = a + b;
  assign p = a * b;
  assign sp = sa * sb;
endmodule
"""

CONE = """module cone1(a, b, y);
  input [3:0] a;
  input [3:0] b;
  output [4:0] y;
  assign y = a + b;
endmodule
"""


def _sgn(x, w):
    return x - (1 << w) if (x >> (w - 1)) & 1 else x


def _ppg_u(a, b, k, n=6):
    return sum(((a >> i) & 1) * ((b >> j) & 1) << (i + j) for i in range(n) for j in range(n) if i + j >= k) & 0xFFF


def _ppg_s(a, b, k, n=6):
    A, B = [(a >> i) & 1 for i in range(n)], [(b >> i) & 1 for i in range(n)]
    t = sum(A[i] * B[j] << (i + j) for i in range(n - 1) for j in range(n - 1) if i + j >= k)
    t += A[n - 1] * B[n - 1] << (2 * n - 2) if 2 * n - 2 >= k else 0
    t -= sum(A[n - 1] * B[j] << (n - 1 + j) for j in range(n - 1) if n - 1 + j >= k)
    t -= sum(A[i] * B[n - 1] << (i + n - 1) for i in range(n - 1) if i + n - 1 >= k)
    return _sgn(t & 0xFFF, 12)


def _apply(tmp_path, genomes):
    src = tmp_path / "toy.v"
    src.write_text(TOY)
    spec = {"cone": str(src), "out_wire": "s", "genomes": genomes, "out_dir": str(tmp_path), "list_sites": True}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    subprocess.run([sys.executable, "-m", "axfpga.explore.ops", str(tmp_path / "spec.json"), str(tmp_path / "res.json")],
                   check=True, capture_output=True)
    return json.loads((tmp_path / "res.json").read_text())


def _simulate(tmp_path, path):
    tb = tmp_path / "tb.v"
    out = tmp_path / "o.txt"
    tb.write_text(f"""module tb; reg [5:0] a,b; wire [11:0] p; wire [6:0] s; wire signed [11:0] sp; integer i,j,f;
toy u(.a(a),.b(b),.sa(a),.sb(b),.p(p),.s(s),.sp(sp));
initial begin f=$fopen("{out}"); for(i=0;i<64;i=i+1) for(j=0;j<64;j=j+1) begin a=i;b=j; #1 $fdisplay(f,"%0d %0d %0d",p,s,sp); end $fclose(f); $finish; end endmodule""")
    subprocess.run(f"iverilog -g2012 -o {tmp_path}/t.vvp {tb} {path} && vvp {tmp_path}/t.vvp", shell=True, check=True,
                   capture_output=True)
    return [tuple(int(x) for x in ln.split()) for ln in out.read_text().split("\n") if ln.strip()]


def test_sites_and_operators_match_models(tmp_path):
    res = _apply(tmp_path, {})
    ids = {s["id"]: s for s in res["sites"]}
    add = next(i for i in ids if i.startswith("add@"))
    muls = sorted(i for i in ids if i.startswith("mul@"))
    assert "out@s" in ids and "wire@a" in ids and len(muls) == 2
    assert ids[add]["ops"] == ["trunc", "loa", "lpa", "nibble"] and "ppg" in ids[muls[0]]["ops"]
    genomes = {"loa2": {add: {"op": "loa", "k": 2}}, "nib1": {add: {"op": "nibble", "k": 1}},
               "ppg4": {muls[0]: {"op": "ppg", "k": 4}}, "sppg4": {muls[1]: {"op": "ppg", "k": 4}},
               "wire2": {"wire@a": {"op": "wire", "k": 2, "comp": "mid"}}, "out2": {"out@s": {"op": "out", "k": 2, "comp": "mid"}},
               "mixed": {add: {"op": "loa", "k": 2}, muls[0]: {"op": "ppg", "k": 4}, muls[1]: {"op": "ppg", "k": 4}}}
    res = _apply(tmp_path, genomes)
    assert not res["errors"]

    def model(name, a, b):
        p, s, sp = a * b, a + b, _sgn(a, 6) * _sgn(b, 6)
        if name in ("loa2", "mixed"):
            s = (((a >> 2) + (b >> 2) + ((a >> 1) & (b >> 1) & 1)) << 2) | ((a | b) & 3)
        if name == "nib1":
            s = (((a & 15) + (b & 15)) & 15) | (((a >> 4) + (b >> 4)) << 4)
        if name in ("ppg4", "mixed"):
            p = _ppg_u(a, b, 4)
        if name in ("sppg4", "mixed"):
            sp = _ppg_s(a, b, 4)
        if name == "wire2":
            aa = (a & ~3) | 2
            p, s = aa * b, aa + b
        if name == "out2":
            s = (s & ~3) | 2
        return p & 0xFFF, s & 0x7F, sp

    for name, path in res["written"].items():
        got = _simulate(tmp_path, path)
        bad = [(i, g) for i, g in enumerate(got) if g != model(name, *divmod(i, 64))]
        assert not bad, f"{name}: {len(bad)} mismatches, first {bad[0]}"


def test_error_metrics_and_violations():
    e = np.array([10.0, 20.0, 0.0, 5.0])
    a = np.array([10.0, 18.0, 1.0, 5.0])
    m = error_metrics(e, a, 8)
    assert m["wce"] == 2 and m["er"] == 0.5 and m["med"] == 0.75 and m["bias"] == pytest.approx(-0.25)
    assert m["mred"] == pytest.approx((0 + 0.1 + 0) / 3) and m["wce_pct"] == pytest.approx(200 / 255)
    msgs, v = violations(m, {"wce": 1.0, "med": 1.0})
    assert msgs == ["wce 2 > 1"] and v == pytest.approx(1.0)


def test_pareto_and_hypervolume():
    pts = [(10, 5, "a"), (8, 7, "b"), (12, 1, "c"), (9, 9, "d"), (8, 8, "e")]
    assert [t for _, _, t in pareto(pts)] == ["b", "a", "c"]
    assert hypervolume([(5, 0, None)], 10, 1) == pytest.approx(0.5)
    assert hypervolume([], 10, 1) == 0.0


def test_pareto_and_hypervolume_with_three_objectives():
    pts = [(10, 5, 3, "a"), (8, 7, 3, "b"), (10, 5, 4, "dominated"), (12, 1, 9, "c"), (8, 7, 3, "duplicate")]
    assert [p[-1] for p in pareto(pts)] == ["b", "a", "c"]
    assert hypervolume([(5, 5, 5, None)], 10, 10, 10) == pytest.approx(0.125)
    # two boxes of 0.5 x 0.5 x 0.8 and 0.8 x 0.5 x 0.5 overlap in 0.5 x 0.5 x 0.5
    assert hypervolume([(5, 5, 2, None), (2, 5, 5, None)], 10, 10, 10) == pytest.approx(0.2 + 0.2 - 0.125)
    assert hypervolume([(11, 1, 1, None)], 10, 10, 10) == 0.0          # worse than the reference in one objective


def test_front_and_goal_order():
    rows = [{"id": "a", "objectives": [10, 2.0, 5], "errors": {"wce": 1}}, {"id": "b", "objectives": [12, 1.0, 5], "errors": {"wce": 1}},
            {"id": "c", "objectives": [12, 3.0, 3], "errors": {"wce": 1}}, {"id": "d", "objectives": [13, 3.0, 5], "errors": {"wce": 0}},
            {"id": "e", "objectives": None}]
    front = front_of(rows)
    assert {r["id"] for r in front} == {"a", "b", "c"}
    assert [min(front, key=lambda r: goal_key(r, g))["id"] for g in ("area", "power", "timing")] == ["a", "b", "c"]


def test_genome_key_ignores_untouched_sites():
    assert genome_key({"x": {"op": "trunc", "k": 0}, "y": {"op": "trunc", "k": 2}}) == genome_key({"y": {"op": "trunc", "k": 2}})


class _FakeEval:
    """Cost falls with depth, error grows with depth; feasible up to error 4."""
    base_cost = 100.0
    limits = {"wce": 4.0}

    def __init__(self):
        self.n = 0

    def evaluate(self, path):
        self.n += 1
        g = json.loads(Path(path).read_text())
        k = sum(v["k"] for v in g.values()) if g and "index" not in g else g.get("index", 0)
        err = float(k)
        feas = err <= 4
        return {"ok": True, "feasible": feas, "errors": {"wce": err}, "violation": 0 if feas else err - 4,
                "violations": [] if feas else ["wce"], "cost": 100 - 5 * k if feas else None, "luts": None,
                "dsps": 0, "carry4": 0}

    def fitness(self, rec):
        return rec["cost"] if rec["feasible"] else 1000.0


class _JsonTech(JointTechnique):
    def __init__(self, sites):
        super().__init__(sites, Path("unused.v"), "m", None)

    def materialize(self, genomes, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        out = {}
        for n, g in genomes.items():
            p = out_dir / f"{n}.json"
            p.write_text(json.dumps(g))
            out[n] = p
        return out


SITES = [{"id": f"add@x:{i}", "kind": "add", "ops": ["trunc"], "max_k": 3, "weight": 10 - i, "y_width": 8} for i in range(3)]


def test_exhaustive_when_space_fits_budget(tmp_path):
    t = _JsonTech(SITES[:1])
    assert t.size() == 1 + 3 * len(COMP_SET)
    s = Exploration(t, _FakeEval(), tmp_path, budget_fe=50, jobs=1).run()
    assert s["strategy"] == "exhaustive" and s["evaluations"] == 7
    assert s["best"]["cost"] == 85


@pytest.mark.parametrize("algo", ["NSGA2", "PMOTS", "OriginalTS", "EliteSingleGA", "OriginalSA", "random", "greedy"])
def test_search_finds_feasible_optimum_and_is_seeded(tmp_path, algo):
    if algo.startswith(("Original", "Elite")):
        pytest.importorskip("mealpy")         # optional: the single-objective baselines
    t = _JsonTech(SITES)
    s1 = Exploration(t, _FakeEval(), tmp_path / "a", algorithm=algo, budget_fe=60, jobs=1, seed=3, sweep=False).run()
    s2 = Exploration(t, _FakeEval(), tmp_path / "b", algorithm=algo, budget_fe=60, jobs=1, seed=3, sweep=False).run()
    assert s1["best"] is not None and s1["best"]["cost"] < 100
    assert s1["best"]["cost"] == s2["best"]["cost"]
    assert s1["front"] and all(r["feasible"] for r in s1["front"])


class _TradeoffEval(_FakeEval):
    """LUTs fall with the depth of sites 0-1, power with the depth of sites 2-3 (and rises with sites 0-1)."""
    base = {"power_mw": 50.0, "luts": 100.0, "carry4": 0, "ffs": 0, "dsps": 0, "cost": 100.0}

    def evaluate(self, path):
        g = json.loads(Path(path).read_text())
        ka = sum(v["k"] for s, v in g.items() if s.endswith((":0", ":1")))
        kb = sum(v["k"] for s, v in g.items() if s.endswith((":2", ":3")))
        feas = ka + kb <= 6
        lcs = 100 - 4 * ka
        return {"ok": True, "feasible": feas, "errors": {"wce": float(ka + kb)}, "violation": 0 if feas else ka + kb - 6,
                "violations": [] if feas else ["wce"], "cost": lcs if feas else None, "luts": lcs, "carry4": 0,
                "ffs": 0, "dsps": 0, "carry4": 0, "power_mw": 50.0 - 3 * kb + 2 * ka}


SITES4 = [{"id": f"add@x:{i}", "kind": "add", "ops": ["trunc"], "max_k": 4, "weight": 10 - i, "y_width": 8} for i in range(4)]


def test_pmots_archive_is_a_capped_deterministic_front(tmp_path, monkeypatch):
    import axfpga.explore.search as search
    monkeypatch.setattr(search, "PMOTS_ARCHIVE", 4)
    runs = []
    for d in ("a", "b"):
        ex = Exploration(_JsonTech(SITES4), _TradeoffEval(), tmp_path / d, algorithm="PMOTS", budget_fe=120, jobs=4,
                         seed=5, sweep=False)
        s = ex.run()
        arch = ex.mo_archive
        assert 1 < len(arch) <= 4
        objs = [tuple(r["mo_objectives"]) for r in arch]
        assert not any(all(x <= y for x, y in zip(a, b)) and a != b for a in objs for b in objs)
        assert s["mo_hypervolume"] > 0 and s["mo_reference"] == [50.0, 100.0, 0.0, 0.0, 0.0]
        runs.append(sorted(objs))
    assert runs[0] == runs[1]


def test_pmots_finds_both_ends_of_the_tradeoff(tmp_path):
    ex = Exploration(_JsonTech(SITES4), _TradeoffEval(), tmp_path, algorithm="PMOTS", budget_fe=300, jobs=1, seed=2,
                     sweep=False)
    ex.run()
    objs = [r["mo_objectives"] for r in ex.mo_archive]
    assert min(o[1] for o in objs) <= 100 - 4 * 6        # all depth on the LUT sites
    assert min(o[0] for o in objs) <= 50 - 3 * 6         # all depth on the power sites


def test_catalog_enumerates_every_candidate(tmp_path):
    files = []
    for i in range(3):
        p = tmp_path / f"c{i}.json"
        p.write_text(json.dumps({"index": i}))
        files.append((f"cand{i}", p))
    t = CatalogTechnique("demo", "demo family", files)
    s = Exploration(t, _FakeEval(), tmp_path / "x", budget_fe=1, jobs=1).run()
    assert s["strategy"] == "exhaustive" and s["evaluations"] == 3 and s["best"]["describe"] == "cand2"


def test_output_site_survives_the_site_cap():
    sites = [{"id": f"add@x:{i}", "kind": "add", "ops": ["trunc"], "max_k": 3, "weight": 100 - i, "y_width": 8} for i in range(50)]
    sites.append({"id": "out@y", "kind": "out", "ops": ["out"], "max_k": 7, "weight": 8, "y_width": 8})
    t = JointTechnique(sites, Path("unused.v"), "m", "y", max_sites=40)
    ids = [g["site"] for g in t.genes]
    assert len(ids) == 40 and "out@y" in ids


MIXED = [{"id": "add@x:0", "kind": "add", "ops": ["trunc", "loa", "nibble"], "max_k": 6, "max_loa": 6, "max_nibble": 1,
          "weight": 9, "y_width": 8},
         {"id": "mul@x:1", "kind": "mul", "ops": ["trunc", "ppg"], "max_k": 4, "max_ppg": 10, "weight": 8, "y_width": 16},
         {"id": "out@y", "kind": "out", "ops": ["out"], "max_k": 7, "weight": 8, "y_width": 8}]


def test_joint_genes_choose_operator_depth_and_correction():
    t = JointTechnique(MIXED, Path("unused.v"), "m", "y")
    assert [[op for op, _ in t.ops_of(g)] for g in t.genes] == [["trunc", "loa", "nibble"], ["trunc", "ppg"], ["out"]]
    assert t.size() == (1 + 6 * 2 + 6 + 1) * (1 + 4 * 2 + 10) * (1 + 7 * 2)
    g = t.vector_to_genome([5, 9, 0], ["mid", "mid", "zero"], [1, 1, 0])
    assert g == {"add@x:0": {"op": "loa", "k": 5, "comp": "zero"},          # LOA takes no correction
                 "mul@x:1": {"op": "ppg", "k": 9, "comp": "zero"}}           # depth 0 leaves the output site exact
    assert t.vector_to_genome([5, 9, 3], ["mid", "zero", "mid"], [2, 0, 0]) == {
        "add@x:0": {"op": "nibble", "k": 1, "comp": "zero"},                 # depth clipped to the operator's maximum
        "mul@x:1": {"op": "trunc", "k": 4, "comp": "zero"}, "out@y": {"op": "out", "k": 3, "comp": "mid"}}
    singles = t.single_site_genomes()
    assert {(sid, v["op"]) for g in singles for sid, v in g.items()} == {
        ("add@x:0", "trunc"), ("add@x:0", "loa"), ("add@x:0", "nibble"), ("mul@x:1", "trunc"), ("mul@x:1", "ppg"), ("out@y", "out")}
    assert JointTechnique(MIXED, Path("unused.v"), "m", "y", only=["loa"]).size() == 1 + 6


class _ThreeObjectives(_FakeEval):
    """Truncation is cheap, LOA is shallow, pruning saves power: the three corners need different operators."""
    base_objectives = (100.0, 10.0, 8.0)

    def evaluate(self, path):
        g = json.loads(Path(path).read_text())
        err = float(sum(v["k"] for v in g.values()))
        feas = err <= 6
        k = {op: sum(v["k"] for v in g.values() if v["op"] == op) for op in ("trunc", "loa", "nibble", "ppg", "out")}
        rec = {"ok": True, "feasible": feas, "errors": {"wce": err}, "violation": 0 if feas else err - 6,
               "violations": [] if feas else ["wce"], "cost": None, "luts": None, "dsps": 0, "carry4": 0}
        if feas:
            rec.update(cost=100 - 6 * k["trunc"] - 2 * k["out"] - k["loa"] - k["ppg"], power_mw=10 - 1.2 * k["ppg"] - 0.2 * k["trunc"],
                       depth=8 - k["loa"] - 2 * k["nibble"])
        return rec

    def objectives(self, rec):
        return float(rec["cost"]), float(rec["power_mw"]), float(rec["depth"])

    def fitness(self, rec):
        return sum(o / b for o, b in zip(self.objectives(rec), self.base_objectives)) if rec["feasible"] else 1000.0


def test_nsga2_front_mixes_operators_and_is_seeded(tmp_path):
    def run(d):
        t = _JsonTech(MIXED)
        return Exploration(t, _ThreeObjectives(), tmp_path / d, algorithm="NSGA2", budget_fe=400, jobs=1, seed=5,
                           population=20).run()
    s1, s2 = run("a"), run("b")
    front = s1["front"]
    assert len(front) >= 3 and all(r["feasible"] for r in front)
    assert [r["objectives"] for r in front] == [r["objectives"] for r in s2["front"]]            # same seed, same front
    assert any(len({v["op"] for v in r["genome"].values()}) >= 2 for r in front)                 # a point combining operators
    assert min(r["cost"] for r in front) <= 70 and min(r["depth"] for r in front) <= 3           # area and timing corners
    assert 0.0 < s1["hypervolume"] < 1.0 and s1["reference"] == [100.0, 10.0, 8.0]


def test_island_nsga2_is_seeded_and_keeps_the_front(tmp_path):
    def run(d, islands):
        t = _JsonTech(MIXED)
        return Exploration(t, _ThreeObjectives(), tmp_path / d, algorithm="NSGA2", budget_fe=600, jobs=4, seed=5,
                           population=20, islands=islands).run()
    s1, s2 = run("a", 3), run("b", 3)
    assert s1["islands"] == 3
    assert [r["objectives"] for r in s1["front"]] == [r["objectives"] for r in s2["front"]]       # same seed, same front
    one = run("c", 1)
    assert s1["hypervolume"] >= 0.9 * one["hypervolume"]
    assert len(s1["front"]) >= 3


class _MergeEval(_FakeEval):
    """Two independent zero-error sites saving 30 and 20, a lossy site; errors add, feasible up to 4."""
    base_cost = 200.0
    SAVE = {"add@x:0": (30, 0.0), "add@x:1": (20, 0.0), "add@x:2": (5, 3.0)}

    def evaluate(self, path):
        self.n += 1
        g = json.loads(Path(path).read_text())
        saved = sum(self.SAVE[s][0] * v["k"] for s, v in g.items())
        err = sum(self.SAVE[s][1] * v["k"] for s, v in g.items())
        feas = err <= 4
        return {"ok": True, "feasible": feas, "errors": {"wce": err}, "violation": 0 if feas else err - 4,
                "violations": [] if feas else ["wce"], "cost": 200 - saved if feas else None, "luts": None,
                "dsps": 0, "carry4": 0}


def test_merge_composes_independent_sweep_wins(tmp_path):
    ex = Exploration(_JsonTech(SITES), _MergeEval(), tmp_path, algorithm="NSGA2", budget_fe=60, jobs=2, seed=1, sweep=True)
    ex.run()
    merged = [r for r in ex.archive if r["phase"] == "merge" and r["feasible"]]
    assert merged and min(r["cost"] for r in merged) <= 200 - 30 * 2 - 20 * 2
