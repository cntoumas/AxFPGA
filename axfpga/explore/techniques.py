"""Search spaces: the joint per-site genome, per-LUT rewrites, whole-Cone candidates, design-level techniques."""

from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from axfpga.explore import lutnet
from axfpga.explore.gates import CUT

COMP_SET = ("zero", "mid")


def genome_key(g: Dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in sorted(g.items()) if not (isinstance(v, dict) and int(v.get("k", 0)) == 0)},
                      sort_keys=True)


def _short(key: str) -> str:
    return hashlib.sha1(key.encode()).hexdigest()[:12]


COMP_OPS = ("trunc", "wire", "out", "depth", "cells", "rows")      # operators that take a correction constant
STACK = "|"                # stacked gene: "<site>|<operator>"


class Technique:
    name = "base"
    level = "cone"             # "cone" (ConeEvaluator) or "design" (DesignEvaluator)
    method = "search"          # "search", "bisect" (monotone 1-D depth) or "enumerate"
    description = ""

    def __init__(self) -> None:
        self.genes: List[Dict[str, Any]] = []   # [{"site": id, "op": op, "max_k": int, "comp": bool, "ops"?: [(op, max_k)]}]

    # space -----------------------------------------------------------------
    @staticmethod
    def ops_of(gene: Dict[str, Any]) -> List[Tuple[str, int]]:
        """(operator, deepest setting) choices of a gene."""
        return [tuple(o) for o in gene.get("ops") or [(gene["op"], gene["max_k"])]]

    @staticmethod
    def takes_comp(gene: Dict[str, Any], op: str) -> bool:
        return bool(gene.get("comp")) and ("ops" not in gene or op in COMP_OPS)

    def settings(self, gene: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Every non-exact setting of one gene."""
        out = []
        for op, mk in self.ops_of(gene):
            for k in range(1, mk + 1):
                for c in (COMP_SET if self.takes_comp(gene, op) else ("zero",)):
                    out.append({"op": op, "k": k, "comp": c})
        return out

    def size(self) -> int:
        n = 1
        for g in self.genes:
            n *= 1 + len(self.settings(g))
            if n > 10 ** 12:
                return n
        return n

    def dims(self) -> int:
        return len(self.genes)

    def gene_value(self, gene: Dict[str, Any], k: int, comp: str = "zero", op_index: int = 0) -> Optional[Dict[str, Any]]:
        """Setting of one gene from its three numbers; None when the site stays exact."""
        ops = self.ops_of(gene)
        op, mk = ops[int(op_index) % len(ops)]
        k = min(int(k), mk)
        if k <= 0:
            return None
        return {"op": op, "k": k, "comp": comp if self.takes_comp(gene, op) else "zero"}

    def vector_to_genome(self, ks: Sequence[int], comps: Optional[Sequence[str]] = None,
                         ops: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        """Genome from one depth per gene, one correction per gene that takes one and one operator index per gene."""
        g: Dict[str, Any] = {}
        ci = 0
        for i, (gene, k) in enumerate(zip(self.genes, ks)):
            comp = "zero"
            if gene.get("comp"):
                comp = comps[ci] if comps is not None else "zero"
                ci += 1
            v = self.gene_value(gene, k, comp, ops[i] if ops is not None else 0)
            if v is not None:
                g[gene["site"]] = v
        return g

    def all_genomes(self) -> Iterable[Dict[str, Any]]:
        ranges = [[None] + self.settings(gene) for gene in self.genes]
        for combo in itertools.product(*ranges):
            yield {gene["site"]: dict(v) for gene, v in zip(self.genes, combo) if v is not None}

    def single_site_genomes(self, ks_per_site: int = 2) -> List[Dict[str, Any]]:
        """One-site genomes: every operator of every site at depth 1, then at a deeper setting."""
        out = [{g["site"]: {"op": op, "k": 1, "comp": "zero"}} for g in self.genes for op, mk in self.ops_of(g) if mk >= 1]
        if ks_per_site >= 2:
            for g in self.genes:
                for op, mk in self.ops_of(g):
                    k = max(1, (mk + 1) // 2)
                    if 1 < k <= mk:
                        out.append({g["site"]: {"op": op, "k": k, "comp": "zero"}})
        return out

    def canonical(self, genome: Dict[str, Any]) -> Dict[str, Any]:
        """The genome with settings that change nothing removed (one netlist, one genome)."""
        return genome

    # candidates -----------------------------------------------------------
    def materialize(self, genomes: Dict[str, Dict[str, Any]], out_dir: Path) -> Dict[str, Path]:
        raise NotImplementedError

    def describe(self, genome: Dict[str, Any]) -> str:
        parts = [f"{sid}:{v.get('op', '')}{v['k']}{('/' + v['comp']) if v.get('comp', 'zero') != 'zero' else ''}"
                 for sid, v in sorted(genome.items()) if isinstance(v, dict) and v.get("k", 0)]
        return ", ".join(parts) if parts else "exact"


class JointTechnique(Technique):
    """One gene per Site: which operator (or none), how deep, which correction constant."""

    name = "joint"
    description = ("per site: truncation with correction, lower-part OR adder, carry cut at 4-bit segments "
                   "or partial-product pruning, and its depth")
    FAMILY = {"trunc": "trunc", "wire": "trunc", "out": "trunc", "loa": "loa", "nibble": "nibble", "ppg": "ppg",
              "gppg": "ppg", "gtrunc": "trunc", "gloa": "loa", "gcut": "nibble"}
    MAX_OF = {"trunc": "max_k", "wire": "max_k", "out": "max_k", "loa": "max_loa", "nibble": "max_nibble", "ppg": "max_ppg",
              "gppg": "max_gppg", "gtrunc": "max_gtrunc", "gloa": "max_gloa", "gcut": "max_gcut"}
    MAX_DEPTH = 24
    MAX_PRODUCTS = 1024        # gppg counts partial products, not columns

    def __init__(self, sites: Sequence[Dict[str, Any]], cone_v: Path, module: str, out_wire: Optional[str],
                 max_sites: int = 40, only: Optional[Sequence[str]] = None, stack: bool = False):
        super().__init__()
        self.stack = stack
        self.cone_v, self.module, self.out_wire = Path(cone_v), module, out_wire
        self.sites = []
        for s in sites:
            ops = [(op, min(int(s.get(self.MAX_OF[op]) or 0), self.MAX_PRODUCTS if op == "gppg" else self.MAX_DEPTH))
                   for op in s.get("ops", [])
                   if op in self.FAMILY and (only is None or self.FAMILY[op] in only)]
            ops = [(op, mk) for op, mk in ops if mk >= 1]
            if not ops:
                continue
            self.sites.append(s)
            self.genes.append({"site": s["id"], "ops": ops, "op": ops[0][0], "max_k": max(mk for _, mk in ops),
                               "comp": any(op in COMP_OPS for op, _ in ops), "kind": s["kind"], "width": s.get("y_width")})
        if len(self.genes) > max_sites:
            # the output site first, then the heaviest sites
            ranked = sorted(range(len(self.genes)), key=lambda i: (self.sites[i]["kind"] != "out",
                                                                   -(self.sites[i].get("weight") or 0), self.genes[i]["site"]))
            keep = sorted(ranked[:max_sites])
            self.genes = [self.genes[i] for i in keep]
            self.sites = [self.sites[i] for i in keep]
        if stack:
            # one gene per operator of a site: depth 0 leaves the operator out, so the search picks any combination
            self.genes = [{"site": f"{g['site']}{STACK}{op}", "base": g["site"], "op": op, "max_k": mk,
                           "comp": op in COMP_OPS, "kind": g["kind"], "width": g["width"]}
                          for g in self.genes for op, mk in g["ops"]]
        self._by_id = {s["id"]: s for s in self.sites}

    def canonical(self, genome: Dict[str, Any]) -> Dict[str, Any]:
        """Stacked settings already covered by another operator are dropped: a lower-part OR or a partial-product
        pruning no deeper than the operand truncation, and below the truncated gate columns a lower-part OR, carry cuts
        or pruned partial products."""
        if not self.stack:
            return genome
        per: Dict[str, Dict[str, int]] = {}
        for key, v in genome.items():
            if STACK in key and isinstance(v, dict):
                sid, op = key.split(STACK, 1)
                per.setdefault(sid, {})[op] = int(v.get("k", 0))
        for sid, ks in per.items():
            s, drop = self._by_id.get(sid, {}), set()
            tr = ks.get("trunc", 0)
            if tr and s.get("a") and s.get("b") and not (s["a"]["const"] or s["b"]["const"]):
                cover = min(tr, s["a"]["eff_width"] - 1, s["b"]["eff_width"] - 1)
                drop |= {op for op in ("loa", "ppg") if 0 < ks.get(op, 0) <= cover}
                if ks.get("nibble", 0) and (not ks.get("loa", 0) or "loa" in drop) and CUT * ks["nibble"] <= cover:
                    drop.add("nibble")
            gt = ks.get("gtrunc", 0)
            if gt:
                if 0 < ks.get("gloa", 0) <= gt:
                    drop.add("gloa")
                if ks.get("gcut", 0) and CUT * ks["gcut"] < gt:
                    drop.add("gcut")
            for op in drop & set(ks):
                genome = {k: v for k, v in genome.items() if k != f"{sid}{STACK}{op}"}
        pp, gt = per.get("gate@pp", {}).get("gppg", 0), per.get("gate@col", {}).get("gtrunc", 0)
        weights = self._by_id.get("gate@pp", {}).get("pp_weights") or []
        if pp and gt and len(weights) >= pp and weights[pp - 1] < gt:
            genome = {k: v for k, v in genome.items() if k != f"gate@pp{STACK}gppg"}     # products in truncated columns
        return genome

    def materialize(self, genomes: Dict[str, Dict[str, Any]], out_dir: Path) -> Dict[str, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = _short(json.dumps(sorted(genomes), sort_keys=True) + str(threading.get_ident()))
        spec = {"cone": str(self.cone_v), "module": self.module, "out_wire": self.out_wire,
                "genomes": genomes, "out_dir": str(out_dir)}
        sp, rp = out_dir / f"spec_{tag}.json", out_dir / f"res_{tag}.json"
        sp.write_text(json.dumps(spec))
        proc = subprocess.run([sys.executable, "-m", "axfpga.explore.ops", str(sp), str(rp)], capture_output=True,
                              text=True, timeout=1800)
        sp.unlink(missing_ok=True)
        if proc.returncode != 0 or not rp.exists():
            raise RuntimeError(f"ops batch failed: {proc.stderr[-400:]}")
        res = json.loads(rp.read_text())
        rp.unlink(missing_ok=True)
        return {n: Path(p) for n, p in res["written"].items()}


class LutTechnique(Technique):
    """Per-LUT approximate rewrites (pyALS catalog) on the cone's 4-LUT mapping."""

    name = "pyals_lut"
    description = "per-LUT approximate rewrite (pyALS catalog: distance 1/2, input dropping, constant 0)"

    def __init__(self, net: lutnet.LutNet, catalog: Any):
        super().__init__()
        self.net, self.catalog = net, catalog
        self.sites = net.sites
        self._lock = threading.Lock()
        for s in net.sites:
            self.genes.append({"site": s["id"], "op": "lut", "max_k": s["max_k"], "comp": False, "kind": "lut",
                               "significance": s["significance"]})

    def materialize(self, genomes: Dict[str, Dict[str, Any]], out_dir: Path) -> Dict[str, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        out = {}
        for name, g in genomes.items():
            genes = {int(sid.split("@")[1]): int(v["k"]) for sid, v in g.items() if int(v.get("k", 0)) > 0}
            with self._lock:                       # the catalog cache is a sqlite connection
                text, _ = self.net.apply(genes, self.catalog)
            p = out_dir / f"{name}.v"
            p.write_text(text)
            out[name] = p
        return out

    def describe(self, genome: Dict[str, Any]) -> str:
        parts = [f"{sid}:{lutnet.GENE_NAMES[int(v['k'])]}" for sid, v in sorted(genome.items()) if int(v.get("k", 0)) > 0]
        return ", ".join(parts) if parts else "exact"


class CatalogTechnique(Technique):
    """A fixed list of whole-cone candidates (techniques that rewrite the whole cone with one parameter)."""

    method = "enumerate"

    def __init__(self, name: str, description: str, candidates: Sequence[Tuple[str, Path]]):
        super().__init__()
        self.name, self.description = name, description
        self.candidates = list(candidates)
        self.sites = []

    def size(self) -> int:
        return len(self.candidates)

    def dims(self) -> int:
        return 1

    def all_genomes(self) -> Iterable[Dict[str, Any]]:
        for i in range(len(self.candidates)):
            yield {"index": i}

    def single_site_genomes(self, ks_per_site: int = 2) -> List[Dict[str, Any]]:
        return []

    def materialize(self, genomes: Dict[str, Dict[str, Any]], out_dir: Path) -> Dict[str, Path]:
        return {n: Path(self.candidates[int(g["index"])][1]) for n, g in genomes.items()}

    def describe(self, genome: Dict[str, Any]) -> str:
        return self.candidates[int(genome["index"])][0] if "index" in genome else "exact"


class PpgDesignTechnique(Technique):
    """Anti-diagonal pruning of the design's array multipliers (UB1BPPG cells): one depth for all of them, or a
    gene per multiplier instance (depth, or cells dropped in weight order with ``partial``), with optional
    compensation (dropped cells tied to 1 for a quarter of the dropped weight)."""

    name = "ppg_design"
    level = "design"
    method = "bisect"
    description = "partial-product pruning of the design's array multipliers (anti-diagonal depth)"

    def __init__(self, code: str, k_max: int, pruner: Any, top: Optional[str] = None,
                 instances: Optional[Dict[str, Sequence[Tuple[int, int]]]] = None, partial: bool = False,
                 comp: bool = False, rows: bool = False):
        super().__init__()
        self.code, self.k_max, self.pruner, self.top = code, k_max, pruner, top
        self.instances = {p: list(c) for p, c in (instances or {}).items()}
        self.sites = []
        if not self.instances:
            self.genes = [{"site": "ppg@design", "op": "ppg", "max_k": k_max, "comp": False, "kind": "ppg"}]
            return
        from axfpga.ppg_instances import Hierarchy
        self.hier = Hierarchy(code)
        self.method = "search"
        self.description = "partial-product pruning per multiplier instance" + (" (cells in weight order)" if partial else "")
        self.row_choices: Dict[str, List[Tuple[int, int]]] = {}
        for p, cells in self.instances.items():
            mk = len(cells) if partial else max(i + j for i, j in cells) + 1
            gene = {"site": f"ppg@{p}", "op": "cells" if partial else "depth", "max_k": mk, "comp": comp, "kind": "ppg"}
            if rows:
                self.row_choices[p] = _row_choices(cells)
                gene["ops"] = [(gene["op"], mk), ("rows", len(self.row_choices[p]))]
            self.genes.append(gene)
            self.sites.append({"id": f"ppg@{p}", "kind": "ppg"})

    def size(self) -> int:
        return super().size() if self.instances else self.k_max

    def all_genomes(self) -> Iterable[Dict[str, Any]]:
        if self.instances:
            yield from super().all_genomes()
            return
        for k in range(1, self.k_max + 1):
            yield {"k": k}

    def single_site_genomes(self, ks_per_site: int = 2) -> List[Dict[str, Any]]:
        """Every instance at the same whole-diagonal depth (the single-depth points), every depth."""
        if not self.instances:
            return []
        from axfpga.ppg_instances import diagonal_cells
        out = []
        for d in range(1, self.k_max + 1):
            g = {}
            for gene, cells in zip(self.genes, self.instances.values()):
                k = diagonal_cells(cells, d) if gene["op"] == "cells" else d
                if 0 < k <= gene["max_k"]:
                    g[gene["site"]] = {"op": gene["op"], "k": k, "comp": "zero"}
            if g:
                out.append(g)
        return out

    def plan(self, genome: Dict[str, Any]) -> Dict[str, Dict[Tuple[int, int], int]]:
        """Instance path -> {dropped cell: constant}."""
        from axfpga.ppg_instances import compensation, diagonal_cells
        out = {}
        for p, cells in self.instances.items():
            v = genome.get(f"ppg@{p}") or {}
            k = int(v.get("k", 0))
            if k <= 0:
                continue
            if v.get("op") == "rows":
                j0, n = self.row_choices[p][min(k, len(self.row_choices[p])) - 1]
                dropped = [c for c in cells if j0 <= c[1] < j0 + n]
            elif v.get("op") == "cells":
                dropped = cells[:k]
            else:
                dropped = [c for c in cells if c[0] + c[1] < k]
            ones = compensation(dropped) if v.get("comp", "zero") != "zero" else set()
            out[p] = {c: int(c in ones) for c in dropped}
        return out

    def materialize(self, genomes: Dict[str, Dict[str, Any]], out_dir: Path) -> Dict[str, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        out = {}
        for name, g in genomes.items():
            if self.instances:
                from axfpga.ppg_instances import prune_instances
                code = prune_instances(self.code, self.top, self.plan(g), self.hier)
            else:
                code, _ = self.pruner.prune_code_ppg(self.code, int(g["k"]))
            p = out_dir / f"{name}.v"
            p.write_text(code)
            out[name] = p
        return out

    def describe(self, genome: Dict[str, Any]) -> str:
        if not self.instances:
            return f"anti-diagonal depth {genome.get('k')}"
        parts = [f"{sid[4:]}:{ {'cells': 'cells', 'rows': 'rows'}.get(v.get('op'), 'd')}{v['k']}{'/comp' if v.get('comp', 'zero') != 'zero' else ''}"
                 for sid, v in sorted(genome.items()) if isinstance(v, dict) and v.get("k", 0)]
        return ", ".join(parts) if parts else "exact"


def _row_choices(cells: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """(first row, rows) of every run of consecutive partial-product rows, lightest dropped weight first."""
    rows = sorted({j for _, j in cells})
    weight = {j: sum(1 << (i + j) for i, jj in cells if jj == j) for j in rows}
    runs = [(j0, n) for a, j0 in enumerate(rows) for n in range(1, len(rows) - a + 1)]
    return sorted(runs, key=lambda r: (sum(weight[j] for j in range(r[0], r[0] + r[1])), r))


class RegTechnique(Technique):
    """Operand truncation of the arithmetic behind internal registers, per site (design level)."""

    name = "trunc_reg"
    level = "design"
    description = "LSB truncation of arithmetic behind internal registers (per site)"

    def __init__(self, files: Sequence[str], top: str, sites: Sequence[str], max_k: int = 8, max_sites: int = 24):
        super().__init__()
        self.files, self.top = list(files), top
        self.sites = [{"id": s, "kind": s.split("@")[0]} for s in list(sites)[:max_sites]]
        self.genes = [{"site": s["id"], "op": "trunc", "max_k": max_k, "comp": True, "kind": s["kind"]} for s in self.sites]

    def materialize(self, genomes: Dict[str, Dict[str, Any]], out_dir: Path) -> Dict[str, Path]:
        from axfpga.operators.design_level import run_design_level
        out_dir.mkdir(parents=True, exist_ok=True)
        sub = out_dir / _short(json.dumps(sorted(genomes), sort_keys=True) + str(threading.get_ident()))
        spec = {n: {"sites": {sid: {"k": v["k"], "comp": v.get("comp", "zero")} for sid, v in g.items()}}
                for n, g in genomes.items()}
        res = run_design_level(self.files, self.top, [s["id"] for s in self.sites], spec, str(sub))
        return {n: Path(p) for n, p in res["written"].items()}
