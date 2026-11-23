"""Helpers shared by the Koios plugins: open-loop job streams, packed lanes, ReLU-like operands."""

from __future__ import annotations

import random
from typing import Dict, List, Sequence

import numpy as np

from axfpga.quality import derive_seed, sqnr_db


def rng_for(ctx, stream: str) -> random.Random:
    return random.Random(derive_seed(ctx.seed, stream))


def pack(vals: Sequence[int], w: int) -> int:
    out = 0
    for i, v in enumerate(vals):
        out |= (int(v) & ((1 << w) - 1)) << (i * w)
    return out


def relu(rnd: random.Random, hi: int, zeros: float = 0.5) -> int:
    """Activation: 0 with probability zeros, else uniform 1..hi."""
    return 0 if rnd.random() < zeros else rnd.randint(1, hi)


def matmul_jobs(rnd: random.Random, n_jobs: int, lanes: int, dwidth: int, act_hi: int, w_hi: int, job_len: int,
                feed: int, const: Dict[str, int]) -> List[Dict[str, int]]:
    """Systolic matmul jobs: pe_reset pulse, start_mat_mul held for job_len cycles, operands on a_data/b_data."""
    vecs: List[Dict[str, int]] = []
    for _ in range(n_jobs):
        vecs.append(dict(const, pe_reset=1, start_mat_mul=0))
        for c in range(job_len):
            v = dict(const, pe_reset=0, start_mat_mul=1)
            if c < feed:
                v["a_data"] = pack([relu(rnd, act_hi) for _ in range(lanes)], dwidth)
                v["b_data"] = pack([rnd.randint(0, w_hi) for _ in range(lanes)], dwidth)
            vecs.append(v)
        vecs.append(dict(const, pe_reset=0, start_mat_mul=0))
    return vecs


def lane_values(fmt, rows, wire: str, skip: int, n: int) -> np.ndarray:
    return np.array([x for r in rows[skip:n] for x in fmt.decode_lanes(int(r[wire]))], dtype=np.float64)


def lane_sqnr(stream, vectors, exact, approx, ctx) -> Dict[str, object]:
    """SQNR over every lane of the relaxed output, and the share of saturated exact lanes."""
    n = min(len(exact), len(approx))
    e = lane_values(ctx.fmt, exact, ctx.relax_wire, ctx.skip, n)
    a = lane_values(ctx.fmt, approx, ctx.relax_wire, ctx.skip, n)
    peak = ctx.fmt.peak
    nz = e != 0
    return {"name": "SQNR", "value": sqnr_db(e, a), "unit": "dB",
            "extra": {"saturated_pct": float(100.0 * (np.abs(e[nz]) >= peak).mean()) if nz.any() else 0.0,
                      "nonzero_pct": float(100.0 * nz.mean()) if e.size else 0.0}}
