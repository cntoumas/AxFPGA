"""Helpers shared by the Koios plugins: open-loop job streams, packed lanes, ReLU-like operands."""

from __future__ import annotations

import os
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


# Stimulus profile (KOIOS_STIM): "int8" (default) models a post-training-quantized int8 layer, "tiny" is the old
# uniform small-operand stream. int8: ReLU activations, 50% zeros, the rest |N(0, act_sigma)| rounded and clipped
# to 1..127; weights N(0, w_sigma) quantized to int8. The Koios multipliers (qmult) are UNSIGNED, so the weight
# is fed as its magnitude |round(N(0, w_sigma))| clipped to 0..127 (the sign would live in a separate path).
STIM = os.environ.get("KOIOS_STIM", "int8").strip() or "int8"
if STIM not in ("int8", "tiny"):
    raise ValueError(f"KOIOS_STIM={STIM!r}: expected int8 or tiny")
INT8_HI = 127


def relu_int8(rnd: random.Random, sigma: float, hi: int = INT8_HI, zeros: float = 0.5) -> int:
    """Activation: 0 with probability zeros, else half-normal |N(0, sigma)| rounded, clipped to 1..hi."""
    return 0 if rnd.random() < zeros else max(1, min(hi, int(round(abs(rnd.gauss(0.0, sigma))))))


def weight_int8(rnd: random.Random, sigma: float, hi: int = INT8_HI) -> int:
    """Unsigned-multiplier weight: magnitude of N(0, sigma) quantized to int8, clipped to 0..hi."""
    return min(hi, int(round(abs(rnd.gauss(0.0, sigma)))))


def relu(rnd: random.Random, hi: int, zeros: float = 0.5) -> int:
    """Activation: 0 with probability zeros, else uniform 1..hi."""
    return 0 if rnd.random() < zeros else rnd.randint(1, hi)


def matmul_jobs(rnd: random.Random, n_jobs: int, lanes: int, dwidth: int, act_hi: int, w_hi: int, job_len: int,
                feed: int, const: Dict[str, int], act_sigma: float = 0.0, w_sigma: float = 0.0) -> List[Dict[str, int]]:
    """Systolic matmul jobs: pe_reset pulse, start_mat_mul held for job_len cycles, operands on a_data/b_data.

    act_sigma/w_sigma > 0 select the int8 operand model (act_hi/w_hi then clip); 0 keeps uniform 1..act_hi, 0..w_hi."""
    act = (lambda: relu_int8(rnd, act_sigma, act_hi)) if act_sigma > 0 else (lambda: relu(rnd, act_hi))
    wgt = (lambda: weight_int8(rnd, w_sigma, w_hi)) if w_sigma > 0 else (lambda: rnd.randint(0, w_hi))
    vecs: List[Dict[str, int]] = []
    for _ in range(n_jobs):
        vecs.append(dict(const, pe_reset=1, start_mat_mul=0))
        for c in range(job_len):
            v = dict(const, pe_reset=0, start_mat_mul=1)
            if c < feed:
                v["a_data"] = pack([act() for _ in range(lanes)], dwidth)
                v["b_data"] = pack([wgt() for _ in range(lanes)], dwidth)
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
