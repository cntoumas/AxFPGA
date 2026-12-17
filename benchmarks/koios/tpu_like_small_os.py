"""tpu_like.small.os (matmul_16x16_systolic): int8 matmul jobs, ReLU-like activations, small non-negative weights."""

import importlib.util as _u
import pathlib as _p

from axfpga.quality import Stimulus

_s = _u.spec_from_file_location("koios_common", _p.Path(__file__).with_name("_common.py"))
C = _u.module_from_spec(_s)
_s.loader.exec_module(C)

JOBS, JOB_LEN, FEED = 12, 67, 20
CONST = {"validity_mask_a_rows": 0xFFFF, "validity_mask_a_cols": 0xFFFF, "validity_mask_b_rows": 0xFFFF,
         "validity_mask_b_cols": 0xFFFF, "final_mat_mul_size": 16, "address_stride_a": 1, "address_stride_b": 1,
         "address_stride_c": 1}


# 8-bit lanes, unsigned qmult, the MAC output saturates at 127 over 16-term sums. A full-range int8 stream would
# saturate nearly every output, so the int8 profile keeps the int8 shape (ReLU half-normal activations, Gaussian
# weights) at scales the 8-bit accumulator holds: activation sigma 4, weight sigma 2. Products reach ~100 (p99 ~30),
# 16-term sums average ~40 and saturate in ~0.1% of outputs (reported as saturated_pct by the metric).
ACT_SIGMA, W_SIGMA = 4.0, 2.0


def stimulus(stream, ctx):
    rnd = C.rng_for(ctx, stream)
    if C.STIM == "tiny":
        # qmult multiplies unsigned and the MAC saturates at 127: operands kept small and non-negative
        vecs = C.matmul_jobs(rnd, JOBS, 16, 8, 7, 3, JOB_LEN, FEED, CONST)
        return Stimulus(vecs, f"{JOBS} matmul jobs, activations 0 (50%) or 1..7, weights 0..3")
    vecs = C.matmul_jobs(rnd, JOBS, 16, 8, 127, 127, JOB_LEN, FEED, CONST, ACT_SIGMA, W_SIGMA)
    return Stimulus(vecs, f"{JOBS} matmul jobs, int8: activations 0 (50%) or |N(0,{ACT_SIGMA:g})| in 1..127, "
                          f"weight magnitudes |N(0,{W_SIGMA:g})| in 0..127 (unsigned qmult)")


def power_stimulus(vectors, ctx):
    return list(vectors[:256])


metric = C.lane_sqnr
