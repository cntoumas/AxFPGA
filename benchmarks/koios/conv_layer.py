"""conv_layer (matmul_4x4_systolic): int16 matmul jobs, ReLU-like activations, non-negative weights."""

import importlib.util as _u
import pathlib as _p

from axfpga.quality import Stimulus

_s = _u.spec_from_file_location("koios_common", _p.Path(__file__).with_name("_common.py"))
C = _u.module_from_spec(_s)
_s.loader.exec_module(C)

JOBS, JOB_LEN, FEED = 40, 18, 8
CONST = {"validity_mask_a_rows": 0xF, "validity_mask_a_cols": 0xF, "validity_mask_b_rows": 0xF,
         "validity_mask_b_cols": 0xF, "final_mat_mul_size": 4, "address_stride_a": 1, "address_stride_b": 1,
         "address_stride_c": 1}


# int8 data in 16-bit lanes. int8 profile: sigma 40 for both operands (about 1/3 of the int8 range): products
# reach 127 x 127 = 16129, typical 4-term sums ~2000, 4-term sums reach 2^15 (16-bit saturation) with probability ~0.
ACT_SIGMA, W_SIGMA = 40.0, 40.0


def stimulus(stream, ctx):
    rnd = C.rng_for(ctx, stream)
    if C.STIM == "tiny":
        # unsigned multiply, 16-bit saturation: 4 products of 0..127 x 0..63 stay below 2^15
        vecs = C.matmul_jobs(rnd, JOBS, 4, 16, 127, 63, JOB_LEN, FEED, CONST)
        return Stimulus(vecs, f"{JOBS} matmul jobs, activations 0 (50%) or 1..127, weights 0..63")
    vecs = C.matmul_jobs(rnd, JOBS, 4, 16, 127, 127, JOB_LEN, FEED, CONST, ACT_SIGMA, W_SIGMA)
    return Stimulus(vecs, f"{JOBS} matmul jobs, int8: activations 0 (50%) or |N(0,{ACT_SIGMA:g})| in 1..127, "
                          f"weight magnitudes |N(0,{W_SIGMA:g})| in 0..127 (unsigned qmult)")


def power_stimulus(vectors, ctx):
    return list(vectors[:256])


metric = C.lane_sqnr
