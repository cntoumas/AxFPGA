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


def stimulus(stream, ctx):
    # unsigned multiply, 16-bit saturation: 4 products of 0..127 x 0..63 stay below 2^15
    vecs = C.matmul_jobs(C.rng_for(ctx, stream), JOBS, 4, 16, 127, 63, JOB_LEN, FEED, CONST)
    return Stimulus(vecs, f"{JOBS} matmul jobs, activations 0 (50%) or 1..127, weights 0..63")


def power_stimulus(vectors, ctx):
    return list(vectors[:256])


metric = C.lane_sqnr
