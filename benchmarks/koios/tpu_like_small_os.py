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


def stimulus(stream, ctx):
    # qmult multiplies unsigned and the MAC saturates at 127: operands kept small and non-negative
    vecs = C.matmul_jobs(C.rng_for(ctx, stream), JOBS, 16, 8, 7, 3, JOB_LEN, FEED, CONST)
    return Stimulus(vecs, f"{JOBS} matmul jobs, activations 0 (50%) or 1..7, weights 0..3")


def power_stimulus(vectors, ctx):
    return list(vectors[:256])


metric = C.lane_sqnr
