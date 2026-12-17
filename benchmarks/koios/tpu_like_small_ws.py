"""tpu_like.small.ws (matmul_16x16_systolic, weight stationary): int8 operands streamed every cycle of each job."""

import importlib.util as _u
import pathlib as _p

from axfpga.quality import Stimulus

_s = _u.spec_from_file_location("koios_common", _p.Path(__file__).with_name("_common.py"))
C = _u.module_from_spec(_s)
_s.loader.exec_module(C)

JOBS, JOB_LEN = 10, 150
CONST = {"validity_mask_a_rows": 0xFFFF, "validity_mask_a_cols_b_rows": 0xFFFF, "validity_mask_b_cols": 0xFFFF,
         "num_matrices_A": 1, "num_matrices_B": 1, "address_stride_a": 1, "address_stride_b": 1}


def stimulus(stream, ctx):
    # qmult multiplies unsigned, qadd wraps at 8 bits: 16-term column sums of <= 3 x 2 stay below 127
    rnd = C.rng_for(ctx, stream)
    vecs = []
    for _ in range(JOBS):
        vecs.append(dict(CONST, pe_reset=1, start_mat_mul=0))
        for _ in range(JOB_LEN):
            vecs.append(dict(CONST, pe_reset=0, start_mat_mul=1,
                             a_data=C.pack([C.relu(rnd, 3) for _ in range(16)], 8),
                             b_data=C.pack([rnd.randint(0, 2) for _ in range(16)], 8)))
        vecs.append(dict(CONST, pe_reset=0, start_mat_mul=0))
    return Stimulus(vecs, f"{JOBS} weight-stationary jobs of {JOB_LEN} cycles, activations 0 (50%) or 1..3, weights 0..2")


def power_stimulus(vectors, ctx):
    return list(vectors[:256])


metric = C.lane_sqnr
