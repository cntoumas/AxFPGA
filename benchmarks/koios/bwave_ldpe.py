"""bwave_like.fixed.small (LDPE): 4 chained 2-term int8 sum-of-products DSP blocks, one new operand set per cycle."""

import importlib.util as _u
import pathlib as _p

from axfpga.quality import Stimulus

_s = _u.spec_from_file_location("koios_common", _p.Path(__file__).with_name("_common.py"))
C = _u.module_from_spec(_s)
_s.loader.exec_module(C)

import numpy as np

from axfpga.quality import sqnr_db

SAMPLES = 600
SIGMA = 40.0                         # int8 profile of the conv layer: about 1/3 of the int8 range


def stimulus(stream, ctx):
    # unsigned 8-bit lanes (zero-padded in the DSP): x = matrix (weight magnitudes |N(0, 40)|), y = vector (ReLU
    # activations, 50% zeros)
    rnd = C.rng_for(ctx, stream)
    vecs = []
    for _ in range(SAMPLES):
        vecs.append({"ax": C.pack([C.weight_int8(rnd, SIGMA) for _ in range(4)], 8),
                     "bx": C.pack([C.weight_int8(rnd, SIGMA) for _ in range(4)], 8),
                     "ay": C.pack([C.relu_int8(rnd, SIGMA) for _ in range(4)], 8),
                     "by": C.pack([C.relu_int8(rnd, SIGMA) for _ in range(4)], 8)})
    return Stimulus(vecs, f"{SAMPLES} operand sets, int8: weight magnitudes |N(0,{SIGMA:g})| in 0..127, "
                          f"activations 0 (50%) or |N(0,{SIGMA:g})| in 1..127")


def power_stimulus(vectors, ctx):
    return list(vectors[:256])


def metric(stream, vectors, exact, approx, ctx):
    n = min(len(exact), len(approx))
    e = np.array([ctx.fmt.decode(int(r[ctx.relax_wire])) for r in exact[ctx.skip:n]], dtype=np.float64)
    a = np.array([ctx.fmt.decode(int(r[ctx.relax_wire])) for r in approx[ctx.skip:n]], dtype=np.float64)
    return {"name": "SQNR", "value": sqnr_db(e, a), "unit": "dB", "extra": {}}
