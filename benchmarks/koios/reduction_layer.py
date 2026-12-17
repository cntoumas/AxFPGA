"""reduction_layer (reduction_unit): 128-input add tree, mode 0 (add), one new input vector per cycle."""

import importlib.util as _u
import pathlib as _p

from axfpga.quality import Stimulus

_s = _u.spec_from_file_location("koios_common", _p.Path(__file__).with_name("_common.py"))
C = _u.module_from_spec(_s)
_s.loader.exec_module(C)

import numpy as np

from axfpga.quality import sqnr_db

SAMPLES = 600
N = 128


def stimulus(stream, ctx):
    # unsigned 16-bit inputs, 20-bit sum: 128 values of 0..4095 (half zero) stay below 2^20
    rnd = C.rng_for(ctx, stream)
    vecs = [dict({f"inp{i}": C.relu(rnd, 4095) for i in range(N)}, mode=0) for _ in range(SAMPLES)]
    return Stimulus(vecs, f"{SAMPLES} vectors of {N} inputs, 0 (50%) or 1..4095, mode add")


def power_stimulus(vectors, ctx):
    return list(vectors[:256])


def metric(stream, vectors, exact, approx, ctx):
    n = min(len(exact), len(approx))
    e = np.array([ctx.fmt.decode(int(r[ctx.relax_wire])) for r in exact[ctx.skip:n]], dtype=np.float64)
    a = np.array([ctx.fmt.decode(int(r[ctx.relax_wire])) for r in approx[ctx.skip:n]], dtype=np.float64)
    return {"name": "SQNR", "value": sqnr_db(e, a), "unit": "dB", "extra": {}}
