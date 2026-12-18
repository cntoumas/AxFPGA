"""reduction_layer (reduction_unit): 128-input add tree into an accumulator, mode 0 (add), jobs of several input vectors."""

import importlib.util as _u
import pathlib as _p

from axfpga.quality import Stimulus

_s = _u.spec_from_file_location("koios_common", _p.Path(__file__).with_name("_common.py"))
C = _u.module_from_spec(_s)
_s.loader.exec_module(C)

import numpy as np

from axfpga.quality import sqnr_db

JOBS, JOB_LEN, FLUSH = 40, 8, 9      # vectors per job, then zero cycles until the 8-stage pipeline has drained
N = 128
SIGMA = 1000.0


def stimulus(stream, ctx):
    # unsigned 16-bit inputs, 50% zeros, the rest |N(0, 1000)| clipped to 1..4095; the unit sums JOB_LEN vectors into
    # its 20-bit accumulator (a job sum of 1024 values averages ~400k, far below 2^20), then a clear starts the next job
    rnd = C.rng_for(ctx, stream)
    vecs = []
    for _ in range(JOBS):
        vecs.append(dict({f"inp{i}": 0 for i in range(N)}, mode=0, clear=1))
        for _ in range(JOB_LEN):
            vecs.append(dict({f"inp{i}": C.relu_int8(rnd, SIGMA, 4095) for i in range(N)}, mode=0, clear=0))
        for _ in range(FLUSH):
            vecs.append(dict({f"inp{i}": 0 for i in range(N)}, mode=0, clear=0))
    return Stimulus(vecs, f"{JOBS} jobs of {JOB_LEN} vectors x {N} inputs, 0 (50%) or |N(0,{SIGMA:g})| in 1..4095, "
                          "mode add, clear between jobs")


def power_stimulus(vectors, ctx):
    return list(vectors[:256])


def metric(stream, vectors, exact, approx, ctx):
    n = min(len(exact), len(approx))
    e = np.array([ctx.fmt.decode(int(r[ctx.relax_wire])) for r in exact[ctx.skip:n]], dtype=np.float64)
    a = np.array([ctx.fmt.decode(int(r[ctx.relax_wire])) for r in approx[ctx.skip:n]], dtype=np.float64)
    return {"name": "SQNR", "value": sqnr_db(e, a), "unit": "dB", "extra": {}}
