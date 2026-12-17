"""lstm (lstm_top): Q4.12 streaming gate inputs, one new sample per cycle, error of ht_out.

KOIOS_STIM does not apply: the stream is already a quantized Q4.12 model (Gaussian weights and biases).
"""

import importlib.util as _u
import pathlib as _p

import numpy as np

from axfpga.quality import Stimulus, sqnr_db

_s = _u.spec_from_file_location("koios_common", _p.Path(__file__).with_name("_common.py"))
C = _u.module_from_spec(_s)
_s.loader.exec_module(C)

SAMPLES = 600
ONE = 1 << 12


def _q(rnd, lo, hi, n):
    return [int(round(rnd.uniform(lo, hi) * ONE)) for _ in range(n)]


def _w(rnd, sigma, n):
    return [int(round(max(-7.9, min(7.9, rnd.gauss(0.0, sigma))) * ONE)) for _ in range(n)]


def stimulus(stream, ctx):
    rnd = C.rng_for(ctx, stream)
    widths = dict(ctx.inputs)
    vecs = []
    for _ in range(SAMPLES):
        v = {}
        for name, w in widths.items():
            n = w // 16
            if name in ("x_in", "h_in", "C_in"):
                v[name] = C.pack(_q(rnd, -1.0, 1.0, n), 16)
            elif name.startswith("b"):
                v[name] = C.pack(_w(rnd, 0.1, n), 16)
            else:
                v[name] = C.pack(_w(rnd, 0.25, n), 16)
        vecs.append(v)
    return Stimulus(vecs, f"{SAMPLES} samples: x, h, C uniform in [-1, 1), weights N(0, 0.25), biases N(0, 0.1), Q4.12")


def power_stimulus(vectors, ctx):
    return list(vectors[:256])


def metric(stream, vectors, exact, approx, ctx):
    n = min(len(exact), len(approx))
    e = np.array([ctx.fmt.decode(int(r[ctx.relax_wire])) for r in exact[ctx.skip:n]], dtype=np.float64)
    a = np.array([ctx.fmt.decode(int(r[ctx.relax_wire])) for r in approx[ctx.skip:n]], dtype=np.float64)
    return {"name": "SQNR", "value": sqnr_db(e, a), "unit": "dB", "extra": {}}
