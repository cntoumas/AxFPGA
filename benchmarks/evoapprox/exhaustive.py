"""Stimulus of the EvoApproxLib benchmarks: every input combination up to 16 input bits (the same table for tuning and
held-out), otherwise 65536 seeded random vectors per stream."""
import random

EXHAUSTIVE_BITS = 16
SAMPLES = 1 << 16


def stimulus(stream, ctx):
    ins = [(n, w) for n, w in ctx.inputs if w > 0]
    bits = sum(w for _, w in ins)
    if bits <= EXHAUSTIVE_BITS:
        vecs = []
        for x in range(1 << bits):
            v, sh = {}, 0
            for n, w in ins:
                v[n] = (x >> sh) & ((1 << w) - 1)
                sh += w
            vecs.append(v)
        return vecs
    rng = random.Random(f"{ctx.seed}:{stream}")
    return [{n: rng.getrandbits(w) for n, w in ins} for _ in range(SAMPLES)]
