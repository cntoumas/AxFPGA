"""spmv (Big_Channel): 32 multiply-accumulate channels; each lane multiplies matrix by vector values and sums each row."""

import importlib.util as _u
import pathlib as _p

from axfpga.quality import Stimulus

_s = _u.spec_from_file_location("koios_common", _p.Path(__file__).with_name("_common.py"))
C = _u.module_from_spec(_s)
_s.loader.exec_module(C)

LANES, SAMPLES, ROW_LEN, START_DELAY = 32, 800, 8, 2
SIGMA = 40.0                         # int8 profile of the conv layer
ALL = (1 << LANES) - 1


def stimulus(stream, ctx):
    # The FIFOs feeding the channels are never empty and the output FIFOs are drained every cycle (a read of an empty
    # output FIFO only advances its read pointer), so each lane takes one matrix value, one vector value and one row
    # id per cycle. Rows are ROW_LEN elements long; lane i starts on row i. Matrix values are nonzero int8 weight
    # magnitudes, vector values ReLU activations; 8-element row sums stay far below the 16-bit lane.
    rnd = C.rng_for(ctx, stream)
    vecs = []
    for t in range(SAMPLES):
        start = int(t >= START_DELAY)
        row = (t // ROW_LEN) % 128
        vecs.append({"start": start, "fetcher_done": 0, "mat_val_empty": 0, "vec_val_empty": 0, "row_id_empty": 0,
                     "out_rd_en": ALL,
                     "mat_val": C.pack([max(1, C.weight_int8(rnd, SIGMA)) for _ in range(LANES)], 8),
                     "vec_val": C.pack([C.relu_int8(rnd, SIGMA) for _ in range(LANES)], 8),
                     "row_id": C.pack([(row + i) % 128 for i in range(LANES)], 8)})
    return Stimulus(vecs, f"{SAMPLES} cycles x {LANES} channels, rows of {ROW_LEN}, int8: matrix |N(0,{SIGMA:g})| "
                          f"in 1..127, vector 0 (50%) or |N(0,{SIGMA:g})| in 1..127")


def power_stimulus(vectors, ctx):
    return list(vectors[:256])


metric = C.lane_sqnr
