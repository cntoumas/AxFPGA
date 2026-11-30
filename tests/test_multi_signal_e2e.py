"""rgb2ycbcr end to end: three relaxed outputs, each within its own bound, every datapath searched."""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

slow = pytest.mark.skipif(not os.environ.get("AXFPGA_SLOW_TESTS"), reason="slow: set AXFPGA_SLOW_TESTS=1")


@slow
def test_rgb2ycbcr_all_three_signals(tmp_path):
    env = dict(os.environ, AXFPGA_PROVE="0", AXFPGA_FRONT_POINTS="4")
    subprocess.run([str(ROOT / ".venv" / "bin" / "axfpga"), "-i", str(ROOT / "benchmarks" / "rgb2ycbcr" / "rgb2ycbcr.v"),
                    "-o", str(tmp_path / "out"), "--goal", "lut_wce", "--budget", "150"],
                   cwd=ROOT, env=env, check=True, capture_output=True, timeout=7200)
    r = json.loads((tmp_path / "out" / "result.json").read_text())[0]
    assert set(r["signals"]) == {"y_out", "cb_out", "cr_out"}
    assert all(s["med"] <= s["bound"] and s["pass"] for s in r["signals"].values())
    meta = json.loads((tmp_path / "out" / "work" / "cone_meta.json").read_text())
    assert len(meta["cones"]) == 1 and meta["parts"] == 3
    assert not r["fell_back"] and r["approx"]["logic_cells"] < r["exact"]["logic_cells"]
