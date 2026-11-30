"""Single-signal designs with one Cone keep their results (brent_kung_16b, lut_wce, fixed seed)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).parent / "data" / "regression" / "brent_kung_16b_lutwce.json"

slow = pytest.mark.skipif(not os.environ.get("AXFPGA_SLOW_TESTS"), reason="slow: set AXFPGA_SLOW_TESTS=1")


def run_brent_kung(out: Path) -> dict:
    """Suite run of brent_kung_16b with the fixed baseline settings; the compared fields of its result."""
    env = dict(os.environ, AXFPGA_GOAL="lut_wce", AXFPGA_PROVE="0", AXFPGA_FRONT_POINTS="4", AXFPGA_BUDGET_FE="120",
               AXFPGA_SEED="1", AXFPGA_TECHNIQUES="trunc,loa,nibble,out_prune")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_pyals_yosys_suite.py"), "-b", "brent_kung_16b",
                    "-o", str(out / "rep"), "--build-dir", str(out / "build"), "--jobs", "1", "--inner-jobs", "1",
                    "--no-cache"], cwd=ROOT, env=env, check=True, capture_output=True, timeout=3600)
    r = json.loads(next((out / "rep").rglob("results.json")).read_text())[0]
    front = (r.get("exploration") or {}).get("design_front") or []
    return {"method": r["method"], "luts": r["approx"]["luts"], "lcs": r["approx"]["logic_cells"],
            "wce": r["errors"]["wce"], "med": r["errors"]["med"],
            "front": [[p.get("luts"), p.get("lcs"), p.get("wce")] for p in front]}


@slow
def test_brent_kung_16b_unchanged(tmp_path):
    assert run_brent_kung(tmp_path) == json.loads(BASELINE.read_text())
