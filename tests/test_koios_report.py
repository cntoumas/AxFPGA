"""scripts/koios_report.py on fake run directories (no synthesis)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import koios_report as kr  # noqa: E402


def _result(luts_e, luts_a, sqnr=35.0, fell_back=False, dsp=False):
    sav = round(100.0 * (luts_e - luts_a) / luts_e, 2)
    res = lambda l: {"luts": l, "carry4": 10, "ffs": 20, "muxf": 2, "dsps": 4 if dsp else 0, "brams": 1}
    return {"id": "d", "fell_back": fell_back, "dsp_inference": dsp, "exact": res(luts_e), "approx": res(luts_a),
            "savings_pct": {"luts": sav, "carry4": 0.0, "ffs": 0.0},
            "errors": {"wce": 3.0, "mred_pct": 0.5}, "errors_full": {"bias": -0.25, "var_ed": 1.5},
            "app": {"name": "SQNR", "value": sqnr, "unit": "dB"},
            "heldout": {"within_limits": True, "errors": {"wce": 4.0, "mred_pct": 0.6},
                        "app": {"name": "x", "extra": {"SQNR_dB": sqnr - 1}}},
            "exploration": {"winner": {"genome": {"wire@a.b.a_flopped+wire@a.c.a_flopped|msb":
                                                  {"op": "msb", "k": 8, "comp": "zero"}}},
                            "stats": {"evaluations": 64}}}


def _run(root, name, result=None, log=None, as_list=True, stats=True):
    d = root / name
    (d / "out").mkdir(parents=True)
    if result is not None:
        (d / "out" / "results.json").write_text(json.dumps([result] if as_list else result))
        if stats:
            (d / "out" / "run_stats.json").write_text(json.dumps({"wall_s": 1234.5}))
    if log is not None:
        (root / f"{name}.log").write_text(log)


def _tag(tmp_path):
    root = tmp_path / "koios_sites_t1"
    root.mkdir()
    _run(root, "koios_conv_layer_full", _result(1000, 500))
    _run(root, "koios_conv_layer_msbonly", _result(1000, 600), as_list=False)
    _run(root, "koios_conv_layer_nomsb", _result(1000, 900))
    _run(root, "koios_conv_layer_dsp", _result(800, 700, dsp=True))
    _run(root, "koios_tpu_small_os_full", None, log="Traceback (most recent call last):\nValueError: boom\n")
    _run(root, "koios_tpu_small_os_msbonly", None, log="Signal x Mean Relative Error (MRED): 2.7\nstep 3\n")
    (root / "koios_lstm_full.log").write_text("")             # queued: log, no directory
    return root


def test_rows_and_status(tmp_path):
    rows = {(r["design"], r["config"]): r for r in kr.collect([str(_tag(tmp_path))])}
    full = rows[("koios_conv_layer", "full")]
    assert full["status"] == "done" and full["tag"] == "t1"
    assert (full["exact_LUT"], full["approx_LUT"], full["saving_LUT_pct"]) == (1000, 500, 50.0)
    assert full["sqnr_db"] == 35.0 and full["ho_sqnr_db"] == 34.0 and full["ho_ok"] is True
    assert full["bias"] == -0.25 and full["var_ed"] == 1.5
    assert full["wall_s"] == 1234.5 and full["evaluations"] == 64
    assert full["genome"] == "a_floppedx2:msb k=8"
    assert rows[("koios_conv_layer", "msbonly")]["approx_LUT"] == 600          # dict results.json
    assert rows[("koios_conv_layer", "dsp")]["approx_DSP"] == 4
    fail = rows[("koios_tpu_small_os", "full")]
    assert fail["status"] == "failed" and "ValueError: boom" in fail["note"]
    assert rows[("koios_tpu_small_os", "msbonly")]["status"] == "running"      # "Error" in a metric name
    assert rows[("koios_lstm", "full")]["status"] == "queued"


def test_split_columns(tmp_path):
    split = {s["design"]: s for s in kr.split_columns(kr.collect([str(_tag(tmp_path))]))}
    s = split["koios_conv_layer"]
    assert (s["full"], s["precision_scaling"], s["nomsb"], s["dsp"]) == (50.0, 40.0, 10.0, 12.5)
    assert abs(s["approx_on_top"] - 10.0) < 1e-9 and s["dsp_count"] == 4
    assert "koios_tpu_small_os" not in split                                     # no result in any config


def test_build_fallback_and_fell_back(tmp_path):
    root = tmp_path / "koios_sites_t2"
    (root / "x_full" / "build" / "x").mkdir(parents=True)
    (root / "x_full" / "build" / "x" / "result.json").write_text(json.dumps(_result(10, 10, fell_back=True)))
    (r,) = kr.collect([str(root)])
    assert r["status"] == "fallback" and r["approx_LUT"] == 10 and "wall_s" not in r


def test_share_rows(tmp_path):
    root = tmp_path / "koios_sites_t3"
    (root / "koios_conv_layer_share" / "out").mkdir(parents=True)
    (root / "koios_conv_layer_share" / "out" / "share.json").write_text(json.dumps(
        [{"dsp": False, "total_LUT": 100, "cone_LUT_all": 50, "share_pct": 50.0, "required_in_cone_pct": 16.0}]))
    (r,) = kr.collect([str(root)])
    assert r["status"] == "share" and "share 50.0%" in r["note"] and "need 16.0%" in r["note"]
    assert kr.split_columns([r]) == []


def test_main_writes_md_csv_no_logic_cells(tmp_path, capsys):
    root = _tag(tmp_path)
    assert kr.main([str(root), "-o", str(tmp_path / "rep")]) == 0
    md = (tmp_path / "rep.md").read_text()
    csv = (tmp_path / "rep.csv").read_text()
    assert md == capsys.readouterr().out
    assert "| t1 | koios_conv_layer | full | done | 1000->500 | +50.00% |" in md
    assert "| t1 | koios_conv_layer | -" not in md
    assert "+10.00 pp" in md and "**failed**" in md and "**queued**" in md
    for lab in ("LUT", "CARRY4", "FF", "MUXF", "DSP", "BRAM"):
        assert f"exact_{lab}" in csv.splitlines()[0]
    assert "logic cell" not in (md + csv).lower()
