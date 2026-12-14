"""Tied sites: copies of one RTL operation share one gene."""

import json
import subprocess
import sys

from axfpga.explore.ops import tie_key, tie_sites, untie

TWO = """module t2(a, b, c, d, y);
  input [5:0] a, b, c, d;
  output [12:0] y;
  wire [11:0] p0, p1;
  pe u0(.x(a), .z(b), .p(p0));
  pe u1(.x(c), .z(d), .p(p1));
  assign y = p0 + p1;
endmodule
module pe(x, z, p);
  input [5:0] x, z;
  output [11:0] p;
  assign p = x * z;
endmodule
"""


def test_tie_key():
    assert tie_key("mul@f.v:3.1-3.9#7") == "mul@f.v:3.1-3.9"
    assert tie_key("wire@u.pe01.u_mac.a_flopped") == "wire@u.pe*.u_mac.a_flopped"
    assert tie_key("wire@u.pe01.u_mac.a1") == "wire@u.pe*.u_mac.a1"


def test_tie_and_untie():
    s = [{"id": "mul@x#1", "kind": "mul", "ops": ["trunc", "ppl"], "max_ppl": 4, "max_k": 9},
         {"id": "mul@x#2", "kind": "mul", "ops": ["trunc", "ppl"], "max_ppl": 3, "max_k": 9},
         {"id": "out@y", "kind": "out", "ops": ["out"], "max_k": 4}]
    t = tie_sites(s)
    assert len(t) == 2 and t[0]["members"] == ["mul@x#1", "mul@x#2"] and t[0]["max_ppl"] == 3
    g = untie({t[0]["id"] + "|ppl": {"k": 2}})
    assert set(g) == {"mul@x#1|ppl", "mul@x#2|ppl"}


def test_tied_flattened_cone(tmp_path, monkeypatch):
    cone = tmp_path / "t2.v"
    cone.write_text(TWO)
    pre = tmp_path / "flat.v"
    subprocess.run([sys.executable, "-c", f"""
from pyosys import libyosys as ys
d = ys.Design(); ys.run_pass("read_verilog {cone}", d); ys.run_pass("hierarchy -top t2; proc; flatten; opt_clean", d)
ys.run_pass("write_verilog {pre}", d)"""], check=True)
    monkeypatch.setenv("AXFPGA_TIE", "1")
    sp, rp = tmp_path / "s.json", tmp_path / "r.json"
    sp.write_text(json.dumps({"cone": str(pre), "module": "t2", "out_wire": "y", "list_sites": True,
                              "genomes": {}, "out_dir": str(tmp_path)}))
    subprocess.run([sys.executable, "-m", "axfpga.explore.ops", str(sp), str(rp)], check=True)
    sites = json.loads(rp.read_text())["sites"]
    muls = [x for x in sites if x["kind"] == "mul"]
    assert len(muls) == 1 and len(muls[0]["members"]) == 2
    sp.write_text(json.dumps({"cone": str(pre), "module": "t2", "out_wire": "y",
                              "genomes": {"g": {muls[0]["id"]: {"op": "trunc", "k": 3}}}, "out_dir": str(tmp_path)}))
    subprocess.run([sys.executable, "-m", "axfpga.explore.ops", str(sp), str(rp)], check=True)
    r = json.loads(rp.read_text())
    assert not r["errors"], r["errors"]
