"""SAIF-driven Vivado power: post-route timing simulation (xsim, SDF) of each Yosys netlist driven by the
framework's power stimulus, SAIF back-annotated into report_power."""
import argparse, json, os, re, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
CLK_NS = 8.0
VARIANTS = {"exact_yosys": "exact_mapped.v", "approx_yosys": "approx_mapped.v"}


def ident(n):
    return n if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", n) else "\\" + n + " "


def tb_text(top, ports, vec_file, cycles_clk):
    ins, outs, clk, rst = ports["inputs"], ports["outputs"], ports["clk"], ports["rst"]
    safe = lambda n: re.sub(r"[^A-Za-z0-9_]", "_", n)
    L = ["`timescale 1ns/1ps", "module tb;"]
    for p in (clk, rst):
        if p:
            L.append(f"  reg {ident(p)};")
    L += [f"  reg [{w-1}:0] in_{safe(n)};" for n, w in ins] + [f"  wire [{w-1}:0] out_{safe(n)};" for n, w in outs]
    conn = [f".{ident(p)}({ident(p)})" for p in (clk, rst) if p]
    conn += [f".{ident(n)}(in_{safe(n)})" for n, _ in ins] + [f".{ident(n)}(out_{safe(n)})" for n, _ in outs]
    L.append(f"  {top} dut ({', '.join(conn)});")
    on, off = ("1'b0", "1'b1") if ports["rst_active_low"] else ("1'b1", "1'b0")
    half = CLK_NS / 2
    L += ["  integer fi, fo, r;", "  initial begin"]
    if clk:
        L.append(f"    {ident(clk)} = 1'b0;")
    if rst:
        L.append(f"    {ident(rst)} = {on};")
    L += [f"    in_{safe(n)} = 0;" for n, _ in ins]
    L += [f'    fi = $fopen("{vec_file}", "r"); fo = $fopen("outputs.hex", "w");']
    if clk:
        L.append(f"    repeat (4) begin #{half} {ident(clk)} = 1'b1; #{half} {ident(clk)} = 1'b0; end")
    else:
        L.append(f"    #{CLK_NS};")
    if rst:
        L.append(f"    {ident(rst)} = {off};")
    L.append('    $display("AXS start");')
    fmt = " ".join(["%h"] * len(ins))
    L += ["    while (!$feof(fi)) begin", f'      r = $fscanf(fi, "{fmt}\\n", {", ".join("in_" + safe(n) for n, _ in ins)});',
          f"      if (r == {len(ins)}) begin"]
    L.append(f"        #{half} {ident(clk)} = 1'b1; #{half} {ident(clk)} = 1'b0;" if clk else f"        #{CLK_NS};")
    L += [f'        $fwrite(fo, "{" ".join(["%h"] * len(outs))}\\n", {", ".join("out_" + safe(n) for n, _ in outs)});',
          "      end", "    end", '    $display("AXS end");', "    $fclose(fi); $fclose(fo); $finish;", "  end", "endmodule"]
    return "\n".join(L) + "\n"


def impl_tcl(f, top, part, clk, threads):
    if clk:
        c = (f"create_clock -name clk -period {CLK_NS} [get_ports {{{clk}}}]\n"
             f'set din [get_ports -filter {{DIRECTION == IN && NAME != "{clk}"}}]')
    else:
        c = f"create_clock -name clk -period {CLK_NS}\nset din [get_ports -filter {{DIRECTION == IN}}]"
    return f"""set_param general.maxThreads {threads}
read_verilog -sv {{{f}}}
synth_design -top {top} -part {part} -mode out_of_context
{c}
if {{[llength $din]}} {{ set_input_delay -clock clk 0 $din }}
set dout [get_ports -filter {{DIRECTION == OUT}}]
if {{[llength $dout]}} {{ set_output_delay -clock clk 0 $dout }}
opt_design
place_design
route_design
write_checkpoint -force post.dcp
write_verilog -mode timesim -sdf_anno true -force post.v
write_sdf -force post.sdf
puts "AXV impl done"
"""


def run(cmd, cwd, log, timeout):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    Path(cwd, log).write_text(p.stdout + p.stderr)
    return p.returncode, p.stdout + p.stderr


def num(pat, text):
    m = re.search(pat, text, re.M)
    return float(m.group(1)) if m else None


def run_one(job):
    d = Path(job["dir"]); d.mkdir(parents=True, exist_ok=True)
    bin_ = Path(job["vivado"]).parent
    t0, top = time.time(), job["top"]
    res = dict(design=job["design"], variant=job["variant"], ok=False)
    try:
        (d / "impl.tcl").write_text(impl_tcl(job["file"], top, job["part"], job["ports"]["clk"], job["threads"]))
        rc, out = run([job["vivado"], "-mode", "batch", "-nojournal", "-log", "impl.log", "-source", "impl.tcl"], d,
                      "impl.out", job["timeout"])
        if "AXV impl done" not in out:
            res["error"] = "impl failed: " + out[-300:]; return res
        (d / "tb.v").write_text(tb_text(top, job["ports"], job["vec"], None))
        glbl = bin_.parent / "data/verilog/src/glbl.v"
        rc, o1 = run([str(bin_ / "xvlog"), "post.v", "tb.v", str(glbl)], d, "xvlog.out", job["timeout"])
        rc, o2 = run([str(bin_ / "xelab"), "-L", "simprims_ver", "-sdftyp", "/tb/dut=post.sdf", "-debug", "typical",
                      "-s", "sim", "tb", "glbl", "-timescale", "1ns/1ps"], d, "xelab.out", job["timeout"])
        (d / "saif.tcl").write_text("open_saif sim.saif\nlog_saif [get_objects -r /tb/dut/*]\nrun all\nclose_saif\nquit\n")
        rc, o3 = run([str(bin_ / "xsim"), "sim", "-tclbatch", "saif.tcl", "-log", "xsim.log"], d, "xsim.out", job["timeout"])
        if not (d / "sim.saif").exists() or "AXS end" not in o3:
            res["error"] = "sim failed: " + (o2 + o3)[-300:]; return res
        (d / "pwr.tcl").write_text(f"""open_checkpoint post.dcp
set_units -power mW
read_saif -strip_path tb/dut sim.saif
report_power -file power_saif.rpt
quit
""")
        run([job["vivado"], "-mode", "batch", "-nojournal", "-log", "pwr.log", "-source", "pwr.tcl"], d, "pwr.out", job["timeout"])
        pw = (d / "power_saif.rpt").read_text(errors="ignore") if (d / "power_saif.rpt").exists() else ""
        res.update(dyn_mw=num(r"^\|\s*Dynamic \(mW\)\s*\|\s*([\d.]+)", pw), total_mw=num(r"Total On-Chip Power \(mW\)\s*\|\s*([\d.]+)", pw),
                   static_mw=num(r"Device Static \(mW\)\s*\|\s*([\d.]+)", pw),
                   confidence=(re.search(r"Overall confidence level\s*\|\s*(\w+)", pw) or [None, None])[1],
                   saif_nets_pct=num(r"Design Nets Matched\s*\|\s*[\d.]+%?\s*\(?\s*([\d.]+)", pw))
        res["ok"] = res["dyn_mw"] is not None
    except Exception as exc:
        res["error"] = str(exc)[:300]
    res["time_s"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-build", required=True); ap.add_argument("--run-results", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--designs", default="")
    ap.add_argument("--vivado", default=os.environ.get("AXFPGA_VIVADO", "vivado"))
    ap.add_argument("--parallel", type=int, default=3); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=6 * 3600)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from axfpga.pipeline import _top_ports, _with_meta_ports
    import run_pyals_yosys_suite as suite
    benches = {b["id"]: b for b in suite.define_benchmark_suite()}
    results = {r["id"]: r for r in json.loads(Path(a.run_results).read_text())}
    jobs = []
    for d in [x for x in (a.designs.split(",") if a.designs else sorted(results)) if x]:
        r, b, bdir = results[d], benches[d], Path(a.run_build) / d
        ports = _top_ports(b["files"], r["top"], b.get("clock"), b.get("reset"), b.get("reset_active_low"))
        meta = json.loads((bdir / "cone_meta.json").read_text()) if (bdir / "cone_meta.json").exists() else {}
        ports = _with_meta_ports(ports, meta, b.get("clock"), b.get("reset"), b.get("reset_active_low"))
        for v, fn in VARIANTS.items():
            vec = bdir / "power" / ("pwr_exact_vectors.hex" if v == "exact_yosys" else "pwr_approx_vectors.hex")
            if (v == "approx_yosys" and r["fell_back"]) or not (bdir / fn).exists() or not vec.exists():
                continue
            jobs.append(dict(design=d, variant=v, file=str((bdir / fn).resolve()), top=r["top"], part=r["device"],
                             ports=ports, vec=str(vec.resolve()), dir=str(out / d / v), vivado=a.vivado,
                             threads=a.threads, timeout=a.timeout))
    jobs.sort(key=lambda j: -Path(j["file"]).stat().st_size)
    print(len(jobs), "runs", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=a.parallel) as pool:
        for f in as_completed([pool.submit(run_one, j) for j in jobs]):
            r = f.result(); rows.append(r)
            print(f"{r['design']:22} {r['variant']:12} {'ok ' if r['ok'] else 'FAIL'} dyn {r.get('dyn_mw')} mW "
                  f"{r.get('time_s')}s {r.get('error', '')[:150]}", flush=True)
            (out / "saif_results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
