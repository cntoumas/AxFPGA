"""Functional RAMB18E1/RAMB36E1 models: Yosys' cells_sim.v has timing-only stubs, so mapped BRAMs simulate to X."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

_COMMON_PARAMS = """
    parameter integer DOA_REG = 0;
    parameter integer DOB_REG = 0;
    parameter INIT_A = 36'h0;
    parameter INIT_B = 36'h0;
    parameter INIT_FILE = "NONE";
    parameter RAM_MODE = "TDP";
    parameter RDADDR_COLLISION_HWCONFIG = "DELAYED_WRITE";
    parameter integer READ_WIDTH_A = 0;
    parameter integer READ_WIDTH_B = 0;
    parameter RSTREG_PRIORITY_A = "RSTREG";
    parameter RSTREG_PRIORITY_B = "RSTREG";
    parameter SIM_COLLISION_CHECK = "ALL";
    parameter SIM_DEVICE = "7SERIES";
    parameter SRVAL_A = 36'h0;
    parameter SRVAL_B = 36'h0;
    parameter WRITE_MODE_A = "WRITE_FIRST";
    parameter WRITE_MODE_B = "WRITE_FIRST";
    parameter integer WRITE_WIDTH_A = 0;
    parameter integer WRITE_WIDTH_B = 0;
    parameter IS_CLKARDCLK_INVERTED = 1'b0;
    parameter IS_CLKBWRCLK_INVERTED = 1'b0;
    parameter IS_ENARDEN_INVERTED = 1'b0;
    parameter IS_ENBWREN_INVERTED = 1'b0;
    parameter IS_RSTRAMARSTRAM_INVERTED = 1'b0;
    parameter IS_RSTRAMB_INVERTED = 1'b0;
    parameter IS_RSTREGARSTREG_INVERTED = 1'b0;
    parameter IS_RSTREGB_INVERTED = 1'b0;
"""

_PORTS_36 = """
    output CASCADEOUTA, output CASCADEOUTB,
    output [31:0] DOADO, output [31:0] DOBDO, output [3:0] DOPADOP, output [3:0] DOPBDOP,
    output [7:0] ECCPARITY, output [8:0] RDADDRECC, output SBITERR, output DBITERR,
    input ENARDEN, input CLKARDCLK, input RSTRAMARSTRAM, input RSTREGARSTREG, input CASCADEINA, input REGCEAREGCE,
    input ENBWREN, input CLKBWRCLK, input RSTRAMB, input RSTREGB, input CASCADEINB, input REGCEB,
    input INJECTDBITERR, input INJECTSBITERR,
    input [15:0] ADDRARDADDR, input [15:0] ADDRBWRADDR, input [31:0] DIADI, input [31:0] DIBDI,
    input [3:0] DIPADIP, input [3:0] DIPBDIP, input [3:0] WEA, input [7:0] WEBWE
"""

_PORTS_18 = """
    input CLKARDCLK, input CLKBWRCLK, input ENARDEN, input ENBWREN, input REGCEAREGCE, input REGCEB,
    input RSTRAMARSTRAM, input RSTRAMB, input RSTREGARSTREG, input RSTREGB,
    input [13:0] ADDRARDADDR, input [13:0] ADDRBWRADDR, input [15:0] DIADI, input [15:0] DIBDI,
    input [1:0] DIPADIP, input [1:0] DIPBDIP, input [1:0] WEA, input [3:0] WEBWE,
    output [15:0] DOADO, output [15:0] DOBDO, output [1:0] DOPADOP, output [1:0] DOPBDOP
"""

_BODY = """
    localparam NB = {nb}, NP = {np}, AT = {at}, DW = {dw}, PW = {pw}, FULL = {full};
    function integer dw(input integer w); dw = (w >= 72) ? 64 : (w >= 36) ? 32 : (w >= 18) ? 16 : (w >= 9) ? 8 : w; endfunction
    function integer pw(input integer w); pw = (w >= 72) ? 8 : (w >= 36) ? 4 : (w >= 18) ? 2 : (w >= 9) ? 1 : 0; endfunction
    function integer lg(input integer v); begin lg = 0; while ((1 << lg) < v) lg = lg + 1; end endfunction
    localparam SDP = RAM_MODE == "SDP";
    localparam RAW = READ_WIDTH_A, RBW = READ_WIDTH_B;
    localparam WAW = SDP ? 0 : WRITE_WIDTH_A, WBW = WRITE_WIDTH_B;
    localparam [71:0] INIT_LO = INIT_A, INIT_HI = INIT_B, SR_LO = SRVAL_A, SR_HI = SRVAL_B;

    reg [NB-1:0] mem;
    reg [NP-1:0] memp;
    reg [63:0] la_d, ra_d, lb_d, rb_d;
    reg [7:0] la_p, ra_p, lb_p, rb_p;

    task rd(input integer w, input [15:0] addr, output [63:0] d, output [7:0] p);
        integer i, wd, wp, a;
        begin
            wd = dw(w); wp = pw(w); a = (addr[AT:0] >> lg(wd)); d = 64'h0; p = 8'h0;
            for (i = 0; i < wd; i = i + 1) d[i] = mem[a * wd + i];
            for (i = 0; i < wp; i = i + 1) p[i] = memp[a * wp + i];
        end
    endtask

    task wr(input integer w, input [15:0] addr, input [63:0] d, input [7:0] p, input [7:0] we);
        integer i, wd, wp, a;
        begin
            wd = dw(w); wp = pw(w); a = (addr[AT:0] >> lg(wd));
            for (i = 0; i < wd; i = i + 1) if (we[wd >= 8 ? i / 8 : 0]) mem[a * wd + i] = d[i];
            for (i = 0; i < wp; i = i + 1) if (we[i]) memp[a * wp + i] = p[i];
        end
    endtask

    function [63:0] sr_d(input [71:0] lo, input [71:0] hi, input integer w);
        sr_d = (w >= FULL) ? {{hi[DW-1:0], lo[DW-1:0]}} : (lo & ((72'h1 << dw(w)) - 1));
    endfunction
    function [7:0] sr_p(input [71:0] lo, input [71:0] hi, input integer w);
        sr_p = (w >= FULL) ? {{hi[DW+:PW], lo[DW+:PW]}} : ((lo >> dw(w)) & ((72'h1 << pw(w)) - 1));
    endfunction

    initial begin
        mem = {{{init}}};
        memp = {{{initp}}};
        la_d = sr_d(INIT_LO, INIT_HI, RAW); la_p = sr_p(INIT_LO, INIT_HI, RAW);
        lb_d = sr_d(INIT_HI, INIT_HI, RBW); lb_p = sr_p(INIT_HI, INIT_HI, RBW);
        ra_d = la_d; ra_p = la_p; rb_d = lb_d; rb_p = lb_p;
    end

    wire clka = CLKARDCLK ^ IS_CLKARDCLK_INVERTED, clkb = CLKBWRCLK ^ IS_CLKBWRCLK_INVERTED;
    wire ena = ENARDEN ^ IS_ENARDEN_INVERTED, enb = ENBWREN ^ IS_ENBWREN_INVERTED;
    wire rsta = RSTRAMARSTRAM ^ IS_RSTRAMARSTRAM_INVERTED, rstb = RSTRAMB ^ IS_RSTRAMB_INVERTED;
    wire rrga = RSTREGARSTREG ^ IS_RSTREGARSTREG_INVERTED, rrgb = RSTREGB ^ IS_RSTREGB_INVERTED;
    wire [63:0] wd_b = (WBW >= FULL) ? {{DIBDI, DIADI}} : DIBDI;
    wire [7:0] wp_b = (WBW >= FULL) ? {{DIPBDIP, DIPADIP}} : DIPBDIP;
    wire [7:0] we_a = WEA, we_b = WEBWE;
    reg [63:0] td; reg [7:0] tp;

    always @(posedge clka) begin
        if (DOA_REG && (rrga && (RSTREG_PRIORITY_A == "RSTREG" || REGCEAREGCE))) begin ra_d <= sr_d(SR_LO, SR_HI, RAW); ra_p <= sr_p(SR_LO, SR_HI, RAW); end
        else if (DOA_REG && REGCEAREGCE) begin ra_d <= la_d; ra_p <= la_p; end
        if (ena) begin
            if (RAW > 0 && (WRITE_MODE_A == "READ_FIRST" || WAW == 0 || (WRITE_MODE_A == "NO_CHANGE" && we_a == 0))) begin
                rd(RAW, ADDRARDADDR, td, tp); la_d <= td; la_p <= tp;
            end
            if (WAW > 0 && we_a != 0) wr(WAW, ADDRARDADDR, DIADI, DIPADIP, we_a);
            if (RAW > 0 && WAW > 0 && WRITE_MODE_A == "WRITE_FIRST") begin rd(RAW, ADDRARDADDR, td, tp); la_d <= td; la_p <= tp; end
            if (rsta) begin la_d <= sr_d(SR_LO, SR_HI, RAW); la_p <= sr_p(SR_LO, SR_HI, RAW); end
        end
    end

    always @(posedge clkb) begin
        if (DOB_REG && (rrgb && (RSTREG_PRIORITY_B == "RSTREG" || REGCEB))) begin rb_d <= sr_d(SR_HI, SR_HI, RBW); rb_p <= sr_p(SR_HI, SR_HI, RBW); end
        else if (DOB_REG && REGCEB) begin rb_d <= lb_d; rb_p <= lb_p; end
        if (enb) begin
            if (RBW > 0 && (WRITE_MODE_B == "READ_FIRST" || WBW == 0 || (WRITE_MODE_B == "NO_CHANGE" && we_b == 0))) begin
                rd(RBW, ADDRBWRADDR, td, tp); lb_d <= td; lb_p <= tp;
            end
            if (WBW > 0 && we_b != 0) wr(WBW, ADDRBWRADDR, wd_b, wp_b, we_b);
            if (RBW > 0 && WBW > 0 && WRITE_MODE_B == "WRITE_FIRST") begin rd(RBW, ADDRBWRADDR, td, tp); lb_d <= td; lb_p <= tp; end
            if (rstb) begin lb_d <= sr_d(SR_HI, SR_HI, RBW); lb_p <= sr_p(SR_HI, SR_HI, RBW); end
        end
    end

    wire [63:0] oa_d = DOA_REG ? ra_d : la_d, ob_d = DOB_REG ? rb_d : lb_d;
    wire [7:0] oa_p = DOA_REG ? ra_p : la_p, ob_p = DOB_REG ? rb_p : lb_p;
    assign DOADO = oa_d[DW-1:0];
    assign DOPADOP = oa_p[PW-1:0];
    assign DOBDO = (RAW >= FULL) ? oa_d[2*DW-1:DW] : ob_d[DW-1:0];
    assign DOPBDOP = (RAW >= FULL) ? oa_p[2*PW-1:PW] : ob_p[PW-1:0];
"""

_PARAMS_36 = """
    parameter EN_ECC_READ = "FALSE";
    parameter EN_ECC_WRITE = "FALSE";
    parameter RAM_EXTENSION_A = "NONE";
    parameter RAM_EXTENSION_B = "NONE";
"""

_EXTRA_36 = """
    assign CASCADEOUTA = 1'b0;
    assign CASCADEOUTB = 1'b0;
    assign ECCPARITY = 8'h0;
    assign RDADDRECC = 9'h0;
    assign SBITERR = 1'b0;
    assign DBITERR = 1'b0;
"""


def _module(name: str, ports: str, n_init: int, n_initp: int, nb: int, np_: int, at: int, dw: int, pw: int,
            full: int, extra: str, params: str = "") -> str:
    inits = params + "".join(f"    parameter INIT_{i:02X} = 256'h0;\n" for i in range(n_init))
    inits += "".join(f"    parameter INITP_{i:02X} = 256'h0;\n" for i in range(n_initp))
    init = ", ".join(f"INIT_{i:02X}" for i in reversed(range(n_init)))
    initp = ", ".join(f"INITP_{i:02X}" for i in reversed(range(n_initp)))
    body = _BODY.format(nb=nb, np=np_, at=at, dw=dw, pw=pw, full=full, init=init, initp=initp)
    return f"module {name} ({ports});\n{_COMMON_PARAMS}{inits}{body}{extra}endmodule\n"


def models() -> str:
    """Verilog of the two BRAM models."""
    return (_module("RAMB18E1", _PORTS_18, 64, 8, 16384, 2048, 13, 16, 2, 36, "")
            + _module("RAMB36E1", _PORTS_36, 128, 16, 32768, 4096, 14, 32, 4, 72, _EXTRA_36, _PARAMS_36))


_STUB = re.compile(r"^module (RAMB18E1|RAMB36E1) \(.*?^endmodule\s*$", re.S | re.M)


def patched_cells_sim(original: Path) -> Path:
    """cells_sim.v with the BRAM stubs replaced by functional models, written once per content hash."""
    text = Path(original).read_text(errors="ignore")
    if not _STUB.search(text):
        return Path(original)
    out_text = _STUB.sub("", text) + "\n" + models()
    digest = hashlib.sha256(out_text.encode()).hexdigest()[:16]
    out_dir = Path(os.environ.get("AXFPGA_SIM_LIB_DIR") or Path(tempfile.gettempdir()) / f"axfpga_simlib_{os.getuid()}")
    out = out_dir / f"cells_sim_{digest}.v"
    if not out.is_file():
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(out_text)
        os.replace(tmp, out)
    return out
