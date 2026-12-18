"""Simulation-only copies of a design with its measured points as extra top outputs; never costed."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Tuple

from axfpga import cache

_PRIMS = ("LUT1", "LUT2", "LUT3", "LUT4", "LUT5", "LUT6", "CARRY4", "FDRE", "DSP48E1", "RAMB18E1", "RAMB36E1")


def port_name(point: str) -> str:
    return "axm_" + re.sub(r"\W", "_", point)


def _out(out_v: Path) -> Path:
    out_v = Path(out_v)
    return out_v if out_v.name.endswith("_exposed.v") else out_v.with_name(out_v.stem + "_exposed.v")


def _read(design_v: Path, top: str):
    from pyosys import libyosys as ys
    d = ys.Design()
    text = Path(design_v).read_text(errors="ignore")
    lib = "read_verilog -lib +/xilinx/cells_sim.v; " if any(p in text for p in _PRIMS) else ""
    ys.run_pass(f"{lib}read_verilog -sv {design_v}; hierarchy -check -top {top}; proc", d)
    return d, d.module(ys.IdString("\\" + top))


def _add_port(module, name: str, sig) -> None:
    from pyosys import libyosys as ys
    w = module.addWire(ys.IdString("\\" + port_name(name)), sig.size())
    w.port_output = True
    module.connect(ys.SigSpec(w), sig)


def _write(d, module, out: Path) -> Path:
    from pyosys import libyosys as ys
    module.fixup_ports()
    ys.run_pass(f"write_verilog -noattr {out}", d)
    return out


def _cached(design_v: Path, out: Path, build, **parts) -> Path:
    key = cache.make_key("expose", [design_v], **parts)
    hit = cache.load("expose", key)
    if hit is not None and cache.restore(hit[1], "exposed.v", out):
        return out
    build()
    cache.save("expose", key, True, {"exposed.v": out})
    return out


def expose_wires(design_v: Path, top: str, wires: Dict[str, str], out_v: Path) -> Path:
    """Flattened copy with each point (point -> flattened wire name) driving the top output port_name(point)."""
    out = _out(out_v)

    def build() -> None:
        from pyosys import libyosys as ys
        d, m = _read(design_v, top)
        ys.run_pass("flatten; opt_clean", d)
        m = d.module(ys.IdString("\\" + top))
        for point, wire in wires.items():
            w = m.wire(ys.IdString("\\" + wire))
            if w is None:
                raise KeyError(f"measured wire {wire!r} not in {top}")
            _add_port(m, point, ys.SigSpec(w))
        _write(d, m, out)

    return _cached(design_v, out, build, top=top, wires=sorted(wires.items()), mode="wires")


def expose_existing(design_v: Path, top: str, wires: Dict[str, str], out_v: Path) -> Tuple[Path, Dict[str, int]]:
    """Like expose_wires, but points whose wire is not in the flattened design are skipped; returns point -> width."""
    from pyosys import libyosys as ys
    out = _out(out_v)
    d, _ = _read(design_v, top)
    ys.run_pass("flatten", d)
    m = d.module(ys.IdString("\\" + top))
    found: Dict[str, int] = {}
    for point, wire in wires.items():
        w = m.wire(ys.IdString("\\" + wire))
        if w is not None:
            _add_port(m, point, ys.SigSpec(w))
            found[point] = w.width
    m.fixup_ports()                                      # register the new ports before opt_clean
    ys.run_pass("opt_clean", d)
    _write(d, m, out)
    return out, found


def expose_cone_ports(design_v: Path, top: str, cone_module: str, ports: Dict[str, str], out_v: Path) -> Path:
    """Copy with each point (point -> Cone port) driving port_name(point) from the Cone instance's connection."""
    out = _out(out_v)

    def build() -> None:
        from pyosys import libyosys as ys
        d, m = _read(design_v, top)
        inst = next((c for c in m.cells_.values() if c.type.str().lstrip("\\") == cone_module), None)
        if inst is None:
            raise KeyError(f"no instance of {cone_module} in {top}")
        for point, port in ports.items():
            pid = ys.IdString("\\" + port)
            if not inst.hasPort(pid):
                raise KeyError(f"{cone_module} has no port {port!r}")
            _add_port(m, point, inst.getPort(pid))
        _write(d, m, out)

    return _cached(design_v, out, build, top=top, cone=cone_module, ports=sorted(ports.items()), mode="cone")


def expose_probe_design(design_v: Path, top: str, cone_module: str, ports: Dict[str, str], names: Dict[str, str],
                        out_v: Path) -> Path:
    """expose_probe_shell built from the hierarchical design in one Yosys session (no flat shell read back)."""
    out = _out(out_v)

    def build() -> None:
        from pyosys import libyosys as ys
        d = ys.Design()
        text = Path(design_v).read_text(errors="ignore")
        lib = "read_verilog -lib +/xilinx/cells_sim.v; " if any(p in text for p in _PRIMS) else ""
        ys.run_pass(f"{lib}read_verilog -sv {design_v}; hierarchy -check -top {top}; setattr -unset keep_hierarchy; "
                    f"setattr -mod -set keep_hierarchy 1 {cone_module}; proc; flatten; opt_clean", d)
        m = d.module(ys.IdString("\\" + top))
        inst = next((c for c in m.cells_.values() if c.type.str().lstrip("\\") == cone_module), None)
        for point, port in ports.items():
            if inst is None or not inst.hasPort(ys.IdString("\\" + port)):
                raise KeyError(f"{cone_module} instance has no port {port!r}")
            _add_port(m, point, inst.getPort(ys.IdString("\\" + port)))
        for point, wire in names.items():
            w = m.wire(ys.IdString("\\" + wire))
            if w is None:
                raise KeyError(f"measured wire {wire!r} not in the design")
            _add_port(m, point, ys.SigSpec(w))
        m.fixup_ports()
        ys.run_pass(f"delete {cone_module}", d)
        ys.run_pass(f"write_verilog -noattr {out}", d)

    return _cached(design_v, out, build, top=top, cone=cone_module, ports=sorted(ports.items()),
                   names=sorted(names.items()), mode="probe_design")


def expose_probe_shell(shell_v: Path, cone_v: Path, top: str, cone_module: str, ports: Dict[str, str],
                       names: Dict[str, str], out_v: Path) -> Path:
    """Probe shell (Cone instance, no Cone module) with points exposed by Cone port or by shell wire name."""
    out = _out(out_v)

    def build() -> None:
        from pyosys import libyosys as ys
        d = ys.Design()
        text = Path(shell_v).read_text(errors="ignore")
        lib = "read_verilog -lib +/xilinx/cells_sim.v; " if any(p in text for p in _PRIMS) else ""
        ys.run_pass(f"{lib}read_verilog -lib {cone_v}; read_verilog -sv {shell_v}; hierarchy -top {top}; proc", d)
        m = d.module(ys.IdString("\\" + top))
        inst = next((c for c in m.cells_.values() if c.type.str().lstrip("\\") == cone_module), None)
        for point, port in ports.items():
            if inst is None or not inst.hasPort(ys.IdString("\\" + port)):
                raise KeyError(f"{cone_module} instance has no port {port!r}")
            _add_port(m, point, inst.getPort(ys.IdString("\\" + port)))
        for point, wire in names.items():
            w = m.wire(ys.IdString("\\" + wire))
            if w is None:
                raise KeyError(f"measured wire {wire!r} not in the probe shell")
            _add_port(m, point, ys.SigSpec(w))
        _write(d, m, out)

    return _cached(shell_v, out, build, top=top, cone=cone_module, ports=sorted(ports.items()),
                   names=sorted(names.items()), mode="probe")
