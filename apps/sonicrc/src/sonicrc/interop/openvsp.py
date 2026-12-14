"""OpenVSP model generator: emits a Python script that builds the aircraft in OpenVSP.

The script is returned as text and is never executed here, so openvsp does not need to be
installed to generate it. Units inside the generated script are millimetres (OpenVSP's
native unit); the input ``Aircraft`` is in SI metres, so all lengths are scaled by 1000.

Calls use the ``openvsp`` Python API names (``vsp.AddGeom``, ``vsp.SetParmVal``,
``vsp.AddSubSurf(geom_id, vsp.SS_LINE)``, ...). Parameter names are the documented OpenVSP
ones as far as known; they have not been checked against a running openvsp installation.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from sonicrc.geometry.aircraft import Aircraft
from sonicrc.geometry.wing import Wing

FloatArray = NDArray[np.float64]

MM_PER_M = 1000.0
# Inflow / outflow Line sub-surfaces on the fuselage, in OpenVSP surface U units.
INFLOW_U = 1.02  # keep "Less than" this U (forebody inflow plane)
OUTFLOW_U = 5.98  # keep "Greater than" this U (aft outflow plane)
DEFAULT_MACH = 1.04  # wave-drag evaluation Mach (just above M=1 for the area-rule target)
DEFAULT_SLICES = 100  # minimum Mach-plane slices for the wave-drag integration


def _fmt(v: float) -> str:
    """Python literal for a float in mm (or a dimensionless value), 6 significant digits."""
    return f"{float(v):.6g}"


def _fuselage_stations(ac: Aircraft, n_stations: int) -> FloatArray:
    """Axial stations (m) for the fuselage cross-sections, cosine-clustered at both ends."""
    xi = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_stations)))
    return np.asarray(xi * ac.body.length, dtype=float)


def _fuselage_block(ac: Aircraft, n_stations: int) -> list[str]:
    length_mm = ac.body.length * MM_PER_M
    x_m = _fuselage_stations(ac, n_stations)
    radii_m = np.asarray(ac.body.radius(x_m), dtype=float)
    lines = [
        "# -- fuselage (body of revolution from radius stations) -------------------------",
        'fuse_id = vsp.AddGeom("FUSELAGE")',
        f'vsp.SetParmVal(fuse_id, "Length", "Design", {_fmt(length_mm)})',
        "xsec_surf = vsp.GetXSecSurf(fuse_id, 0)",
        f"# {n_stations} stations; x_mm and diameter_mm taken from the SI body definition",
        "fuse_stations = [",
    ]
    for xm, rm in zip(x_m, radii_m, strict=True):
        lines.append(f"    ({_fmt(xm * MM_PER_M)}, {_fmt(2.0 * rm * MM_PER_M)}),")
    lines += [
        "]",
        "# Reuse the default XSec count where possible, insert the rest.",
        "while vsp.GetNumXSec(xsec_surf) < len(fuse_stations):",
        "    vsp.InsertXSec(fuse_id, vsp.GetNumXSec(xsec_surf) - 1, vsp.XS_CIRCLE)",
        "for i, (x_mm, dia_mm) in enumerate(fuse_stations):",
        "    xs = vsp.GetXSec(xsec_surf, i)",
        "    vsp.ChangeXSecShape(xsec_surf, i, vsp.XS_CIRCLE)",
        "    frac = x_mm / fuse_stations[-1][0] if fuse_stations[-1][0] > 0 else 0.0",
        '    vsp.SetParmVal(vsp.GetXSecParm(xs, "XLocPercent"), frac)',
        '    vsp.SetParmVal(vsp.GetXSecParm(xs, "Circle_Diameter"), dia_mm)',
        "vsp.Update()",
        "",
    ]
    return lines


def _wing_block(w: Wing) -> list[str]:
    var = f"{w.name}_id"
    # Horizontal surfaces: full span = 2 * semi_span, mirrored about the XZ plane by OpenVSP.
    # Vertical surfaces: OpenVSP builds wings along +Y, so rotate 90 deg about X to stand up.
    span_mm = (w.semi_span if w.vertical else 2.0 * w.semi_span) * MM_PER_M
    lines = [
        f"# -- {w.name} ({'vertical fin' if w.vertical else 'horizontal surface'}) ---------------",
        f'{var} = vsp.AddGeom("WING")',
        f'vsp.SetParmVal({var}, "TotalSpan", "WingGeom", {_fmt(span_mm)})',
        f'vsp.SetParmVal({var}, "Root_Chord", "XSec_1", {_fmt(w.root_chord * MM_PER_M)})',
        f'vsp.SetParmVal({var}, "Tip_Chord", "XSec_1", {_fmt(w.tip_chord * MM_PER_M)})',
        f'vsp.SetParmVal({var}, "Sweep", "XSec_1", {_fmt(w.le_sweep_deg)})',
        f'vsp.SetParmVal({var}, "SweepLocation", "XSec_1", 0.0)  # sweep measured at LE',
        f'vsp.SetParmVal({var}, "ThickChord", "XSecCurve", {_fmt(w.t_c_root)})',
        f'vsp.SetParmVal({var}, "X_Rel_Location", "XForm", {_fmt(w.x_apex * MM_PER_M)})',
        f'vsp.SetParmVal({var}, "Y_Rel_Location", "XForm", {_fmt(w.y_root * MM_PER_M)})',
        f'vsp.SetParmVal({var}, "Z_Rel_Location", "XForm", {_fmt(w.z * MM_PER_M)})',
    ]
    if w.vertical:
        lines.append(f'vsp.SetParmVal({var}, "Y_Rel_Rotation", "XForm", 90.0)')
    else:
        lines.append(f'vsp.SetParmVal({var}, "Sym_Planar_Flag", "Sym", vsp.SYM_XZ)')
    lines.append("")
    return lines


def _subsurface_block(geom: str, label: str, u: float, keep_less: bool) -> list[str]:
    side = "LESS" if keep_less else "GREATER"
    return [
        f"# Line sub-surface '{label}': keep U {'<' if keep_less else '>'} {u} ({side})",
        f"{label}_id = vsp.AddSubSurf({geom}, vsp.SS_LINE)",
        f'vsp.SetParmVal({label}_id, "UParam", "SS_Line", {u})',
        f'vsp.SetParmVal({label}_id, "LessGreater", "SS_Line", vsp.SS_{side})',
        "",
    ]


def _analysis_block(ac: Aircraft, mach: float, n_slices: int) -> list[str]:
    return [
        "# -- analysis settings (VSPAERO wave drag, Mach-plane slicing) -------------------",
        f"# Wave-drag evaluation: M = {mach:.3f}, at least {n_slices} slices (Mach-plane cuts).",
        f"# Reference area {ac.ref_area:.6g} m^2 and reference length {ac.ref_length:.6g} m.",
        "ref_area_mm2 = " + _fmt(ac.ref_area * MM_PER_M * MM_PER_M),
        "ref_length_mm = " + _fmt(ac.ref_length * MM_PER_M),
        'vsp.SetAnalysisInputDefaults("VSPAEROSweep")',
        f'vsp.SetDoubleAnalysisInput("VSPAEROSweep", "MachStart", [{mach:.6g}])',
        f'vsp.SetIntAnalysisInput("VSPAEROSweep", "NumSlices", [{int(n_slices)}])',
        'vsp.SetDoubleAnalysisInput("VSPAEROSweep", "RefArea", [ref_area_mm2])',
        'vsp.SetDoubleAnalysisInput("VSPAEROSweep", "RefLength", [ref_length_mm])',
        "",
    ]


def openvsp_script(
    ac: Aircraft,
    *,
    mach: float = DEFAULT_MACH,
    n_slices: int = DEFAULT_SLICES,
    n_stations: int = 21,
    include_subsurfaces: bool = True,
) -> str:
    """Python source (text) that builds ``ac`` in OpenVSP with lengths in mm.

    Args:
        mach: wave-drag evaluation Mach number [-].
        n_slices: minimum number of Mach-plane slices [-].
        n_stations: fuselage cross-section count (>= 2).
        include_subsurfaces: add the Less/Greater Line sub-surfaces at U=1.02 and U=5.98.

    The returned text is valid Python (checked by ``compile`` in the tests) but is not run.
    """
    if n_stations < 2:
        raise ValueError("n_stations must be >= 2")
    if n_slices < 100:
        raise ValueError("n_slices must be >= 100 for the wave-drag integration")
    if mach <= 0.0:
        raise ValueError("mach must be positive")
    out: list[str] = [
        '"""OpenVSP model for ' + ac.name + ", generated by sonicrc (do not edit by hand).",
        "",
        "Run inside an environment with openvsp installed. Units: mm.",
        '"""',
        "",
        "import openvsp as vsp",
        "",
        "vsp.ClearVSPModel()",
        "",
    ]
    out += _fuselage_block(ac, n_stations)
    for w in ac.wings:
        out += _wing_block(w)
    if include_subsurfaces:
        out += _subsurface_block("fuse_id", "inflow", INFLOW_U, keep_less=True)
        out += _subsurface_block("fuse_id", "outflow", OUTFLOW_U, keep_less=False)
    out += _analysis_block(ac, mach, n_slices)
    out += [
        "# Save the model; VSPAERO sweep is run separately (not executed by sonicrc).",
        f'vsp.WriteVSPFile("{ac.name}.vsp3")',
        "",
    ]
    return "\n".join(out)


def write_openvsp_script(
    path: str,
    ac: Aircraft,
    *,
    mach: float = DEFAULT_MACH,
    n_slices: int = DEFAULT_SLICES,
    n_stations: int = 21,
    include_subsurfaces: bool = True,
) -> None:
    """Write :func:`openvsp_script` output to ``path`` (UTF-8 text)."""
    text = openvsp_script(
        ac,
        mach=mach,
        n_slices=n_slices,
        n_stations=n_stations,
        include_subsurfaces=include_subsurfaces,
    )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
