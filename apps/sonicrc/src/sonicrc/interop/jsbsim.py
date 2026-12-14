"""JSBSim aircraft XML skeleton: metrics, mass/inertia, engine thrust vs Mach, drag CD(Mach).

Conventions: lengths in m, masses in kg, inertia in kg m^2, thrust in N, with explicit ``unit``
attributes so JSBSim converts them. Locations use the sonicrc frame (x aft from the nose,
y starboard, z up). Products of inertia follow JSBSim's sign convention,
``ixy = integral(x y dm)`` (the negative of the off-diagonal of the inertia tensor).

The drag table is supplied by the caller (``machs``, ``cd``, ``ref_area``): it comes from the
drag build-up, and C_D is only meaningful with its reference area. The thrust table is computed
here from the installed-thrust model in ``propulsion.engine``.

This is a skeleton: it is not validated against the JSBSim schema or run in JSBSim.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sonicrc.core.atmosphere import FlightCondition
from sonicrc.geometry.aircraft import Aircraft
from sonicrc.mass.model import MassModel
from sonicrc.propulsion.engine import EngineSpec, ThrustModel, net_thrust

FloatArray = NDArray[np.float64]


def engine_thrust_table(
    spec: EngineSpec,
    machs: ArrayLike,
    altitude_m: float,
    model: ThrustModel = "pessimistic",
    count: int = 1,
) -> FloatArray:
    """Installed net thrust (N) of ``spec`` at each Mach in ``machs`` at ``altitude_m`` (m)."""
    ms = np.asarray(machs, dtype=float)
    return np.array(
        [
            count * net_thrust(spec, FlightCondition(float(m), altitude_m), model).thrust_N
            for m in ms
        ],
        dtype=float,
    )


def _table(parent: ET.Element, machs: FloatArray, values: FloatArray) -> None:
    """Append a Mach-indexed ``<table>`` (independent variable = velocities/mach)."""
    tbl = ET.SubElement(parent, "table")
    iv = ET.SubElement(tbl, "independentVar", lookup="row")
    iv.text = "velocities/mach"
    data = ET.SubElement(tbl, "tableData")
    rows = [f"  {float(m)!r} {float(v)!r}" for m, v in zip(machs, values, strict=True)]
    data.text = "\n" + "\n".join(rows)


def _loc(parent: ET.Element, name: str, xyz: FloatArray) -> None:
    loc = ET.SubElement(parent, "location", name=name, unit="M")
    for tag, v in zip(("x", "y", "z"), xyz, strict=True):
        ET.SubElement(loc, tag).text = repr(float(v))


def jsbsim_xml(
    ac: Aircraft,
    mass: MassModel,
    *,
    machs: ArrayLike,
    cd: ArrayLike,
    ref_area: float,
    engine: EngineSpec,
    altitude_m: float = 0.0,
    thrust_model: ThrustModel = "pessimistic",
    engine_count: int = 1,
) -> str:
    """JSBSim aircraft XML text.

    Args:
        ac: aircraft geometry (provides name, reference length and the wing span).
        mass: point-mass model (total mass, CG, inertia about CG).
        machs: Mach grid for the drag and thrust tables [-], strictly increasing.
        cd: drag coefficient on ``ref_area`` at each Mach [-].
        ref_area: reference area of ``cd`` [m^2].
        engine: turbojet whose net thrust vs Mach is tabulated.
        altitude_m: altitude for the thrust table [m].
        thrust_model: installed-thrust model passed to ``net_thrust``.
        engine_count: number of identical engines; tabulated thrust scales with it.
    """
    m_arr = np.asarray(machs, dtype=float)
    cd_arr = np.asarray(cd, dtype=float)
    if m_arr.ndim != 1 or m_arr.size < 2 or m_arr.shape != cd_arr.shape:
        raise ValueError("machs and cd must be equal-length 1-D arrays with >= 2 entries")
    if np.any(np.diff(m_arr) <= 0.0):
        raise ValueError("machs must be strictly increasing")
    if ref_area <= 0.0:
        raise ValueError("ref_area must be positive")
    spans = [2.0 * w.semi_span for w in ac.wings if not w.vertical]
    if not spans:
        raise ValueError("aircraft has no horizontal wing for the span metric")

    cg = mass.cg()
    inertia = mass.inertia_about_cg()
    thrust = engine_thrust_table(engine, m_arr, altitude_m, thrust_model, engine_count)

    root = ET.Element("fdm_config", name=f"sonicrc_{ac.name}", version="2.0", release="ALPHA")
    hdr = ET.SubElement(root, "fileheader")
    ET.SubElement(hdr, "author").text = "sonicrc"
    ET.SubElement(
        hdr, "description"
    ).text = f"Skeleton for {ac.name}; engine {engine.name}; thrust at {altitude_m!r} m."

    metrics = ET.SubElement(root, "metrics")
    ET.SubElement(metrics, "wingarea", unit="M2", value=repr(float(ref_area)))
    ET.SubElement(metrics, "wingspan", unit="M", value=repr(float(max(spans))))
    ET.SubElement(metrics, "chord", unit="M", value=repr(float(ac.ref_length)))
    _loc(metrics, "AERORP", cg)

    mb = ET.SubElement(root, "mass_balance")
    ET.SubElement(mb, "ixx", unit="KG*M2", value=repr(float(inertia[0, 0])))
    ET.SubElement(mb, "iyy", unit="KG*M2", value=repr(float(inertia[1, 1])))
    ET.SubElement(mb, "izz", unit="KG*M2", value=repr(float(inertia[2, 2])))
    ET.SubElement(mb, "ixy", unit="KG*M2", value=repr(float(-inertia[0, 1])))
    ET.SubElement(mb, "ixz", unit="KG*M2", value=repr(float(-inertia[0, 2])))
    ET.SubElement(mb, "iyz", unit="KG*M2", value=repr(float(-inertia[1, 2])))
    ET.SubElement(mb, "emptywt", unit="KG", value=repr(mass.total_mass()))
    _loc(mb, "CG", cg)

    prop = ET.SubElement(root, "propulsion")
    thr = ET.SubElement(prop, "function", name=f"sonicrc/{engine.name}/thrust_N")
    _table(thr, m_arr, thrust)

    aero = ET.SubElement(root, "aerodynamics")
    axis = ET.SubElement(aero, "axis", name="DRAG")
    cdf = ET.SubElement(axis, "function", name="aero/coefficient/CD_sonicrc")
    _table(cdf, m_arr, cd_arr)

    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"
