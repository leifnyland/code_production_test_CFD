"""TOML loader: inlet geometry, blow-in doors, variable-geometry limits and matching settings.

Degrees appear only in the TOML file (``*_deg`` keys); the returned objects are SI (m, m^2, rad).
Sections: ``[aircraft]`` (name, engine, altitude_m), ``[inlet]`` (type = pitot | axispike | ramp2d;
optional lip_bluntness = r_lip/R_capture),
``[doors]`` (area_cm2, max_mach), ``[variable]`` (optional actuator ranges), ``[analysis]``.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inletlab.geometry import DEFAULT_LIP_BLUNTNESS, AxiSpike, InletGeometry, Pitot, Ramp2D
from inletlab.variable import VariableInlet


@dataclass(frozen=True)
class Config:
    """One inlet study: engine, altitude, geometry with actuator limits, doors and matching."""

    name: str
    engine: str
    altitude_m: float
    variable: VariableInlet
    door_area: float  # blow-in door area [m^2], open for M <= door_max_mach
    door_max_mach: float
    throat_ratio: float
    diffuser_area_ratio: float

    @property
    def inlet(self) -> InletGeometry:
        """Base (actuator-neutral) inlet geometry."""
        return self.variable.base


def _pair(
    d: dict[str, Any], key: str, default: tuple[float, float] | None
) -> tuple[float, float] | None:
    v = d.get(key)
    if v is None:
        return default
    if len(v) != 2:
        raise ValueError(f"[variable] {key} needs two entries [lo, hi]")
    return float(v[0]), float(v[1])


def _build_inlet(t: dict[str, Any]) -> InletGeometry:
    kind = t.get("type")
    lb = float(t.get("lip_bluntness", DEFAULT_LIP_BLUNTNESS))
    if kind == "pitot":
        return Pitot(float(t["lip_radius_m"]), float(t.get("centrebody_radius_m", 0.0)), lb)
    if kind == "axispike":
        half = math.radians(float(t["cone_half_angle_deg"]))
        lip = float(t["cowl_lip_r_m"])
        rc = float(t.get("centrebody_r_m", 0.0))
        if "on_lip_mach" in t:
            return AxiSpike.on_lip(float(t["on_lip_mach"]), half, lip, rc, lb)
        return AxiSpike(half, float(t["tip_x_m"]), lip, rc, lb)
    if kind == "ramp2d":
        angles = tuple(math.radians(float(a)) for a in t["ramp_angles_deg"])
        width, cowl_h = float(t["width_m"]), float(t["cowl_h_m"])
        if "on_lip_mach" in t:
            return Ramp2D.on_lip(float(t["on_lip_mach"]), angles, width, cowl_h, lb)
        corners = tuple(float(x) for x in t.get("corner_x_m", ()))
        return Ramp2D(angles, width, float(t["apex_x_m"]), cowl_h, corners, lb)
    raise ValueError(f"[inlet] type must be pitot, axispike or ramp2d, got {kind!r}")


def load_config(path: str | Path) -> Config:
    """Parse a TOML study file into a :class:`Config` (raises ValueError on bad input)."""
    p = Path(path)
    with p.open("rb") as fh:
        data = tomllib.load(fh)
    if "inlet" not in data:
        raise ValueError(f"{p}: missing [inlet] section")
    aircraft = data.get("aircraft", {})
    doors = data.get("doors", {})
    analysis = data.get("analysis", {})
    door_area = float(doors.get("area_cm2", 0.0)) * 1e-4
    base = _build_inlet(data["inlet"])
    var = data.get("variable", {})
    variable = VariableInlet(
        base,
        spike_x_range=_pair(var, "spike_tip_range_m", None),
        cowl_dx_range=_pair(var, "cowl_dx_range_m", (0.0, 0.0)) or (0.0, 0.0),
        ramp_scale_range=_pair(var, "ramp_scale_range", (1.0, 1.0)) or (1.0, 1.0),
        door_area_max=door_area,
    )
    return Config(
        name=str(aircraft.get("name", p.stem)),
        engine=str(aircraft.get("engine", "P350-PRO-S")),
        altitude_m=float(aircraft.get("altitude_m", 0.0)),
        variable=variable,
        door_area=door_area,
        door_max_mach=float(doors.get("max_mach", 0.6)),
        throat_ratio=float(analysis.get("throat_ratio", 1.0)),
        diffuser_area_ratio=float(analysis.get("diffuser_area_ratio", 2.0)),
    )
