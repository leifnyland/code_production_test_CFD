"""Installed-thrust table (Mach x altitude) produced by an external inlet tool, e.g. inletlab.

TOML layout (rows = altitudes, columns = Mach)::

    [meta]    name, cowl_drag_in_airframe = true, spillage_in_thrust = true
    [table]   machs = [...], alts_m = [...], thrust_N = [[...], ...], recovery = [[...]],
              fuel_flow_kg_s = [[...]]

Bilinear interpolation, clamped to the table edges. SI units (N, m, kg/s).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ThrustTable:
    """Installed net thrust [N], recovery [-] and fuel flow [kg/s] on a Mach x altitude grid."""

    machs: FloatArray
    alts_m: FloatArray
    thrust_N: FloatArray  # shape (n_alt, n_mach)
    recovery: FloatArray
    fuel_flow_kg_s: FloatArray
    name: str = "installed"
    cowl_drag_in_airframe: bool = True
    spillage_in_thrust: bool = True

    def __post_init__(self) -> None:
        shape = (len(self.alts_m), len(self.machs))
        for a in (self.thrust_N, self.recovery, self.fuel_flow_kg_s):
            if a.shape != shape:
                raise ValueError(f"table arrays must have shape {shape}, got {a.shape}")
        if np.any(np.diff(self.machs) <= 0) or np.any(np.diff(self.alts_m) <= 0):
            raise ValueError("machs and alts_m must be strictly increasing")

    def _interp(self, grid: FloatArray, mach: float, alt: float) -> float:
        m = float(np.clip(mach, self.machs[0], self.machs[-1]))
        h = float(np.clip(alt, self.alts_m[0], self.alts_m[-1]))
        rows = np.array([np.interp(m, self.machs, r) for r in grid])
        return float(np.interp(h, self.alts_m, rows))

    def thrust(self, mach: float, alt: float) -> float:
        """Installed net thrust [N] at (Mach, altitude [m])."""
        return self._interp(self.thrust_N, mach, alt)

    def recovery_at(self, mach: float, alt: float) -> float:
        """Inlet total-pressure recovery [-] at (Mach, altitude [m])."""
        return self._interp(self.recovery, mach, alt)

    def fuel_flow(self, mach: float, alt: float) -> float:
        """Fuel flow [kg/s] at (Mach, altitude [m])."""
        return self._interp(self.fuel_flow_kg_s, mach, alt)


def load_thrust_table(path: str | Path) -> ThrustTable:
    """Load a thrust table TOML (see module docstring)."""
    with open(path, "rb") as fh:
        d = tomllib.load(fh)
    t, meta = d["table"], d.get("meta", {})
    return ThrustTable(
        np.asarray(t["machs"], dtype=float),
        np.asarray(t["alts_m"], dtype=float),
        np.asarray(t["thrust_N"], dtype=float),
        np.asarray(t["recovery"], dtype=float),
        np.asarray(t["fuel_flow_kg_s"], dtype=float),
        str(meta.get("name", "installed")),
        bool(meta.get("cowl_drag_in_airframe", True)),
        bool(meta.get("spillage_in_thrust", True)),
    )


def dump_thrust_table(table: ThrustTable) -> str:
    """Serialise to TOML text readable by ``load_thrust_table``."""

    def arr(v: FloatArray) -> str:
        return "[" + ", ".join(repr(float(x)) for x in v) + "]"

    def mat(m: FloatArray) -> str:
        return "[\n" + "".join(f"  {arr(r)},\n" for r in m) + "]"

    return "\n".join([
        "[meta]",
        f'name = "{table.name}"',
        f"cowl_drag_in_airframe = {str(table.cowl_drag_in_airframe).lower()}",
        f"spillage_in_thrust = {str(table.spillage_in_thrust).lower()}",
        "",
        "[table]",
        f"machs = {arr(table.machs)}",
        f"alts_m = {arr(table.alts_m)}",
        f"thrust_N = {mat(table.thrust_N)}",
        f"recovery = {mat(table.recovery)}",
        f"fuel_flow_kg_s = {mat(table.fuel_flow_kg_s)}",
        "",
    ])
