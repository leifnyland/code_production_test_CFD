"""Mass model: point-mass CG, inertia about CG, fuel-burn CG travel and mass-limit check.

Fuel items are mass items whose name contains "fuel" but not "system"; their mass is scaled
by ``fuel_fraction``. The engine is the mass item whose name contains "engine"; the propulsion
database is consulted only when the aircraft has no such item (so it is never double counted).
Units: lengths m, masses kg, inertia kg m^2.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from sonicrc.geometry.aircraft import Aircraft, MassItem

FloatArray = NDArray[np.float64]
MASS_LIMIT_KG = 25.0


def is_engine_item(name: str) -> bool:
    """True if a mass item is the propulsion unit (name contains "engine")."""
    return "engine" in name.lower()


def is_fuel_item(name: str) -> bool:
    """True if a mass item is fuel (name contains "fuel" but not "system")."""
    low = name.lower()
    return "fuel" in low and "system" not in low


@dataclass(frozen=True)
class MassModel:
    """Point-mass aircraft model; ``items`` are full-fuel masses (engine included)."""

    items: tuple[MassItem, ...]
    fuel_fraction: float = 1.0
    limit_kg: float = MASS_LIMIT_KG

    def __post_init__(self) -> None:
        if not 0.0 <= self.fuel_fraction <= 1.0:
            raise ValueError(f"fuel_fraction must be in [0, 1], got {self.fuel_fraction}")
        if self.limit_kg <= 0.0:
            raise ValueError("limit_kg must be positive")

    @classmethod
    def from_aircraft(
        cls,
        aircraft: Aircraft,
        *,
        engine_mass_kg: float | None = None,
        engine_x: float | None = None,
        fuel_fraction: float = 1.0,
    ) -> MassModel:
        """Model from ``aircraft.mass_items``.

        If no item is named like an engine, one is added at ``engine_x`` (m, required) with
        mass ``engine_mass_kg`` or, if that is None, the mass from the propulsion database.
        """
        items = list(aircraft.mass_items)
        if not any(is_engine_item(m.name) for m in items):
            if engine_x is None:
                raise ValueError("no engine mass item; pass engine_x (m) to add the engine")
            if engine_mass_kg is None:
                # Lazy import: the propulsion database is only needed in this fallback path.
                from sonicrc.propulsion.data import resolve_engine

                spec, n_eng = resolve_engine(aircraft.engine_name)
                engine_mass_kg = n_eng * spec.mass_kg
            items.append(
                MassItem(aircraft.engine_name, float(engine_mass_kg), float(engine_x), 0.0, 0.0)
            )
        return cls(tuple(items), fuel_fraction=fuel_fraction)

    def with_fuel_fraction(self, fraction: float) -> MassModel:
        """Copy with fuel scaled to ``fraction`` of its full-tank mass (0 = empty, 1 = full)."""
        return replace(self, fuel_fraction=fraction)

    def effective_items(self) -> tuple[MassItem, ...]:
        """Mass items with fuel masses scaled by ``fuel_fraction``."""
        return tuple(
            m._replace(mass_kg=m.mass_kg * self.fuel_fraction) if is_fuel_item(m.name) else m
            for m in self.items
        )

    def total_mass(self) -> float:
        """Total mass (kg) at the current fuel fraction."""
        return float(sum(m.mass_kg for m in self.effective_items()))

    def fuel_mass(self) -> float:
        """Fuel mass (kg) at the current fuel fraction."""
        return float(sum(m.mass_kg for m in self.effective_items() if is_fuel_item(m.name)))

    def _arrays(self) -> tuple[FloatArray, FloatArray]:
        items = self.effective_items()
        mass = np.array([m.mass_kg for m in items], dtype=float)
        if mass.size == 0 or mass.sum() <= 0.0:
            raise ValueError("mass model has no positive mass")
        pos = np.array([[m.x, m.y, m.z] for m in items], dtype=float)
        return pos, mass

    def cg(self) -> FloatArray:
        """Centre of gravity (x, y, z) in m (x aft from nose tip)."""
        pos, mass = self._arrays()
        return np.asarray((mass @ pos) / mass.sum(), dtype=float)

    def inertia_about_cg(self) -> FloatArray:
        """3x3 inertia tensor (kg m^2) about the CG for point masses (parallel-axis form)."""
        pos, mass = self._arrays()
        r = pos - (mass @ pos) / mass.sum()
        r2 = np.einsum("ij,ij->i", r, r)
        tensor = float(np.sum(mass * r2)) * np.eye(3) - (r * mass[:, None]).T @ r
        return np.asarray(tensor, dtype=float)

    def check_limit(self) -> bool:
        """True if total mass is at or below ``limit_kg`` (25 kg by default)."""
        return self.total_mass() <= self.limit_kg


def cg_shift_to_target(model: MassModel, target_x: float, movable: list[str]) -> dict[str, float]:
    """Axial moves dx (m, positive aft) per movable item name that put the CG at ``target_x``.

    The required moment change ``M * (target_x - cg_x)`` is shared equally between the named
    items; every item with a given name moves by the same dx. Masses are the effective
    (fuel-scaled) masses. Raises KeyError for unknown names, ValueError for empty input.
    """
    if not movable:
        raise ValueError("movable must name at least one mass item")
    names = sorted(set(movable))
    items = model.effective_items()
    present = {m.name for m in items}
    missing = [n for n in names if n not in present]
    if missing:
        raise KeyError(f"no mass item named {missing}; available: {sorted(present)}")
    mass_of = {n: sum(m.mass_kg for m in items if m.name == n) for n in names}
    if any(v <= 0.0 for v in mass_of.values()):
        raise ValueError("movable items must have positive mass")
    moment = model.total_mass() * (target_x - float(model.cg()[0]))
    share = moment / len(names)
    return {n: share / mass_of[n] for n in names}
