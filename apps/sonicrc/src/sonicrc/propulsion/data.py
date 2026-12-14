"""Turbojet database for the sonicrc baseline and alternatives (static sea-level data)."""

from __future__ import annotations

from dataclasses import replace
from typing import Final

from sonicrc.propulsion.engine import EngineSpec, calibrate_t04

_P350_PRO_S_RAW = EngineSpec(
    name="P350-PRO-S",
    mass_flow_kg_s=0.65,
    exhaust_velocity_m_s=556.0,
    diameter_m=0.136,
    tailpipe_diameter_m=0.066,
    mass_kg=2.89,
    price_eur=7349.0,
    fuel_flow_kg_s=0.0135,
    source="docs/PLAN.md design notes; fuel flow 0.0135 kg/s est.",
)

_P400_PRO_RAW = EngineSpec(
    name="P400-PRO",
    mass_flow_kg_s=0.67,
    exhaust_velocity_m_s=589.0,
    diameter_m=0.147,
    tailpipe_diameter_m=0.070,
    mass_kg=3.6,
    price_eur=12181.0,
    fuel_flow_kg_s=0.015,
    source="docs/PLAN.md design notes; mass 3.6 kg, fuel flow 0.015 kg/s est.",
)

# Class-level estimate only: tailpipe (0.485 x diameter, P350 ratio) and fuel flow
# (P350 fuel-air ratio) are scaled estimates; price not given.
_SW220_CLASS_RAW = EngineSpec(
    name="SW220-class",
    mass_flow_kg_s=0.40,
    exhaust_velocity_m_s=520.0,
    diameter_m=0.115,
    tailpipe_diameter_m=0.056,
    mass_kg=2.0,
    price_eur=None,
    fuel_flow_kg_s=0.0083,
    source=(
        "docs/PLAN.md class estimate: 0.40 kg/s, 520 m/s, 2.0 kg est.; "
        "tailpipe 56 mm est.; fuel 0.0083 kg/s est.; price unknown"
    ),
)


def _calibrated(spec: EngineSpec) -> EngineSpec:
    """Return spec with the static turbine inlet temperature T04 calibrated to its Ve."""
    return replace(spec, t04_k=calibrate_t04(spec))


P350_PRO_S: Final[EngineSpec] = _calibrated(_P350_PRO_S_RAW)
P400_PRO: Final[EngineSpec] = _calibrated(_P400_PRO_RAW)
SW220_CLASS: Final[EngineSpec] = _calibrated(_SW220_CLASS_RAW)

ENGINES: Final[dict[str, EngineSpec]] = {
    e.name: e for e in (P350_PRO_S, P400_PRO, SW220_CLASS)
}


def resolve_engine(name: str) -> tuple[EngineSpec, int]:
    """Parse "P350-PRO-S" or "2xP350-PRO-S" into (database spec, engine count >= 1)."""
    head, sep, rest = name.partition("x")
    if sep and head.isdigit() and int(head) >= 1 and rest in ENGINES:
        return ENGINES[rest], int(head)
    return get_engine(name), 1


def get_engine(name: str) -> EngineSpec:
    """Return the engine spec with the given name; raise KeyError listing valid names."""
    try:
        return ENGINES[name]
    except KeyError:
        raise KeyError(f"unknown engine {name!r}; available: {sorted(ENGINES)}") from None
