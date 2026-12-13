"""Parameter sweeps: wing fore-aft position, with or without body re-optimisation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from sonicrc.aero.wave_drag import harris_wave_drag
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.geometry.aircraft import Aircraft
from sonicrc.optimize.area_rule import AreaRuleResult, optimize_body


@dataclass(frozen=True)
class WingPositionPoint:
    """Wave drag (N) for wing apex ``x_apex`` (m); ``optimised`` set if the body was reshaped."""

    x_apex: float
    drag_n: float
    aircraft: Aircraft
    optimised: AreaRuleResult | None = None


def with_wing_apex(aircraft: Aircraft, x_apex: float, wing_name: str = "wing") -> Aircraft:
    """Copy of ``aircraft`` with the named wing's apex moved to ``x_apex`` (m)."""
    wings = tuple(
        replace(w, x_apex=float(x_apex)) if w.name == wing_name else w for w in aircraft.wings
    )
    return replace(aircraft, wings=wings)


def wing_position_sweep(
    aircraft: Aircraft,
    x_apex_values: Sequence[float],
    mach: float = 1.04,
    altitude_m: float = 0.0,
    wing_name: str = "wing",
    optimise_body: bool = False,
    **opt_kwargs: Any,
) -> list[WingPositionPoint]:
    """Wave drag (N) versus wing apex x; with ``optimise_body`` the body is re-shaped at each."""
    q = FlightCondition(mach, altitude_m).q
    out: list[WingPositionPoint] = []
    for xa in x_apex_values:
        ac = with_wing_apex(aircraft, xa, wing_name)
        if optimise_body:
            res = optimize_body(ac, mach, altitude_m, **opt_kwargs)
            out.append(WingPositionPoint(float(xa), res.drag_after_n, res.aircraft, res))
        else:
            out.append(WingPositionPoint(float(xa), harris_wave_drag(ac, mach).d_over_q * q, ac))
    return out


def best_wing_position(points: Sequence[WingPositionPoint]) -> WingPositionPoint:
    """Lowest-drag point of a sweep."""
    return min(points, key=lambda p: p.drag_n)
