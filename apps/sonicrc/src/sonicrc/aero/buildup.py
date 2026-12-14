"""Total drag build-up: friction (T4), Mach-dependent base, wave, induced, inlet spillage.

Units: SI; drag in newtons, lift coefficient on ``aircraft.ref_area``.

Overrides applied on top of ``parasite_drag`` (T4):
* Base drag: T4 uses constant Cp_base = -0.29. Here -Cp_base(M) follows Raymer (5th ed. Sec. 12.5,
  base-drag fits, recalled from the text, verify): subsonic 0.12 + 0.13 M^2, supersonic
  0.139 + 0.419 (M - 1.161)^2, smoothstep-blended over 1.0 <= M <= 1.2 to avoid a jump. It acts on
  the base area minus the jet exit area, as in T4. ``DragBreakdown.components`` is a plain dict, so
  the "base" entry is simply replaced.
* Inlet spillage: T11 additive drag (no cowl credit) times (1 - lip-suction credit). The credit
  models cowl-lip suction recovering part of the additive force on a rounded lip (Seddon &
  Goldsmith, Intake Aerodynamics, ch. 2-3; Hoerner). Assumed default: 50 % up to M = 0.9, fading
  linearly to 0 at M = 1.1 (detached bow shock, no lip suction). Engineering assumption.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sonicrc.aero.friction import EXCRESCENCE_FRAC, parasite_drag
from sonicrc.aero.lift import induced_drag_factor
from sonicrc.aero.transonic import WaveDragCurve, aircraft_mdd, build_wave_curve
from sonicrc.aero.types import DragBreakdown
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.core.gasdynamics import pitot_recovery
from sonicrc.geometry.aircraft import Aircraft
from sonicrc.propulsion.data import resolve_engine
from sonicrc.propulsion.engine import EngineSpec, ThrustModel, net_thrust
from sonicrc.propulsion.inlet import pitot_inlet

LIP_CREDIT_SUBSONIC: float = 0.5  # fraction of additive drag recovered as lip suction, M <= 0.9
LIP_CREDIT_FULL_MACH: float = 0.9
LIP_CREDIT_ZERO_MACH: float = 1.1


@dataclass(frozen=True)
class TrimDrag(DragBreakdown):
    """Drag breakdown at a trimmed lift coefficient (``cl_trim`` on ``ref_area``)."""

    cl_trim: float = 0.0
    weight_N: float = 0.0


def base_pressure_coeff(mach: float) -> float:
    """Base pressure coefficient Cp_base [-] (negative) versus Mach (Raymer-type fit)."""
    sub = 0.12 + 0.13 * mach**2
    sup = 0.139 + 0.419 * (mach - 1.161) ** 2
    t = min(max((mach - 1.0) / 0.2, 0.0), 1.0)
    w = t * t * (3.0 - 2.0 * t)
    return -((1.0 - w) * sub + w * sup)


def lip_suction_credit(mach: float, subsonic_credit: float = LIP_CREDIT_SUBSONIC) -> float:
    """Fraction [-] of additive drag recovered by cowl-lip suction (assumed, see module)."""
    t = (LIP_CREDIT_ZERO_MACH - mach) / (LIP_CREDIT_ZERO_MACH - LIP_CREDIT_FULL_MACH)
    return subsonic_credit * min(max(t, 0.0), 1.0)


def _spillage_N(
    aircraft: Aircraft,
    cond: FlightCondition,
    engine: EngineSpec | None,
    thrust_model: ThrustModel,
    lip_credit: float | None,
) -> float:
    """Net inlet spillage drag [N] after lip-suction credit (0 if the table includes it)."""
    if thrust_model == "installed":
        tt = aircraft.thrust_table
        if tt is not None and tt.spillage_in_thrust:
            return 0.0
        thrust_model = "cycle"
    if engine is not None:
        spec, n_eng = engine, 1
    else:
        spec, n_eng = resolve_engine(aircraft.engine_name)
    mdot = n_eng * net_thrust(spec, cond, thrust_model, pitot_recovery(cond.mach)).mass_flow
    add = pitot_inlet(cond, aircraft.flow_through.inlet_area, mdot).spillage_drag_N
    credit = lip_suction_credit(cond.mach) if lip_credit is None else lip_credit
    return add * (1.0 - credit)


def drag_polar(
    aircraft: Aircraft,
    cond: FlightCondition,
    cl: float,
    *,
    wave_curve: WaveDragCurve | None = None,
    engine: EngineSpec | None = None,
    thrust_model: ThrustModel = "cycle",
    lip_credit: float | None = None,
    interference: float = 1.0,
    excrescence_frac: float = EXCRESCENCE_FRAC,
    transition_frac: float = 0.0,
    misc_drag_area: Mapping[str, float] | None = None,
) -> TrimDrag:
    """Drag by component [N] at flight condition ``cond`` and lift coefficient ``cl``.

    Components: friction per surface ("body", wing names), "excrescence", "base", "wave",
    "induced", "spillage". Pass a prebuilt ``wave_curve`` to avoid re-running Harris (~0.7 s per
    supersonic anchor). Mass flow for spillage comes from ``net_thrust`` (default: database
    engine of the aircraft, "cycle" model).
    """
    q = cond.q
    if q <= 0.0:
        raise ValueError("drag build-up requires mach > 0")
    comps = dict(
        parasite_drag(
            aircraft, cond, interference, excrescence_frac, transition_frac, misc_drag_area
        ).components
    )
    body = aircraft.body
    a_base = max(
        0.0, math.pi * float(body.radius(body.length)) ** 2 - aircraft.flow_through.exit_area
    )
    comps["base"] = -base_pressure_coeff(cond.mach) * q * a_base

    curve = wave_curve if wave_curve is not None else build_wave_curve(aircraft, cond.mach)
    comps["wave"] = float(curve.d_over_q(cond.mach, aircraft_mdd(aircraft, cl))[0]) * q

    lifting = [w for w in aircraft.wings if not w.vertical]
    main = max(lifting, key=lambda w: w.planform_area())
    k_ac = induced_drag_factor(main, cond.mach) * aircraft.ref_area / main.planform_area()
    comps["induced"] = k_ac * cl**2 * q * aircraft.ref_area
    comps["spillage"] = _spillage_N(aircraft, cond, engine, thrust_model, lip_credit)
    return TrimDrag(components=comps, q=q, cl_trim=cl)


def total_drag(
    aircraft: Aircraft, cond: FlightCondition, weight_N: float, **kwargs: Any
) -> TrimDrag:
    """Trimmed level-flight drag [N]: CL = W/(q S_ref), then ``drag_polar`` (same kwargs)."""
    if weight_N < 0.0:
        raise ValueError("weight_N must be non-negative")
    cl = weight_N / (cond.q * aircraft.ref_area)
    res = drag_polar(aircraft, cond, cl, **kwargs)
    return TrimDrag(res.components, res.q, cl_trim=cl, weight_N=weight_N)
