"""Inlet-engine matching: demand vs supply, operating point, mode, installed thrust.

External-compression results arrive as plain inputs (EntryConditions): capture area, upstream
recovery, maximum mass-flow ratio and capture-plane Mach. The engine demand is
sonicrc.propulsion.engine.net_thrust(..., inlet_recovery=r).mass_flow; supply is the smaller of
the capture-limited flow (mfr_max rho V A_c) and the choked-throat flow. Modes (Seddon &
Goldsmith ch. 6): subcritical (demand < supply, spillage), critical (terminal shock at the
throat), supercritical (shock swallowed into the diffuser until demand = supply), starved
(shock would have to sit past the engine face). Buzz: subcritical with M0 > 1 and
MFR < buzz limit (empirical, Dailey/Ferri order 0.7-0.8). SI units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

from scipy.optimize import brentq
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.core.constants import GAMMA, R_AIR
from sonicrc.core.gasdynamics import (
    mach_from_area_ratio,
    normal_shock,
    pitot_recovery,
)
from sonicrc.propulsion.data import resolve_engine
from sonicrc.propulsion.engine import EngineSpec, EngineState, net_thrust

from inletlab.diffuser import (
    Diffuser,
    diffuser_recovery,
    shock_mach_max,
    shock_position,
)
from inletlab.drag import (
    DragBreakdown,
    additive_drag,
    cowl_drag_breakdown,
)
from inletlab.drag import lip_suction_fraction as lip_suction_eta
from inletlab.geometry import DEFAULT_LIP_BLUNTNESS

Mode = Literal["subcritical", "critical", "supercritical", "starved", "buzz"]

_FLUX_STAR = math.sqrt(GAMMA / R_AIR) * (2.0 / (GAMMA + 1.0)) ** (
    (GAMMA + 1.0) / (2.0 * (GAMMA - 1.0))
)  # sonic mass flux sqrt(T0)/p0 [s/m]


@dataclass(frozen=True)
class EntryConditions:
    """External-compression result handed to the matcher (plain inputs, SI)."""

    recovery: float  # total-pressure recovery of the external system [-]
    mfr_max: float  # A0/A_c when the capture limit is reached (inf: no limit) [-]
    mach_entry: float  # capture-plane Mach at that limit [-]

    @classmethod
    def pitot(cls, cond: FlightCondition) -> EntryConditions:
        """Pitot inlet: normal shock at the lip when supersonic, no capture limit if subsonic."""
        m = cond.mach
        if m <= 1.0:
            return cls(1.0, math.inf, m)
        return cls(pitot_recovery(m), 1.0, normal_shock(m).mach2)


@dataclass(frozen=True)
class OperatingPoint:
    """Matched inlet/engine operating point."""

    mode: Mode
    recovery: float  # total p0_face / p0_inf [-]
    mass_flow: float  # engine air flow [kg/s]
    mfr: float  # A0 / A_c [-]
    shock_mach: float  # terminal-shock pre-shock Mach (1 if none) [-]
    shock_x: float | None  # shock station from the throat [m], None if not in diffuser
    mach_entry: float  # capture-plane Mach [-]
    p0_entry: float  # total pressure at capture plane [Pa]
    buzz_margin: float  # mfr - buzz limit (negative = buzz) [-]
    engine: EngineState


@dataclass(frozen=True)
class InstalledThrust:
    """Installed thrust with its breakdown [N]."""

    installed_N: float
    net_thrust_N: float
    drag: DragBreakdown
    point: OperatingPoint


def _freestream_flux(cond: FlightCondition) -> float:
    """Free-stream mass flux rho V [kg/(m^2 s)]."""
    return float(cond.atm.rho) * cond.V


def demand(spec: EngineSpec, cond: FlightCondition, recovery: float) -> EngineState:
    """Engine state (cycle model) for face recovery ``recovery``."""
    try:
        return net_thrust(spec, cond, model="cycle", inlet_recovery=recovery)
    except ValueError:  # fixed nozzle cannot swallow the flow at very low p02: free-nozzle model
        return net_thrust(spec, cond, model="cycle", inlet_recovery=recovery, fixed_nozzle=False)


def size_capture_area(
    spec: EngineSpec, cond: FlightCondition, recovery: float | None = None
) -> float:
    """Capture area A_c = mdot/(rho V) [m^2] giving MFR = 1 at ``cond`` (pitot recovery default)."""
    r = pitot_recovery(cond.mach) if recovery is None else recovery
    return demand(spec, cond, r).mass_flow / _freestream_flux(cond)


def throat_mach(mass_flow: float, p0_entry: float, t0: float, a_throat: float) -> float:
    """Subsonic throat Mach for mass flow through a_throat (1 if choked) [-]."""
    a_star = mass_flow * math.sqrt(t0) / (p0_entry * _FLUX_STAR)
    return mach_from_area_ratio(max(a_throat / a_star, 1.0), False)


def buzz_limit_mfr() -> float:
    """Empirical subcritical MFR below which supersonic pitot-type inlets buzz [-]."""
    return 0.75


def match(
    spec: EngineSpec,
    cond: FlightCondition,
    capture_area: float,
    diffuser: Diffuser,
    external: EntryConditions | None = None,
    buzz_mfr: float | None = None,
) -> OperatingPoint:
    """Solve the inlet/engine operating point (see module docstring for the modes)."""
    if cond.mach <= 0.0:
        raise ValueError("matching requires mach > 0")
    if capture_area <= 0.0 or diffuser.throat_area > capture_area * (1 + 1e-9):
        raise ValueError("need 0 < throat_area <= capture_area")
    ext = external or EntryConditions.pitot(cond)
    bz = buzz_limit_mfr() if buzz_mfr is None else buzz_mfr
    p0e = ext.recovery * cond.p0
    t0 = cond.T0
    flux = _freestream_flux(cond)
    cap_throat = _FLUX_STAR * p0e / math.sqrt(t0) * diffuser.throat_area
    cap_capture = ext.mfr_max * flux * capture_area
    cap = min(cap_throat, cap_capture)

    def recovery_at(m: float) -> float:
        mt = throat_mach(m, p0e, t0, diffuser.throat_area)
        return ext.recovery * diffuser_recovery(diffuser, mt)

    def resid(m: float) -> float:
        return demand(spec, cond, recovery_at(m)).mass_flow - m

    shock_mach = 1.0
    shock_x: float | None = None
    if resid(cap) < 0.0:  # engine wants less than supply: spillage
        m = float(brentq(resid, 1e-3 * cap, cap, xtol=1e-12 * cap, rtol=1e-12))
        r = recovery_at(m)
        mode: Mode = "critical" if m >= 0.995 * cap else "subcritical"
    else:  # shock swallowed into the diffuser until demand = supply
        m = cap
        r_crit = recovery_at(m)
        ms_max = shock_mach_max(diffuser)

        def resid_s(ms: float) -> float:
            return demand(spec, cond, r_crit * normal_shock(ms).p02_p01).mass_flow - m

        if resid_s(ms_max) > 0.0:
            shock_mach, mode = ms_max, "starved"
        else:
            shock_mach = (
                1.0 if resid_s(1.0) <= 0.0 else float(brentq(resid_s, 1.0, ms_max, xtol=1e-12))
            )
            mode = "critical" if shock_mach < 1.02 else "supercritical"
        r = r_crit * (normal_shock(shock_mach).p02_p01 if shock_mach > 1.0 else 1.0)
        shock_x = shock_position(diffuser, shock_mach)
    state = demand(spec, cond, r)
    mfr = m / (flux * capture_area)
    if mode == "subcritical" and cond.mach > 1.0 and mfr < bz:
        mode = "buzz"
    # Capture-plane state: entry Mach at the capture limit, else subsonic from area ratio.
    if m >= cap_capture * (1 - 1e-9) and ext.mach_entry >= 1.0:
        m_e = ext.mach_entry
    else:
        m_e = throat_mach(m, p0e, t0, capture_area)
    return OperatingPoint(mode, r, m, mfr, shock_mach, shock_x, m_e, p0e, mfr - bz, state)


def installed_thrust(
    engine: str | EngineSpec,
    cond: FlightCondition,
    capture_area: float,
    diffuser: Diffuser | None = None,
    external: EntryConditions | None = None,
    throat_ratio: float = 1.0,
    diffuser_area_ratio: float = 2.0,
    lip_suction_fraction: float | None = None,
    lip_bluntness: float = DEFAULT_LIP_BLUNTNESS,
    cowl_max_area: float | None = None,
    buzz_mfr: float | None = None,
    cowl_drag_in_airframe: bool = False,
) -> InstalledThrust:
    """Installed thrust [N] = net_thrust(recovery) - additive(+spillage) - cowl drag, and the point.

    Defaults: pitot external flow, conical 7 deg diffuser of throat = throat_ratio * capture,
    cowl maximum area = engine frontal area (>= capture area). With ``cowl_drag_in_airframe`` the
    cowl friction/wave terms are zeroed (the airframe drag already contains the nacelle); only
    the additive/spillage drag is charged to the inlet. Lip suction recovers a fraction of the
    additive drag from ``lip_bluntness`` (r_lip/R_capture, see drag.lip_suction_fraction) unless
    ``lip_suction_fraction`` is given explicitly.
    """
    if isinstance(engine, str):
        spec, count = resolve_engine(engine)
        if count != 1:
            raise ValueError("installed_thrust handles a single engine")
    else:
        spec = engine
    dif = diffuser or Diffuser.conical(throat_ratio * capture_area, diffuser_area_ratio)
    op = match(spec, cond, capture_area, dif, external, buzz_mfr)
    add = additive_drag(cond, capture_area, op.mass_flow, op.p0_entry, op.mach_entry)
    a_max = cowl_max_area if cowl_max_area is not None else math.pi / 4.0 * spec.diameter_m**2
    eta = (
        lip_suction_eta(lip_bluntness, cond.mach)
        if lip_suction_fraction is None
        else lip_suction_fraction
    )
    drag = cowl_drag_breakdown(cond, add, capture_area, a_max, eta)
    if cowl_drag_in_airframe:
        drag = replace(drag, cowl_friction_N=0.0, cowl_pressure_N=0.0)
    return InstalledThrust(op.engine.thrust_N - drag.total_N, op.engine.thrust_N, drag, op)
