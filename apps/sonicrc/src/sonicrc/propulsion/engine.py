"""Turbojet thrust models: 'pessimistic' (static Ve) and 'cycle' (single-spool cycle).

Equations follow Mattingly, "Elements of Gas Turbine Propulsion" (2nd ed., AIAA 2012):
isentropic total/static relations, choked convergent nozzle, corrected mass flow.
Net thrust F = (mdot_air + mdot_f) Ve - mdot_air V0 + (p9 - p0) A9.

The 'cycle' model is a calibrated approximation, not a validated engine map: compressor
pressure ratio and corrected flow scale with corrected speed (see _run_cycle), the
turbine inlet temperature T04 is held at its static calibrated value (ECU EGT limit),
and the convergent nozzle throat area A8 is FIXED, sized once at the static sea-level
calibration point (choked continuity). In flight the spool runs at its fixed mechanical speed
(nc = 1/sqrt(theta)) and T04 is solved so the nozzle swallows the compressor flow
(mass-flow matching); T04 therefore floats off its static value (no EGT cap is applied;
reported T04 can be read from the solve). ``fixed_nozzle=False`` restores the old optimistic
behaviour (nozzle area from continuity at each point, T04 held).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from scipy.optimize import brentq  # type: ignore[import-untyped]

from sonicrc.core.atmosphere import FlightCondition
from sonicrc.core.constants import GAMMA, P0, RHO0, T0

ThrustModel = Literal["pessimistic", "cycle", "ram", "installed"]  # installed: external table

# Standard-day sea-level reference for the corrected-speed definition [K].
T_REF: float = T0
# Lower-heating-value and cold-section gamma used by the cycle model.
LHV_DEFAULT_J_KG: float = 43.0e6

# Calibration bracket for T04 [K]; static cycle must bracket the static Ve target.
_T04_BRACKET: tuple[float, float] = (900.0, 2000.0)


@dataclass(frozen=True)
class EngineSpec:
    """Static sea-level data and cycle assumptions for one turbojet (SI units)."""

    name: str
    mass_flow_kg_s: float  # static air mass flow [kg/s]
    exhaust_velocity_m_s: float  # static fully expanded jet velocity [m/s]
    diameter_m: float  # engine outer diameter [m]
    tailpipe_diameter_m: float  # nozzle exit diameter, reference only [m]
    mass_kg: float  # engine mass [kg]
    price_eur: float | None  # list price [EUR], None if unknown
    fuel_flow_kg_s: float  # static fuel flow [kg/s]
    source: str  # provenance; estimated values are marked "est."
    # Cycle design-point assumptions (documented approximations).
    pi_c0: float = 3.5  # static compressor pressure ratio [-]
    eta_c: float = 0.75  # compressor isentropic efficiency [-]
    eta_t: float = 0.80  # turbine isentropic efficiency [-]
    pi_b: float = 0.95  # combustor total-pressure ratio [-]
    eta_m: float = 0.98  # shaft mechanical efficiency [-]
    cp_cold: float = 1005.0  # cold-section cp [J/(kg K)], gamma 1.4
    cp_hot: float = 1150.0  # hot-gas cp [J/(kg K)]
    gamma_hot: float = 1.33  # hot-gas ratio of specific heats [-]
    lhv_j_kg: float = LHV_DEFAULT_J_KG  # fuel lower heating value [J/kg]
    eta_b: float = 0.95  # combustor efficiency [-]
    t04_k: float | None = None  # calibrated turbine inlet total temperature [K]

    @property
    def tailpipe_area_m2(self) -> float:
        """Geometric tailpipe exit area from the tailpipe diameter [m^2] (reference only)."""
        return math.pi * self.tailpipe_diameter_m**2 / 4.0


@dataclass(frozen=True)
class EngineState:
    """Installed operating point of an engine at one flight condition (SI units)."""

    thrust_N: float  # net thrust = gross - ram drag [N]
    gross_N: float  # gross thrust = mdot_exit Ve + pressure term [N]
    ram_drag_N: float  # inlet momentum drag mdot_air V0 [N]
    mass_flow: float  # air mass flow [kg/s]
    exhaust_velocity: float  # jet velocity [m/s]
    fuel_flow: float  # fuel mass flow [kg/s]
    pressure_thrust_N: float = 0.0  # (p9 - p0) A9 [N]
    exit_mach: float | None = None  # nozzle exit Mach (cycle model only)
    nozzle_choked: bool = False  # convergent nozzle choked (cycle model only)


@dataclass(frozen=True)
class _CycleResult:
    """Internal output of one cycle evaluation."""

    mdot_air: float
    mdot_fuel: float
    ve: float
    pressure_thrust: float
    exit_mach: float
    choked: bool
    gross: float
    nozzle_flow: float = 0.0  # nozzle mass flux per unit throat area [kg/s/m^2]
    exit_area: float = 0.0  # continuity exit area [m^2]


def _run_cycle_t04(
    spec: EngineSpec,
    t04: float,
    t02: float,
    p02: float,
    p_amb: float,
    nc: float,
) -> _CycleResult:
    """Evaluate the single-spool turbojet at turbine inlet temperature t04.

    nc is the corrected speed N/sqrt(T02/288.15); physical speed equals the design speed.
    Compressor (approximate map): pi_c - 1 = (pi_c0 - 1) nc^2, corrected flow
    mdot_c = mdot0 nc^1.5 (approximation, not a measured map).
    """
    gam_c = GAMMA
    gam_h = spec.gamma_hot
    r_hot = spec.cp_hot * (gam_h - 1.0) / gam_h

    # Compressor: pressure ratio from corrected speed, air flow from corrected flow.
    pi_c = 1.0 + (spec.pi_c0 - 1.0) * nc**2
    mdot_c = spec.mass_flow_kg_s * nc**1.5
    mdot_air = mdot_c * (p02 / P0) / math.sqrt(t02 / T_REF)
    t03 = t02 * (1.0 + (pi_c ** ((gam_c - 1.0) / gam_c) - 1.0) / spec.eta_c)
    w_comp = spec.cp_cold * (t03 - t02)  # compressor work per kg air [J/kg]

    # Fuel from combustor energy balance.
    fuel_air = (spec.cp_hot * t04 - spec.cp_cold * t03) / (spec.eta_b * spec.lhv_j_kg)
    mdot_fuel = mdot_air * fuel_air

    # Turbine: work equals compressor work / eta_m; T04 held at calibrated value.
    t05 = t04 - w_comp / (spec.eta_m * spec.cp_hot)
    p04 = spec.pi_b * pi_c * p02
    turb_ratio = (1.0 - (1.0 - t05 / t04) / spec.eta_t) ** (-gam_h / (gam_h - 1.0))
    p05 = p04 / turb_ratio

    # Convergent nozzle: exit state from total state and ambient pressure.
    mdot_exit = mdot_air + mdot_fuel
    npr = max(p05 / p_amb, 1.0)
    crit = ((gam_h + 1.0) / 2.0) ** (gam_h / (gam_h - 1.0))
    if npr >= crit:
        t9 = t05 * 2.0 / (gam_h + 1.0)
        p9 = p05 * (2.0 / (gam_h + 1.0)) ** (gam_h / (gam_h - 1.0))
        ve = math.sqrt(gam_h * r_hot * t9)
        exit_mach = 1.0
        choked = True
    else:
        exit_mach = math.sqrt(2.0 / (gam_h - 1.0) * (npr ** ((gam_h - 1.0) / gam_h) - 1.0))
        t9 = t05 / (1.0 + 0.5 * (gam_h - 1.0) * exit_mach**2)
        p9 = p_amb
        ve = exit_mach * math.sqrt(gam_h * r_hot * t9)
        choked = False
    rho9 = p9 / (r_hot * t9)
    a9_area = mdot_exit / (rho9 * ve) if ve > 0.0 else 0.0  # exit area from continuity [m^2]
    # Nozzle flow per unit throat area [kg/s/m^2]; multiplied by A8 in the fixed-nozzle solve.
    nozzle_capacity = _nozzle_flow(1.0, p05, t05, p_amb, gam_h, r_hot)
    pressure_thrust = (p9 - p_amb) * a9_area
    gross = mdot_exit * ve + pressure_thrust
    return _CycleResult(
        mdot_air=mdot_air,
        mdot_fuel=mdot_fuel,
        ve=ve,
        pressure_thrust=pressure_thrust,
        exit_mach=exit_mach,
        choked=choked,
        gross=gross,
        nozzle_flow=nozzle_capacity,
        exit_area=a9_area,
    )


def _nozzle_flow(
    a8: float, p05: float, t05: float, p_amb: float, gam: float, r: float
) -> float:
    """Convergent-nozzle mass flow [kg/s] through throat area a8 (choked or subsonic)."""
    npr = max(p05 / p_amb, 1.0)
    crit = ((gam + 1.0) / 2.0) ** (gam / (gam - 1.0))
    if npr >= crit:
        m = 1.0
    else:
        m = math.sqrt(2.0 / (gam - 1.0) * (npr ** ((gam - 1.0) / gam) - 1.0))
    return (
        a8 * p05 / math.sqrt(t05) * math.sqrt(gam / r) * m
        * (1.0 + 0.5 * (gam - 1.0) * m**2) ** (-(gam + 1.0) / (2.0 * (gam - 1.0)))
    )


def nozzle_throat_area(spec: EngineSpec) -> float:
    """Fixed convergent-nozzle throat area A8 [m^2] sized at the static sea-level point."""
    t04 = spec.t04_k if spec.t04_k is not None else calibrate_t04(spec)
    res = _run_cycle_t04(spec, t04, T0, P0, P0, nc=1.0)
    # A8 from continuity at the static (choked) exit state: A = mdot / (rho9 * Ve).
    return float(res.exit_area)


def _run_cycle(
    spec: EngineSpec,
    t04: float,
    t02: float,
    p02: float,
    p_amb: float,
    nc: float,
    a8: float | None = None,
) -> _CycleResult:
    """Cycle at t04, or, if a8 is given, at the T04 for which a fixed nozzle swallows the flow."""
    if a8 is None:
        return _run_cycle_t04(spec, t04, t02, p02, p_amb, nc)
    # Matching at fixed throat A8. Spool at its mechanical-speed cap (nc as given); throttle T04
    # down from the EGT limit (static value) until the throat passes the compressor flow.
    # If even T04 = limit leaves the nozzle too small (cold/high altitude: corrected speed
    # above design), hold T04 at the limit and lower spool speed instead.
    def resid_t(t: float) -> float:
        r = _run_cycle_t04(spec, t, t02, p02, p_amb, nc)
        return a8 * r.nozzle_flow - (r.mdot_air + r.mdot_fuel)

    def resid_n(n: float) -> float:
        r = _run_cycle_t04(spec, t04, t02, p02, p_amb, n)
        return a8 * r.nozzle_flow - (r.mdot_air + r.mdot_fuel)

    t_hi = t04 + 1e-3
    if resid_t(t_hi) >= 0.0:
        lo = 700.0
        if resid_t(lo) > 0.0:
            raise ValueError(f"{spec.name}: fixed nozzle cannot be matched above T04 = {lo} K")
        t_sol = float(brentq(resid_t, lo, t_hi, xtol=1e-9))
        return _run_cycle_t04(spec, t_sol, t02, p02, p_amb, nc)
    n_lo = 0.3
    if resid_n(n_lo) < 0.0:
        raise ValueError(f"{spec.name}: fixed nozzle cannot be matched down to nc = {n_lo}")
    n_sol = float(brentq(resid_n, n_lo, nc, xtol=1e-12))
    return _run_cycle_t04(spec, t04, t02, p02, p_amb, n_sol)


def calibrate_t04(spec: EngineSpec) -> float:
    """Static turbine inlet temperature T04 [K] reproducing mdot*Ve at sea level (root find)."""

    def residual(t04: float) -> float:
        res = _run_cycle_t04(spec, t04, T0, P0, P0, nc=1.0)
        return res.gross - spec.mass_flow_kg_s * spec.exhaust_velocity_m_s

    lo, hi = _T04_BRACKET
    if residual(lo) * residual(hi) > 0.0:
        raise ValueError(f"{spec.name}: static Ve target not bracketed by T04 in {lo}-{hi} K")
    return float(brentq(residual, lo, hi, xtol=1e-6))


def _pessimistic(spec: EngineSpec, cond: FlightCondition) -> EngineState:
    """Static exhaust velocity; mass flow scaled by the density ratio only."""
    mdot = spec.mass_flow_kg_s * float(cond.atm.rho) / RHO0
    gross = mdot * spec.exhaust_velocity_m_s
    ram = mdot * cond.V
    return EngineState(
        thrust_N=gross - ram,
        gross_N=gross,
        ram_drag_N=ram,
        mass_flow=mdot,
        exhaust_velocity=spec.exhaust_velocity_m_s,
        fuel_flow=spec.fuel_flow_kg_s * mdot / spec.mass_flow_kg_s,
    )


def _cycle(
    spec: EngineSpec, cond: FlightCondition, inlet_recovery: float, fixed_nozzle: bool = True
) -> EngineState:
    """Single-spool cycle at a flight condition with inlet total-pressure recovery."""
    t04 = spec.t04_k if spec.t04_k is not None else calibrate_t04(spec)
    t02 = cond.T0
    p02 = cond.p0 * inlet_recovery
    nc = 1.0 / math.sqrt(t02 / T_REF)  # physical speed fixed at design
    a8 = nozzle_throat_area(spec) if fixed_nozzle else None
    res = _run_cycle(spec, t04, t02, p02, float(cond.atm.p), nc, a8)
    ram = res.mdot_air * cond.V
    return EngineState(
        thrust_N=res.gross - ram,
        gross_N=res.gross,
        ram_drag_N=ram,
        mass_flow=res.mdot_air,
        exhaust_velocity=res.ve,
        fuel_flow=res.mdot_fuel,
        pressure_thrust_N=res.pressure_thrust,
        exit_mach=res.exit_mach,
        nozzle_choked=res.choked,
    )


def net_thrust(
    spec: EngineSpec,
    cond: FlightCondition,
    model: ThrustModel = "pessimistic",
    inlet_recovery: float = 1.0,
    fixed_nozzle: bool = True,
) -> EngineState:
    """Installed net thrust [N] of an engine at a flight condition.

    'pessimistic': static Ve, mdot scaled by rho/rho0 (inlet_recovery not used).
    'cycle' (alias 'ram'): calibrated single-spool cycle with inlet recovery, see _cycle;
    fixed_nozzle=True (default) holds the static-sized throat area, False is the old model.
    """
    if inlet_recovery <= 0.0:
        raise ValueError("inlet_recovery must be positive")
    if model == "pessimistic":
        return _pessimistic(spec, cond)
    if model in ("cycle", "ram"):
        return _cycle(spec, cond, inlet_recovery, fixed_nozzle)
    raise ValueError(f"unknown thrust model {model!r}")
