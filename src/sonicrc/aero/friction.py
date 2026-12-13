"""Skin friction and parasite drag build-up (Raymer component build-up method).

Friction: C_f from flat-plate laws with compressibility corrections, times a form factor FF
and wetted area S_wet, divided by the reference area: C_D0 = sum(Cf FF Q S_wet) / S_ref.
Units: Re, M dimensionless; temperatures K; drag N; areas m^2; dynamic pressure Pa.

References: Raymer, "Aircraft Design: A Conceptual Approach" (5th ed.), Sec. 12.5; the
equation numbers cited below follow the project plan and should be checked against the book.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from sonicrc.aero.types import DragBreakdown
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.core.constants import GAMMA, MU_REF, S_SUTHERLAND, T0, T_REF_SUTHERLAND
from sonicrc.geometry.aircraft import Aircraft
from sonicrc.geometry.body import Body
from sonicrc.geometry.wing import Wing

MIN_FF_MACH: float = 0.3  # lower Mach used in the wing form-factor Mach term (M^0.18 -> 0 at M=0)
ECKERT_RECOVERY: float = 0.85  # laminar recovery factor sqrt(Pr) (Pr ~ 0.72)
BASE_CP: float = -0.29  # base pressure coefficient, jet-filled base (Hoerner) [-]
EXCRESCENCE_FRAC: float = 0.05  # default excrescence drag as fraction of friction [-]


def _sutherland_mu(t_static: float) -> float:
    """Dynamic viscosity of air at ``t_static`` [K] via Sutherland's law [Pa s]."""
    return (
        MU_REF
        * (t_static / T_REF_SUTHERLAND) ** 1.5
        * (T_REF_SUTHERLAND + S_SUTHERLAND)
        / (t_static + S_SUTHERLAND)
    )


def cf_turbulent(re: float, mach: float = 0.0) -> float:
    """Turbulent flat-plate skin friction C_f [-] (Raymer Eq. 12.27, compressibility-corrected)."""
    if re <= 1.0:
        raise ValueError("Reynolds number must exceed 1")
    return 0.455 / (math.log10(re) ** 2.58 * (1.0 + 0.144 * mach**2) ** 0.65)


def cf_laminar(re: float, mach: float = 0.0, t_static: float = T0) -> float:
    """Laminar (Blasius) flat-plate C_f [-] with Eckert reference-temperature correction.

    C_f = 1.328 sqrt(C*) / sqrt(Re), where C* = (rho* mu*)/(rho_e mu_e) is the Chapman-Rubesin
    factor at the Eckert reference temperature,
    T*/T_e = 1 + 0.032 M^2 + 0.58 (T_w/T_e - 1),
    with adiabatic wall T_w/T_e = 1 + r (gamma-1)/2 M^2. Reduces to Blasius at M = 0.
    ``t_static`` is the free-stream static temperature [K] (Sutherland viscosity ratio).
    """
    if re <= 1.0:
        raise ValueError("Reynolds number must exceed 1")
    tw_ratio = 1.0 + ECKERT_RECOVERY * 0.5 * (GAMMA - 1.0) * mach**2
    t_star_ratio = 1.0 + 0.032 * mach**2 + 0.58 * (tw_ratio - 1.0)
    t_star = t_static * t_star_ratio
    c_star = (1.0 / t_star_ratio) * (_sutherland_mu(t_star) / _sutherland_mu(t_static))
    return 1.328 * math.sqrt(c_star) / math.sqrt(re)


def cf_mixed(
    re: float, mach: float = 0.0, x_transition_frac: float = 0.0, t_static: float = T0
) -> float:
    """Mixed laminar/turbulent C_f [-]: laminar for the leading fraction, turbulent aft.

    Area-weighted blend C_f = f Cf_lam + (1 - f) Cf_turb with f = ``x_transition_frac`` in
    [0, 1] (laminar fraction of chord). An approximation; f = 0 is fully turbulent.
    """
    if not 0.0 <= x_transition_frac <= 1.0:
        raise ValueError("x_transition_frac must lie in [0, 1]")
    f = x_transition_frac
    return f * cf_laminar(re, mach, t_static) + (1.0 - f) * cf_turbulent(re, mach)


def ff_body(fineness: float) -> float:
    """Body form factor FF = 1 + 60/f^3 + f/400 for fineness f = L/D [-] (Raymer Eq. 12.30)."""
    if fineness <= 0.0:
        raise ValueError("fineness must be positive")
    return 1.0 + 60.0 / fineness**3 + fineness / 400.0


def ff_wing(t_c: float, x_tmax: float, mach: float, sweep_deg: float) -> float:
    """Lifting-surface form factor [-] (Raymer Eq. 12.31).

    FF = [1 + 0.6/(x/c)_m (t/c) + 100 (t/c)^4] * [1.34 M^0.18 (cos Lambda_m)^0.28], with
    ``x_tmax`` = (x/c) of maximum thickness, ``sweep_deg`` = sweep of the max-thickness line.
    The Mach term uses max(M, MIN_FF_MACH) because M^0.18 vanishes at M = 0.
    """
    if x_tmax <= 0.0:
        raise ValueError("x_tmax must be positive")
    m_eff = max(mach, MIN_FF_MACH)
    thick = 1.0 + 0.6 / x_tmax * t_c + 100.0 * t_c**4
    mach_term = 1.34 * m_eff**0.18 * math.cos(math.radians(sweep_deg)) ** 0.28
    return thick * mach_term


def _max_thickness_sweep_deg(wing: Wing) -> float:
    """Sweep (deg) of the line of max-thickness (x/c = x_tmax) on a trapezoidal planform."""
    tan_le = math.tan(math.radians(wing.le_sweep_deg))
    tan_m = tan_le - 0.5 * (wing.root_chord - wing.tip_chord) / wing.semi_span
    return math.degrees(math.atan(tan_m))


def _wing_form_factor(wing: Wing, mach: float) -> float:
    t_c = 0.5 * (wing.t_c_root + wing.t_c_tip)
    return ff_wing(
        t_c,
        wing.airfoil.max_thickness_location,
        mach,
        _max_thickness_sweep_deg(wing),
    )


def _base_drag_N(aircraft: Aircraft, body: Body, cond: FlightCondition) -> float:
    """Base drag [N]: -Cp_base q (pi r_b^2 - A_jet), jet exit area removed from the base."""
    r_base = float(body.radius(body.length))
    a_base = math.pi * r_base**2 - aircraft.flow_through.exit_area
    return max(0.0, -BASE_CP * cond.q * a_base)


def parasite_drag(
    aircraft: Aircraft,
    cond: FlightCondition,
    interference: float = 1.0,
    excrescence_frac: float = EXCRESCENCE_FRAC,
    transition_frac: float = 0.0,
    misc_drag_area: Mapping[str, float] | None = None,
) -> DragBreakdown:
    """Zero-lift parasite drag by component [N] at flight condition ``cond``.

    Friction per component: Cf(Re_L, M) FF S_wet q * interference, with Re from the unit
    Reynolds number and reference length (body length, wing MAC). Adds excrescence as a
    fraction of total friction, base drag, and optional misc items given as D/q [m^2].
    """
    if interference <= 0.0 or excrescence_frac < 0.0:
        raise ValueError("interference must be positive and excrescence_frac non-negative")
    mach = cond.mach
    q = cond.q
    rey = cond.reynolds_per_m
    t_static = float(cond.atm.T)
    components: dict[str, float] = {}

    def friction(re_len: float, ff: float, s_wet: float) -> float:
        cf = cf_mixed(re_len, mach, transition_frac, t_static)
        return cf * ff * q * s_wet * interference

    body = aircraft.body
    body_re = rey * body.length
    components["body"] = friction(body_re, ff_body(body.fineness()), body.wetted_area())

    for wing in aircraft.wings:
        wing_re = rey * wing.mac()
        ff = _wing_form_factor(wing, mach)
        s_wet = wing.wetted_area(body)
        components[wing.name] = friction(wing_re, ff, s_wet)

    friction_total = sum(components.values())
    components["excrescence"] = excrescence_frac * friction_total
    components["base"] = _base_drag_N(aircraft, body, cond)
    for name, area in (misc_drag_area or {}).items():
        components[f"misc:{name}"] = area * q

    return DragBreakdown(components=components, q=q)
