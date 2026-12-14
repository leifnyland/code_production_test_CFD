"""Matching, drag and installed-thrust tests."""

import math

import pytest
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.core.gasdynamics import normal_shock, pitot_recovery
from sonicrc.propulsion.data import resolve_engine
from sonicrc.propulsion.engine import net_thrust

from inletlab.diffuser import Diffuser
from inletlab.drag import (
    additive_drag,
    cowl_friction_drag,
    cowl_pressure_drag,
    lip_suction,
)
from inletlab.matching import (
    EntryConditions,
    installed_thrust,
    match,
    size_capture_area,
)

ENG = "P350-PRO-S"
SPEC = resolve_engine(ENG)[0]
AC = size_capture_area(SPEC, FlightCondition(1.0, 0.0))


def test_additive_zero_at_mfr_one_undisturbed() -> None:
    c = FlightCondition(1.5, 0.0)
    mdot = float(c.atm.rho) * c.V * AC
    assert additive_drag(c, AC, mdot, c.p0, 1.5) == pytest.approx(0.0, abs=1e-6)


def test_additive_zero_for_normal_shock_at_lip() -> None:
    # Momentum is conserved across a normal shock: shock-on-lip pitot has zero additive drag.
    c = FlightCondition(1.3, 0.0)
    mdot = float(c.atm.rho) * c.V * AC
    d = additive_drag(c, AC, mdot, pitot_recovery(1.3) * c.p0, normal_shock(1.3).mach2)
    assert d == pytest.approx(0.0, abs=1e-3 * mdot * c.V)


def test_additive_subsonic_incompressible_analytic() -> None:
    # Low Mach: D = 0.5 rho V0^2 A_c (1 - phi)^2, phi = A0/A_c (Bernoulli + momentum).
    c = FlightCondition(0.03, 0.0)
    rho, v0 = float(c.atm.rho), c.V
    for phi in (0.5, 0.8, 1.5):
        mdot = rho * v0 * phi * AC
        # capture Mach from continuity: V_c = V0 phi
        d = additive_drag(c, AC, mdot, c.p0, 0.03 * phi)
        assert d == pytest.approx(0.5 * rho * v0**2 * AC * (1 - phi) ** 2, rel=0.02)


def test_cowl_terms() -> None:
    sub, sup = FlightCondition(0.8, 0.0), FlightCondition(1.5, 0.0)
    assert cowl_pressure_drag(sub, 0.01, 0.14) == 0.0
    assert cowl_pressure_drag(sup, 0.01, 0.14) == pytest.approx(
        sup.q * 2 * math.sin(0.14) ** 2 * 0.01
    )
    # Flat-plate cf ~ 0.003-0.005 at Re ~ 1e6-1e7.
    cf = cowl_friction_drag(sub, 0.05, 0.3) / (sub.q * 0.05)
    assert 0.002 < cf < 0.006
    assert lip_suction(10.0, 0.7) == pytest.approx(7.0)
    assert lip_suction(-5.0, 0.7) == 0.0


def test_sized_capture_is_critical_at_m1() -> None:
    r = installed_thrust(ENG, FlightCondition(1.0, 0.0), AC)
    p = r.point
    assert p.mode in ("critical", "subcritical")
    assert 0.9 < p.mfr <= 1.0 + 1e-9
    assert p.recovery == pytest.approx(0.977, abs=0.02)
    assert r.installed_N == pytest.approx(r.net_thrust_N - r.drag.total_N)
    assert r.installed_N < r.net_thrust_N


def test_engine_demand_equals_supply_when_subcritical() -> None:
    c = FlightCondition(1.2, 0.0)
    p = installed_thrust(ENG, c, 1.3 * AC).point
    assert p.mode in ("subcritical", "buzz")
    assert p.engine.mass_flow == pytest.approx(p.mass_flow, rel=1e-6)
    assert p.mfr < 1.0
    ref = net_thrust(SPEC, c, model="cycle", inlet_recovery=p.recovery)
    assert p.engine.thrust_N == pytest.approx(ref.thrust_N)


def test_undersized_inlet_goes_supercritical_and_loses_recovery() -> None:
    c = FlightCondition(0.9, 0.0)
    big = installed_thrust(ENG, c, AC).point
    small = installed_thrust(ENG, c, 0.75 * AC).point
    assert small.mode in ("supercritical", "starved")
    assert small.recovery < big.recovery
    assert small.shock_mach > 1.0
    assert small.shock_x is not None


def test_buzz_flag_for_oversized_supersonic_inlet() -> None:
    p = installed_thrust(ENG, FlightCondition(1.2, 0.0), 3.0 * AC).point
    assert p.mode == "buzz"
    assert p.buzz_margin < 0.0


def test_throat_must_fit_capture() -> None:
    c = FlightCondition(0.9, 0.0)
    with pytest.raises(ValueError):
        match(SPEC, c, AC, Diffuser.conical(2 * AC))


def test_external_inputs_are_plain_numbers() -> None:
    c = FlightCondition(1.2, 0.0)
    ideal = EntryConditions(recovery=0.999, mfr_max=1.0, mach_entry=0.8)
    p = installed_thrust(ENG, c, 1.2 * AC, external=ideal).point
    assert p.recovery < 0.999  # diffuser loss on top of the external recovery
    assert p.recovery > installed_thrust(ENG, c, 1.2 * AC).point.recovery


@pytest.mark.slow
def test_installed_thrust_peaks_near_sized_diameter() -> None:
    c = FlightCondition(1.0, 0.0)
    d0 = 2 * math.sqrt(AC / math.pi)
    vals = {
        k: installed_thrust(ENG, c, math.pi / 4 * (k * d0) ** 2).installed_N
        for k in (0.85, 1.0, 1.15)
    }
    assert vals[1.0] > vals[0.85]
    assert vals[1.0] > vals[1.15]


def test_lip_suction_fraction_limits() -> None:
    """Seddon & Goldsmith ch. 4: round lip recovers additive drag at static; sharp lip little;
    suction fades out by M 1.1 (detached shock)."""
    from inletlab.drag import lip_suction_fraction

    assert lip_suction_fraction(0.0, 0.1) == 0.0
    assert lip_suction_fraction(0.2, 0.1) > 0.99
    assert lip_suction_fraction(0.005, 0.1) < lip_suction_fraction(0.03, 0.1)
    assert lip_suction_fraction(0.03, 1.1) == 0.0
    assert lip_suction_fraction(0.03, 0.5) == lip_suction_fraction(0.03, 0.9)


def test_static_round_lip_recovers_additive_and_mfr1_is_zero() -> None:
    """Round lip: static installed thrust -> net thrust; MFR = 1 additive and suction vanish."""
    c = FlightCondition(0.05, 0.0)
    rnd = installed_thrust(ENG, c, AC, lip_bluntness=0.5)
    assert rnd.drag.additive_N > 0.0
    assert rnd.installed_N == pytest.approx(rnd.net_thrust_N, rel=1e-3)
    sharp = installed_thrust(ENG, c, AC, lip_bluntness=0.0)
    assert sharp.installed_N < rnd.installed_N
    m1 = installed_thrust(ENG, FlightCondition(1.0, 0.0), AC)
    assert abs(m1.drag.additive_N) < 0.02 * m1.net_thrust_N
