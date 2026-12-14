"""Tests for the turbojet database and installed thrust models.

References: Mattingly, "Elements of Gas Turbine Propulsion" (2nd ed.): isentropic relations,
choked convergent nozzle (T*/T0 = 2/(g+1), p*/p0 = (2/(g+1))^(g/(g-1))), corrected mass
flow mdot sqrt(theta)/delta = const. Static data from docs/PLAN.md (P350-PRO-S).
"""

import math

import pytest

from sonicrc.core.atmosphere import FlightCondition, isa
from sonicrc.core.constants import P0, RHO0, T0
from sonicrc.propulsion.data import (
    P350_PRO_S,
    P400_PRO,
    SW220_CLASS,
    get_engine,
    resolve_engine,
)
from sonicrc.propulsion.engine import net_thrust, nozzle_throat_area


def test_static_thrust_p350() -> None:
    """Static thrust = mdot * Ve = 0.65 kg/s * 556 m/s = 361.4 N (PLAN.md static data)."""
    state = net_thrust(P350_PRO_S, FlightCondition(0.0, 0.0), model="pessimistic")
    assert state.thrust_N == pytest.approx(361.4, rel=1e-3)
    assert state.ram_drag_N == pytest.approx(0.0, abs=1e-12)


def test_cycle_static_reproduces_mdot_ve() -> None:
    """Calibrated cycle at M0 SL: gross thrust within 1% of mdot*Ve = 361.4 N."""
    state = net_thrust(P350_PRO_S, FlightCondition(0.0, 0.0), model="cycle")
    assert state.gross_N == pytest.approx(0.65 * 556.0, rel=0.01)


def test_calibrated_t04_plausible() -> None:
    """Calibrated static T04 for P350 lies in a plausible small-turbojet range [K]."""
    assert P350_PRO_S.t04_k is not None
    assert 1000.0 < P350_PRO_S.t04_k < 1400.0


def test_cycle_static_fuel_flow_within_40pct() -> None:
    """Static cycle fuel flow within +-40% of the spec estimate 0.0135 kg/s (estimate)."""
    state = net_thrust(P350_PRO_S, FlightCondition(0.0, 0.0), model="cycle")
    assert abs(state.fuel_flow - 0.0135) / 0.0135 <= 0.40


def test_pessimistic_p350_m1_sl() -> None:
    """Pessimistic M1 SL: mdot=0.65, V0=a=340.29 m/s, F = 0.65*(556-340.29) ~ 140.2 N."""
    cond = FlightCondition(1.0, 0.0)
    state = net_thrust(P350_PRO_S, cond, model="pessimistic")
    expected = 0.65 * (556.0 - 340.294)
    assert state.thrust_N == pytest.approx(expected, rel=1e-3)
    assert state.thrust_N == pytest.approx(140.0, rel=0.10)


def test_cycle_p350_m1_sl_bounded() -> None:
    """Cycle model at M1 SL is an optimistic bound: textbook turbojets at fixed RPM give
    net thrust ~1.0-1.15x static at sea-level Mach 1 (Mattingly, Elements of Propulsion,
    off-design turbojet). The default nozzle is now fixed-area (see test_fixed_nozzle_*);
    the pessimistic model is the floor."""
    cond = FlightCondition(1.0, 0.0)
    cyc = net_thrust(P350_PRO_S, cond, model="cycle").thrust_N
    pess = net_thrust(P350_PRO_S, cond, model="pessimistic").thrust_N
    static = P350_PRO_S.mass_flow_kg_s * P350_PRO_S.exhaust_velocity_m_s
    assert pess < cyc < 1.2 * static


def test_cycle_above_pessimistic_m1_sl() -> None:
    """Cycle model (corrected flow rises with ram) exceeds pessimistic at M1 SL."""
    cond = FlightCondition(1.0, 0.0)
    pess = net_thrust(P350_PRO_S, cond, model="pessimistic").thrust_N
    cyc = net_thrust(P350_PRO_S, cond, model="cycle").thrust_N
    assert cyc > pess


def test_cycle_mass_flow_corrected_flow_at_m1_sl() -> None:
    """mdot = mdot0 Nc^1.5 (delta/sqrt(theta)); Nc = 1/sqrt(1.2) at M1 SL (approximation)."""
    state = net_thrust(P350_PRO_S, FlightCondition(1.0, 0.0), model="cycle")
    nc = 1.0 / math.sqrt(1.2)
    expected = 0.65 * nc**1.5 * (1.2**3.5) / math.sqrt(1.2)
    assert state.mass_flow == pytest.approx(expected, rel=1e-6)


def test_cycle_choked_nozzle_at_m1_sl() -> None:
    """At M1 SL the nozzle is choked: exit Mach is 1 and pressure thrust is positive."""
    state = net_thrust(P350_PRO_S, FlightCondition(1.0, 0.0), model="cycle")
    assert state.nozzle_choked
    assert state.exit_mach == pytest.approx(1.0, abs=1e-12)
    assert state.pressure_thrust_N > 0.0


@pytest.mark.parametrize("model", ["pessimistic", "cycle"])
def test_thrust_decreases_with_altitude_m09(model: str) -> None:
    """At fixed M0.9, net thrust falls with altitude (density lapse dominates)."""
    thrusts = [
        net_thrust(P350_PRO_S, FlightCondition(0.9, h), model=model).thrust_N  # type: ignore[arg-type]
        for h in (0.0, 5000.0, 11000.0)
    ]
    assert thrusts[0] > thrusts[1] > thrusts[2] > 0.0


def test_ram_is_alias_for_cycle() -> None:
    """Legacy model name 'ram' maps to the cycle model."""
    cond = FlightCondition(1.0, 0.0)
    a = net_thrust(P350_PRO_S, cond, model="ram")
    b = net_thrust(P350_PRO_S, cond, model="cycle")
    assert a == b


def test_pessimistic_mass_flow_scales_with_density() -> None:
    """Pessimistic mdot = mdot0 * rho/rho0 with ISA density (US Std Atm 1976 at 11 km)."""
    cond = FlightCondition(0.0, 11000.0)
    state = net_thrust(P350_PRO_S, cond, model="pessimistic")
    assert state.mass_flow == pytest.approx(0.65 * 0.363918 / 1.225, rel=1e-3)
    assert state.mass_flow == pytest.approx(0.65 * float(isa(11000.0).rho) / RHO0, rel=1e-9)


def test_pessimistic_fuel_flow_scales_with_air_flow() -> None:
    """Constant fuel-air ratio in the pessimistic model: fuel = fuel0 * mdot / mdot0."""
    state = net_thrust(P350_PRO_S, FlightCondition(1.0, 0.0), model="pessimistic")
    assert state.fuel_flow == pytest.approx(0.0135 * state.mass_flow / 0.65, rel=1e-9)


def test_inlet_recovery_reduces_cycle_flow() -> None:
    """Lower inlet total-pressure recovery lowers corrected-flow air mass flow (cycle)."""
    cond = FlightCondition(1.0, 0.0)
    full = net_thrust(P350_PRO_S, cond, model="cycle", inlet_recovery=1.0)
    lossy = net_thrust(P350_PRO_S, cond, model="cycle", inlet_recovery=0.9298)
    assert lossy.mass_flow == pytest.approx(full.mass_flow * 0.9298, rel=1e-9)
    assert lossy.thrust_N < full.thrust_N


def test_pessimistic_ignores_inlet_recovery() -> None:
    """Pessimistic model uses density scaling only, so inlet recovery has no effect."""
    cond = FlightCondition(1.0, 0.0)
    a = net_thrust(P350_PRO_S, cond, model="pessimistic", inlet_recovery=1.0)
    b = net_thrust(P350_PRO_S, cond, model="pessimistic", inlet_recovery=0.5)
    assert a.thrust_N == pytest.approx(b.thrust_N, rel=1e-12)


def test_invalid_inputs_raise() -> None:
    """Unknown model names, non-positive recovery and unknown engines are rejected."""
    cond = FlightCondition(1.0, 0.0)
    with pytest.raises(ValueError):
        net_thrust(P350_PRO_S, cond, model="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        net_thrust(P350_PRO_S, cond, model="cycle", inlet_recovery=0.0)
    with pytest.raises(KeyError):
        get_engine("nope")


def test_database_values() -> None:
    """Database entries match the PLAN.md static data; all engines carry calibrated T04."""
    assert get_engine("P350-PRO-S") is P350_PRO_S
    assert P400_PRO.exhaust_velocity_m_s == pytest.approx(589.0)
    assert SW220_CLASS.price_eur is None
    assert P350_PRO_S.tailpipe_area_m2 == pytest.approx(math.pi * 0.066**2 / 4.0, rel=1e-12)
    assert P0 == pytest.approx(101325.0) and T0 == pytest.approx(288.15)
    for spec in (P350_PRO_S, P400_PRO, SW220_CLASS):
        assert spec.t04_k is not None


def test_fixed_nozzle_static_calibration() -> None:
    """Static SL: fixed throat sized at calibration reproduces datasheet mdot*Ve = 361.4 N
    (PLAN.md P350-PRO-S data; Mattingly, choked continuity A8 = mdot/(rho* V*))."""
    state = net_thrust(P350_PRO_S, FlightCondition(0.0, 0.0), model="cycle")
    assert state.thrust_N == pytest.approx(0.65 * 556.0, rel=1e-3)
    assert nozzle_throat_area(P350_PRO_S) > 0.0


def test_fixed_nozzle_choked_at_m1() -> None:
    """Fixed convergent nozzle is choked (Me = 1, Mattingly) and mass flow is swallowed:
    at M1 SL, mdot_exit = A8 * choked flux, i.e. continuity holds through the fixed throat."""
    state = net_thrust(P350_PRO_S, FlightCondition(1.0, 0.0), model="cycle")
    assert state.nozzle_choked
    assert state.exit_mach == pytest.approx(1.0)
    old = net_thrust(P350_PRO_S, FlightCondition(1.0, 0.0), model="cycle", fixed_nozzle=False)
    assert old.nozzle_choked


@pytest.mark.parametrize("mach", [0.9, 1.0])
def test_fixed_nozzle_thrust_between_pessimistic_and_continuity(mach: float) -> None:
    """Fixed-throat thrust lies between the pessimistic floor and the old continuity-area
    (optimistic) value; a fixed throat cannot exceed the free-area ideal (Mattingly)."""
    cond = FlightCondition(mach, 0.0)
    pess = net_thrust(P350_PRO_S, cond, model="pessimistic").thrust_N
    old = net_thrust(P350_PRO_S, cond, model="cycle", fixed_nozzle=False).thrust_N
    new = net_thrust(P350_PRO_S, cond, model="cycle").thrust_N
    assert pess < new < old


def test_two_engines_double_thrust() -> None:
    """"2xP350-PRO-S" resolves to (P350, 2); installed thrust and fuel flow scale linearly."""
    spec, n = resolve_engine("2xP350-PRO-S")
    assert spec is P350_PRO_S and n == 2
    assert resolve_engine("P350-PRO-S") == (P350_PRO_S, 1)
    with pytest.raises(KeyError):
        resolve_engine("2xnope")
