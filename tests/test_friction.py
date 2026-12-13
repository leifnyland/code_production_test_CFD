"""Tests for skin friction, form factors, parasite build-up and DragBreakdown.

References: Raymer, "Aircraft Design: A Conceptual Approach" (5th ed.) Sec. 12.5 (Cf, FF);
Blasius (1908) laminar flat-plate C_f = 1.328/sqrt(Re); Prandtl-Schlichting turbulent law.
"""

import math
from pathlib import Path

import pytest

from sonicrc.aero.friction import (
    BASE_CP,
    cf_laminar,
    cf_mixed,
    cf_turbulent,
    ff_body,
    ff_wing,
    parasite_drag,
)
from sonicrc.aero.types import DragBreakdown
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.geometry.aircraft import load_aircraft

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "baseline.toml"


def test_turbulent_cf_matches_formula_at_re_1e7() -> None:
    """Raymer turbulent law at Re=1e7, M=0: 0.455/(log10 Re)^2.58 ~= 0.00300 (plan: ~0.00296)."""
    expected = 0.455 / (7.0**2.58)
    assert cf_turbulent(1e7, 0.0) == pytest.approx(expected, rel=1e-12)
    assert cf_turbulent(1e7, 0.0) == pytest.approx(0.00296, rel=0.02)


def test_turbulent_cf_decreases_with_mach() -> None:
    """Compressibility correction (1+0.144 M^2)^-0.65 lowers C_f with Mach (Raymer)."""
    assert cf_turbulent(1e7, 0.0) > cf_turbulent(1e7, 0.5) > cf_turbulent(1e7, 1.0)


def test_laminar_cf_is_blasius_at_zero_mach() -> None:
    """Blasius C_f = 1.328/sqrt(Re) recovered exactly at M=0 (no reference-temperature shift)."""
    assert cf_laminar(1e6, 0.0) == pytest.approx(1.328e-3, rel=1e-9)
    assert cf_laminar(4e5, 0.0) == pytest.approx(1.328 / math.sqrt(4e5), rel=1e-9)


def test_mixed_cf_endpoints() -> None:
    """Fully turbulent (f=0) and fully laminar (f=1) limits of the transition blend."""
    re, m = 3e6, 0.7
    assert cf_mixed(re, m, 0.0) == pytest.approx(cf_turbulent(re, m), rel=1e-12)
    assert cf_mixed(re, m, 1.0) == pytest.approx(cf_laminar(re, m), rel=1e-12)
    assert cf_mixed(re, m, 0.3) < cf_turbulent(re, m)


def test_body_form_factor_f16() -> None:
    """Raymer Eq. 12.30: FF = 1 + 60/f^3 + f/400 at f=16 gives 1.0547 (~1.05)."""
    assert ff_body(16.0) == pytest.approx(1.0 + 60.0 / 4096.0 + 0.04, rel=1e-12)
    assert ff_body(16.0) == pytest.approx(1.05, rel=0.01)


def test_wing_form_factor_hand_value() -> None:
    """Raymer Eq. 12.31 at t/c=0.045, x/c=0.5, sweep 42 deg, M=0.95 by hand: ~1.289."""
    thick = 1.0 + 0.6 / 0.5 * 0.045 + 100.0 * 0.045**4
    mach_term = 1.34 * 0.95**0.18 * math.cos(math.radians(42.0)) ** 0.28
    assert ff_wing(0.045, 0.5, 0.95, 42.0) == pytest.approx(thick * mach_term, rel=1e-12)
    assert ff_wing(0.045, 0.5, 0.95, 42.0) == pytest.approx(1.289, rel=0.01)


def test_drag_breakdown_consistency() -> None:
    """D/q and C_D are consistent with total drag and q; C_D uses the stated reference area."""
    bd = DragBreakdown(components={"a": 30.0, "b": 70.0}, q=1000.0)
    assert bd.total_N == pytest.approx(100.0)
    assert bd.d_over_q == pytest.approx(0.1)
    assert bd.to_cd(0.5) == pytest.approx(0.2)


def test_baseline_parasite_drag_at_m095_sea_level() -> None:
    """Baseline parasite drag at M=0.95 SL lies in the plan range 120-350 N."""
    ac = load_aircraft(BASELINE)
    bd = parasite_drag(ac, FlightCondition(mach=0.95, altitude_m=0.0))
    assert 120.0 <= bd.total_N <= 350.0
    assert set(bd.components) >= {"body", "wing", "fin", "excrescence", "base"}


def test_base_drag_is_base_pressure_times_net_area() -> None:
    """Base drag = -Cp_base q (pi r_b^2 - A_jet exit), with the jet exit removed from the base."""
    ac = load_aircraft(BASELINE)
    cond = FlightCondition(mach=1.0, altitude_m=0.0)
    bd = parasite_drag(ac, cond)
    r_b = float(ac.body.radius(ac.body.length))
    a_net = math.pi * r_b**2 - ac.flow_through.exit_area
    assert bd.components["base"] == pytest.approx(-BASE_CP * cond.q * a_net, rel=1e-9)


def test_parasite_drag_increases_subsonically() -> None:
    """Parasite drag rises with Mach in the subsonic range (q dominates Cf reduction)."""
    ac = load_aircraft(BASELINE)
    d_low = parasite_drag(ac, FlightCondition(mach=0.6, altitude_m=0.0)).total_N
    d_high = parasite_drag(ac, FlightCondition(mach=0.95, altitude_m=0.0)).total_N
    assert d_high > d_low
