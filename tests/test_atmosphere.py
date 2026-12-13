"""Tests for the ISA 1976 atmosphere, flight condition and unit helpers.

References: U.S. Standard Atmosphere 1976 (NOAA-S/T 76-1562) table values, and
isentropic/dynamic-pressure identities for q and total conditions.
"""

import numpy as np
import pytest

from sonicrc.core import units
from sonicrc.core.atmosphere import FlightCondition, isa
from sonicrc.core.constants import GAMMA, MASS_LIMIT_KG, P0, RHO0, T0


def test_sea_level_state() -> None:
    """ISA sea level: T=288.15 K, p=101325 Pa, rho=1.225 kg/m^3 (US Std Atm 1976)."""
    atm = isa(0.0)
    assert atm.T == pytest.approx(288.15, rel=1e-9)
    assert atm.p == pytest.approx(101325.0, rel=1e-9)
    assert atm.rho == pytest.approx(1.225, rel=1e-3)
    assert atm.rho == pytest.approx(RHO0, rel=1e-12)
    assert atm.a == pytest.approx(340.294, rel=1e-4)
    assert atm.mu == pytest.approx(1.7894e-5, rel=1e-3)


@pytest.mark.parametrize(
    ("h", "T", "p", "rho"),
    [
        (5000.0, 255.65, 54019.9, 0.736359),
        (11000.0, 216.650, 22632.1, 0.363918),
        (15000.0, 216.650, 12044.6, 0.193674),
    ],
)
def test_isa_matches_standard_table(h: float, T: float, p: float, rho: float) -> None:
    """Values from the U.S. Standard Atmosphere 1976 table at 5, 11 and 15 km."""
    atm = isa(h)
    assert atm.T == pytest.approx(T, rel=1e-4)
    assert atm.p == pytest.approx(p, rel=1e-3)
    assert atm.rho == pytest.approx(rho, rel=1e-3)


def test_isa_is_vectorised_and_consistent() -> None:
    """Array input returns arrays; nu = mu/rho; ideal gas law holds pointwise."""
    h = np.linspace(0.0, 20000.0, 201)
    atm = isa(h)
    assert isinstance(atm.p, np.ndarray)
    assert atm.p.shape == h.shape
    np.testing.assert_allclose(atm.p, atm.rho * 287.05287 * atm.T, rtol=1e-12)
    np.testing.assert_allclose(atm.nu, atm.mu / atm.rho, rtol=1e-12)
    assert np.all(np.diff(atm.p) < 0.0)


def test_isa_rejects_out_of_range_altitude() -> None:
    """ISA model is only defined for 0-20 km."""
    with pytest.raises(ValueError):
        isa(20001.0)
    with pytest.raises(ValueError):
        isa(-1.0)


def test_q_at_mach_one_sea_level() -> None:
    """q = 0.5 rho a^2 = (gamma/2) p at M=1, SL: 70.9 kPa within 0.1%."""
    cond = FlightCondition(mach=1.0, altitude_m=0.0)
    assert cond.q == pytest.approx(70.9e3, rel=1e-3)
    assert cond.q == pytest.approx(0.5 * GAMMA * P0, rel=1e-9)
    assert cond.V == pytest.approx(340.294, rel=1e-4)


def test_total_conditions_isentropic() -> None:
    """Isentropic T0 = T(1+0.2M^2), p0 = p(1+0.2M^2)^3.5; M=2 at SL gives p0/p = 7.824."""
    cond = FlightCondition(mach=2.0, altitude_m=0.0)
    assert cond.T0 == pytest.approx(T0 * 1.8, rel=1e-9)
    assert cond.p0 / P0 == pytest.approx(7.824, rel=1e-3)


def test_reynolds_per_metre() -> None:
    """Unit Reynolds number is rho V / mu at M=0.5, SL."""
    cond = FlightCondition(mach=0.5, altitude_m=0.0)
    assert cond.reynolds_per_m == pytest.approx(1.225 * 0.5 * 340.294 / 1.7894e-5, rel=1e-3)


def test_flight_condition_validates_inputs() -> None:
    """Negative Mach and out-of-range altitude are rejected."""
    with pytest.raises(ValueError):
        FlightCondition(mach=-0.1, altitude_m=0.0)
    with pytest.raises(ValueError):
        FlightCondition(mach=1.0, altitude_m=25000.0)


def test_unit_conversions() -> None:
    """Known-value and round-trip checks for unit helpers."""
    assert units.mm_to_m(2400.0) == pytest.approx(2.4)
    assert units.m_to_mm(0.136) == pytest.approx(136.0)
    assert units.deg_to_rad(180.0) == pytest.approx(np.pi)
    assert units.rad_to_deg(np.pi / 3) == pytest.approx(60.0)
    assert units.kg_min_to_kg_s(60.0) == pytest.approx(1.0)
    assert units.kg_s_to_kg_min(0.65) == pytest.approx(39.0)
    assert units.knots_to_m_s(1.0) == pytest.approx(0.514444, rel=1e-5)
    assert units.m_s_to_knots(units.knots_to_m_s(250.0)) == pytest.approx(250.0)
    assert units.ft_to_m(1000.0) == pytest.approx(304.8)
    assert units.m_to_ft(units.ft_to_m(33.3)) == pytest.approx(33.3)


def test_mass_limit_constant() -> None:
    """Design mass limit is 25 kg."""
    assert MASS_LIMIT_KG == 25.0
