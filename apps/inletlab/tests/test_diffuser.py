"""Diffuser geometry, loss model and terminal-shock position tests."""

import math

import pytest
from sonicrc.core.gasdynamics import area_ratio, mach_from_area_ratio

from inletlab.diffuser import (
    Diffuser,
    critical_back_pressure,
    diffuser_recovery,
    expansion_loss_coefficient,
    face_state_with_shock,
    friction_loss_coefficient,
    shock_mach_from_back_pressure,
    shock_mach_max,
    shock_position,
    shock_position_cfd,
    shock_position_from_back_pressure,
)

P0, T0 = 101325.0 * 1.5, 300.0


def duct(ar: float = 2.0) -> Diffuser:
    return Diffuser.conical(1.0e-3, ar)


def test_geometry_endpoints_and_inverse() -> None:
    d = duct(2.0)
    assert d.area(0.0) == pytest.approx(d.throat_area)
    assert d.area(d.length) == pytest.approx(d.face_area)
    x = 0.37 * d.length
    assert d.x_of_area(float(d.area(x))) == pytest.approx(x)
    # 7 deg half-angle: dr/dx = tan 7 deg
    r0 = math.sqrt(d.throat_area / math.pi)
    r1 = math.sqrt(d.face_area / math.pi)
    assert (r1 - r0) / d.length == pytest.approx(math.tan(math.radians(7.0)))


def test_friction_constant_duct_analytic() -> None:
    # Darcy: dp0/q = 4 cf L / D for a constant-area duct (Schlichting; Fanno limit).
    a, length = 2.0e-3, 0.3
    d = Diffuser(a, a, length)
    dia = math.sqrt(4 * a / math.pi)
    assert friction_loss_coefficient(d, cf=0.004) == pytest.approx(4 * 0.004 * length / dia)
    assert expansion_loss_coefficient(d) == 0.0


def test_expansion_borda_carnot() -> None:
    d = duct(2.0)
    assert expansion_loss_coefficient(d, ke=1.0) == pytest.approx(0.25)  # (1 - 1/2)^2


def test_recovery_limits() -> None:
    d = duct(2.0)
    assert diffuser_recovery(d, 0.0) == 1.0
    assert 0.8 < diffuser_recovery(d, 1.0) < 1.0
    assert diffuser_recovery(d, 0.5) > diffuser_recovery(d, 1.0)


def test_shock_position_area_ratio() -> None:
    # Anderson Table A.1: A/A* = 1.1762 at M = 1.5.
    d = duct(2.0)
    a_s = d.throat_area * float(area_ratio(1.5))
    assert a_s / d.throat_area == pytest.approx(1.1762, abs=1e-4)
    assert float(d.area(shock_position(d, 1.5))) == pytest.approx(a_s)
    assert shock_position(d, 1.0) == 0.0
    assert shock_position(d, shock_mach_max(d)) == pytest.approx(d.length)


def test_face_state_p0_loss_normal_shock() -> None:
    # Normal shock M = 1.5: p02/p01 = 0.9298 (NACA 1135).
    _, p0f, mf = face_state_with_shock(duct(2.0), P0, 1.5)
    assert p0f / P0 == pytest.approx(0.9298, abs=1e-4)
    assert 0.0 < mf < 1.0


def test_back_pressure_round_trip_and_monotone() -> None:
    d = duct(2.0)
    ps = [face_state_with_shock(d, P0, m)[0] for m in (1.2, 1.5, 1.9)]
    assert ps[0] > ps[1] > ps[2]  # higher back pressure pushes the shock upstream
    assert shock_mach_from_back_pressure(d, P0, ps[1]) == pytest.approx(1.5, abs=1e-6)
    x = shock_position_from_back_pressure(d, P0, ps[1])
    assert x == pytest.approx(shock_position(d, 1.5))


def test_back_pressure_critical_and_out_of_range() -> None:
    d = duct(2.0)
    pc = critical_back_pressure(d, P0)
    # Critical: isentropic subsonic exit, A/A* = 2.
    m_exit = mach_from_area_ratio(2.0, False)
    assert pc / P0 == pytest.approx((1 + 0.2 * m_exit**2) ** -3.5, rel=1e-9)
    assert shock_mach_from_back_pressure(d, P0, pc) == pytest.approx(1.0)
    assert shock_mach_from_back_pressure(d, P0, 1.01 * pc) is None
    p_face = face_state_with_shock(d, P0, shock_mach_max(d))[0]
    assert shock_mach_from_back_pressure(d, P0, 0.99 * p_face) is None


@pytest.mark.slow
def test_shock_position_matches_quasi1d() -> None:
    d = duct(2.0)
    p_b = face_state_with_shock(d, P0, 1.6)[0]
    x_cfd, _ = shock_position_cfd(d, P0, T0, p_b, n=200)
    x_an = shock_position(d, 1.6)
    assert abs(x_cfd - x_an) < 0.03 * d.length
