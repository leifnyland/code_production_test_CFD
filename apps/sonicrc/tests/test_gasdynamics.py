"""Tests for core/gasdynamics.py against NACA Report 1135 (Ames gas dynamics tables)."""

from __future__ import annotations

import math

import pytest

from sonicrc.core.gasdynamics import (
    area_ratio,
    cone_max_half_angle,
    isentropic_p_ratio,
    isentropic_rho_ratio,
    isentropic_t_ratio,
    mach_from_area_ratio,
    normal_shock,
    oblique_shock_beta,
    oblique_shock_max_deflection,
    oblique_shock_post_mach,
    pitot_recovery,
    prandtl_meyer_mach,
    prandtl_meyer_nu,
    taylor_maccoll,
)


def test_isentropic_ratios_m2() -> None:
    """NACA 1135 isentropic table, M=2, gamma=1.4."""
    assert float(isentropic_t_ratio(2.0)) == pytest.approx(0.5556, abs=1e-4)
    assert float(isentropic_p_ratio(2.0)) == pytest.approx(0.1278, abs=1e-4)
    assert float(isentropic_rho_ratio(2.0)) == pytest.approx(0.2300, abs=1e-4)
    assert float(area_ratio(2.0)) == pytest.approx(1.6875, abs=1e-4)


def test_isentropic_ratios_vectorised() -> None:
    """Array input returns array of same shape."""
    m = [0.0, 1.0, 2.0]
    out = isentropic_t_ratio(m)
    assert out.shape == (3,)
    assert out[0] == pytest.approx(1.0)


def test_area_ratio_sonic_is_one() -> None:
    """A/A* = 1 at M = 1."""
    assert float(area_ratio(1.0)) == pytest.approx(1.0, abs=1e-12)


def test_mach_from_area_ratio_roundtrip() -> None:
    """Inverse A/A* recovers M=2 (supersonic) and M=0.5 (subsonic)."""
    assert mach_from_area_ratio(1.6875, supersonic=True) == pytest.approx(2.0, abs=1e-6)
    ar_sub = float(area_ratio(0.5))
    assert mach_from_area_ratio(ar_sub, supersonic=False) == pytest.approx(0.5, abs=1e-9)


def test_mach_from_area_ratio_rejects_below_one() -> None:
    """Area ratio below unity is unphysical."""
    with pytest.raises(ValueError):
        mach_from_area_ratio(0.9, supersonic=True)


def test_normal_shock_m2() -> None:
    """NACA 1135 normal shock, M1=2."""
    ns = normal_shock(2.0)
    assert ns.mach2 == pytest.approx(0.5774, abs=1e-4)
    assert ns.p2_p1 == pytest.approx(4.5, abs=1e-9)
    assert ns.t2_t1 == pytest.approx(1.6875, abs=1e-4)
    assert ns.rho2_rho1 == pytest.approx(2.6667, abs=1e-4)
    assert ns.p02_p01 == pytest.approx(0.7209, abs=1e-4)


def test_normal_shock_sonic_is_identity() -> None:
    """No shock at M1=1."""
    ns = normal_shock(1.0)
    assert ns.mach2 == pytest.approx(1.0, abs=1e-12)
    assert ns.p2_p1 == pytest.approx(1.0, abs=1e-12)
    assert ns.p02_p01 == pytest.approx(1.0, abs=1e-12)


def test_normal_shock_rejects_subsonic() -> None:
    """Normal shock requires supersonic upstream flow."""
    with pytest.raises(ValueError):
        normal_shock(0.8)


def test_oblique_shock_weak_m2_theta10() -> None:
    """NACA 1135 oblique shock, M1=2, theta=10 deg, weak: beta=39.31 deg."""
    beta = oblique_shock_beta(2.0, math.radians(10.0), weak=True)
    assert math.degrees(beta) == pytest.approx(39.31, abs=0.02)


def test_oblique_shock_post_mach_m2_theta10() -> None:
    """Post-shock Mach for M1=2, theta=10 deg, weak shock (NACA 1135: 1.6405)."""
    theta = math.radians(10.0)
    beta = oblique_shock_beta(2.0, theta, weak=True)
    assert oblique_shock_post_mach(2.0, theta, beta) == pytest.approx(1.6405, abs=2e-3)


def test_oblique_shock_max_deflection_m2() -> None:
    """Max attached-shock deflection at M=2 is 22.97 deg (NACA 1135)."""
    assert math.degrees(oblique_shock_max_deflection(2.0)) == pytest.approx(22.97, abs=0.02)


def test_oblique_shock_strong_branch_larger_than_weak() -> None:
    """Strong-shock beta exceeds weak-shock beta for the same deflection."""
    theta = math.radians(10.0)
    weak = oblique_shock_beta(2.0, theta, weak=True)
    strong = oblique_shock_beta(2.0, theta, weak=False)
    assert strong > weak


def test_oblique_shock_detached_raises() -> None:
    """Deflection beyond max is rejected (detached shock)."""
    with pytest.raises(ValueError):
        oblique_shock_beta(2.0, math.radians(30.0))


def test_prandtl_meyer_m2() -> None:
    """Prandtl-Meyer nu(2) = 26.38 deg (NACA 1135)."""
    assert math.degrees(prandtl_meyer_nu(2.0)) == pytest.approx(26.38, abs=0.01)


def test_prandtl_meyer_inverse_roundtrip() -> None:
    """nu^-1(nu(M)) = M."""
    nu = prandtl_meyer_nu(2.0)
    assert prandtl_meyer_mach(nu) == pytest.approx(2.0, abs=1e-9)


def test_prandtl_meyer_rejects_subsonic() -> None:
    """Prandtl-Meyer undefined below M=1."""
    with pytest.raises(ValueError):
        prandtl_meyer_nu(0.9)


def test_taylor_maccoll_cone10_m2() -> None:
    """10 deg half-angle cone at M=2: shock ~31.2 deg, surface Cp ~0.105 (NACA 1135)."""
    cone = taylor_maccoll(2.0, math.radians(10.0))
    assert math.degrees(cone.shock_angle) == pytest.approx(31.2, abs=0.2)
    assert cone.surface_cp == pytest.approx(0.105, abs=0.005)
    assert 1.0 < cone.surface_mach < 2.0


def test_taylor_maccoll_rejects_detached_cone() -> None:
    """Cone half-angle above the max attached cone angle is rejected."""
    with pytest.raises(ValueError):
        taylor_maccoll(2.0, math.radians(45.0))
    taylor_maccoll(2.0, math.radians(30.0))  # attached for a cone (wedge max is 23 deg)


def test_cone_max_half_angle() -> None:
    """Max attached cone angle: ~40.7 deg at M2 (NACA 1135), far above the wedge limit."""
    assert math.degrees(cone_max_half_angle(2.0)) == pytest.approx(40.7, abs=0.3)
    assert cone_max_half_angle(1.3) > oblique_shock_max_deflection(1.3)
    assert cone_max_half_angle(1.2) < cone_max_half_angle(1.4) < cone_max_half_angle(3.0)
    taylor_maccoll(1.3, math.radians(20.0))
    with pytest.raises(ValueError):
        cone_max_half_angle(1.0)


def test_taylor_maccoll_speed() -> None:
    import time

    taylor_maccoll(2.0, math.radians(10.0))
    t0 = time.perf_counter()
    for _ in range(5):
        taylor_maccoll(2.0, math.radians(12.0))
    assert (time.perf_counter() - t0) / 5 < 0.05


def test_pitot_recovery() -> None:
    """Pitot recovery is 1 subsonic and the normal-shock p02/p01 supersonic."""
    assert pitot_recovery(0.5) == 1.0
    assert pitot_recovery(1.0) == 1.0
    assert pitot_recovery(2.0) == pytest.approx(0.7209, abs=1e-4)
