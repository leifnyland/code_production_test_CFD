"""Tests for Mach-plane area distributions and supersonic wave drag."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from sonicrc.aero.wave_drag import (
    equivalent_sears_haack,
    harris_wave_drag,
    sears_haack_area,
    sears_haack_drag,
    wave_drag_area,
)
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.geometry.aircraft import Aircraft, FlowThrough, load_aircraft
from sonicrc.geometry.area import mach_plane_area
from sonicrc.geometry.body import Body
from sonicrc.geometry.wing import Wing

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"
NO_FT = FlowThrough(0.0, 0.0, 1.0, 0.0)


def _body_only(body: Body, ft: FlowThrough = NO_FT) -> Aircraft:
    return Aircraft(body, (), ft, "none", (), 1.0, 1.0)


def test_sears_haack_area_formula_and_drag() -> None:
    """Sears-Haack area integrates to V and gives D/q = 128 V^2/(pi L^4) (Sears 1947)."""
    x = np.linspace(0, 3.0, 4001)
    s = sears_haack_area(3.0, 0.02, x)
    assert np.trapezoid(s, x) == pytest.approx(0.02, rel=1e-6)
    assert sears_haack_drag(3.0, 0.02) == pytest.approx(128 * 0.02**2 / (np.pi * 3.0**4))


def test_fourier_drag_matches_sears_haack() -> None:
    """Numeric slender-body drag of the Sears-Haack body matches 128 V^2/(pi L^4) within 1%."""
    for length, vol in ((2.0, 0.01), (5.0, 0.3)):
        x = np.linspace(0, length, 201)
        d = wave_drag_area(x, sears_haack_area(length, vol, x))
        assert d == pytest.approx(sears_haack_drag(length, vol), rel=1e-2)


def test_von_karman_ogive_open_base() -> None:
    """Von Karman ogive (open base, cylinder continuation): D/q = 4 S_b^2/(pi L^2).

    Von Karman (1936); Ashley & Landahl.  Exercises the S(L) != 0 branch (within 1%).
    """
    r_b, length = 0.1, 2.0
    body = Body.von_karman(length, r_b)
    x = np.linspace(0, length, 401)
    expect = 4.0 * (np.pi * r_b**2) ** 2 / (np.pi * length**2)
    assert wave_drag_area(x, body.area(x)) == pytest.approx(expect, rel=1e-2)
    res = harris_wave_drag(_body_only(body), 1.0)
    assert res.d_over_q == pytest.approx(expect, rel=2e-2)


def test_wave_drag_area_validates_input() -> None:
    with pytest.raises(ValueError):
        wave_drag_area(np.array([0.0, 1.0, 1.0, 2.0]), np.zeros(4))


@pytest.mark.parametrize("mach", [1.0, 1.04, 1.3])
def test_harris_sears_haack_body(mach: float) -> None:
    """Axisymmetric slender body: Harris drag ~ Sears-Haack value (fineness 20 -> within 3%)."""
    body = Body.sears_haack(3.0, volume=0.01)
    res = harris_wave_drag(_body_only(body), mach)
    assert res.d_over_q == pytest.approx(sears_haack_drag(3.0, body.volume()), rel=3e-2)
    assert res.per_theta.shape == (16,) and res.S_theta.shape == (16, res.x.size)
    # axisymmetric: no roll-angle dependence
    assert np.ptp(res.per_theta) < 1e-9 * res.d_over_q


@pytest.mark.parametrize("mach", [1.0, 1.2, 2.0])
def test_body_cut_area_conserves_volume(mach: float) -> None:
    """Mach-plane shear preserves volume: int A dx = body volume for any Mach number."""
    body = Body.sears_haack(2.0, volume=0.02)
    ac = _body_only(body)
    beta = np.sqrt(mach**2 - 1)
    x = np.linspace(-beta * 0.2, 2.0 + beta * 0.2, 2001)
    a = mach_plane_area(ac, x, mach, 0.3)
    assert np.trapezoid(a, x) == pytest.approx(body.volume(), rel=3e-3)


def _wing_only(vertical: bool = False) -> tuple[Aircraft, Wing]:
    body = Body(1.0, (0.0, 1.0), (1e-6, 1e-6))
    w = Wing(0.3, 0.05, 0.0, 0.4, 0.1, 0.5, 45.0, 0.06, 0.04, vertical=vertical, name="w")
    return Aircraft(body, (w,), NO_FT, "none", (), 1.0, 1.0), w


def test_wing_area_at_mach_one_is_thickness_strip_integral() -> None:
    """At M=1 the wing cut at x0 equals int t(x0, y) dy over both halves (strip integral)."""
    ac, w = _wing_only()
    x0 = np.array([0.35, 0.5, 0.7, 0.9])
    got = mach_plane_area(ac, x0, 1.0, 0.7)
    y = np.linspace(-w.y_root - w.semi_span, w.y_root + w.semi_span, 400001)
    for xi, g in zip(x0, got, strict=True):
        ref = np.trapezoid(w.thickness(np.full_like(y, xi), y), y)
        assert g == pytest.approx(ref, rel=2e-3, abs=1e-10)
    # independent of roll angle at M = 1
    assert np.allclose(got, mach_plane_area(ac, x0, 1.0, -1.1))


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("mach", [1.0, 1.3])
def test_wing_cut_conserves_volume(vertical: bool, mach: float) -> None:
    """int A dx equals the wing/fin material volume (thin-surface strips, shear invariant)."""
    ac, w = _wing_only(vertical)
    x = np.linspace(-0.6, 2.0, 4001)
    for theta in (0.0, 0.8):
        a = mach_plane_area(ac, x, mach, theta)
        assert np.trapezoid(a, x) == pytest.approx(w.volume(), rel=5e-3)


def test_flow_through_is_subtracted() -> None:
    """The stream-tube area reduces the external cut area (and the wave drag)."""
    body = Body.sears_haack(2.0, volume=0.02)
    ft = FlowThrough(0.0, 1e-3, 2.0, 1e-3)
    a0 = mach_plane_area(_body_only(body), np.array([1.0]), 1.0, 0.0)
    a1 = mach_plane_area(_body_only(body, ft), np.array([1.0]), 1.0, 0.0)
    assert a0 - a1 == pytest.approx(1e-3)


def test_fin_cut_roll_dependence() -> None:
    """A lone fin gives different drag at different Mach cuts but exact area bookkeeping."""
    ac, _ = _wing_only(vertical=True)
    res = harris_wave_drag(ac, 1.2, n_theta=8, n_x=161)
    assert res.d_over_q > 0 and np.all(res.per_theta > 0)
    assert np.ptp(res.per_theta) > 0


def test_baseline_wave_drag() -> None:
    """Baseline aircraft: wave drag plausible (50-400 N at M=1.04 SL) and above its SH floor."""
    ac = load_aircraft(BASELINE)
    q = FlightCondition(1.04, 0.0).q
    res = harris_wave_drag(ac, 1.04)
    assert 50.0 < res.d_over_q * q < 400.0
    floor = equivalent_sears_haack(ac)
    assert 0.0 < floor.d_over_q < res.d_over_q
    # grid convergence
    # area distribution never negative, drag at M=1 finite and larger than at M=1.04
    assert np.all(res.S_theta >= -1e-12)
    assert harris_wave_drag(ac, 1.0).d_over_q > res.d_over_q


@pytest.mark.parametrize("mach", [1.0, 1.04, 1.2])
def test_baseline_grid_convergence(mach: float) -> None:
    """Baseline D/q changes < 2% from n_x=401 to 801 (open lip, tilted stream tube)."""
    ac = load_aircraft(BASELINE)
    a = harris_wave_drag(ac, mach, n_theta=16, n_x=401).d_over_q
    b = harris_wave_drag(ac, mach, n_theta=16, n_x=801).d_over_q
    assert b == pytest.approx(a, rel=0.02)
    assert harris_wave_drag(ac, mach).d_over_q == pytest.approx(b, rel=0.05)


def test_leading_step_is_ramped() -> None:
    """A non-zero S(0) (open lip) gives finite drag that is stable under refinement."""
    x = np.linspace(0, 2.0, 401)
    s = 1e-3 + sears_haack_area(2.0, 0.01, x)
    d1 = wave_drag_area(x, s)
    d2 = wave_drag_area(
        np.linspace(0, 2.0, 801), 1e-3 + sears_haack_area(2.0, 0.01, np.linspace(0, 2.0, 801))
    )
    assert np.isfinite(d1) and d1 == pytest.approx(d2, rel=0.02)


def test_result_is_frozen() -> None:
    res = harris_wave_drag(_body_only(Body.sears_haack(2.0, volume=0.01)), 1.0, n_theta=2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.d_over_q = 0.0  # type: ignore[misc]
