"""Tests for aero/transonic.py (Korn 1975 / Mason; Raymer; Harris tie-in)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sonicrc.aero.transonic import (
    WaveDragCurve,
    aircraft_mdd,
    build_wave_curve,
    critical_mach_from_mdd,
    korn_mdd,
    lock_wave_cd,
    wave_drag_vs_mach,
)
from sonicrc.aero.wave_drag import harris_wave_drag
from sonicrc.geometry.aircraft import load_aircraft

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"


def test_korn_straight_wing() -> None:
    """Korn eq. by hand: kappa=0.87, t/c=0.1, CL=0.5, no sweep -> 0.87-0.1-0.05 = 0.72."""
    assert korn_mdd(0.5, 0.1, 0.0) == pytest.approx(0.72)


def test_korn_supercritical_swept() -> None:
    """Korn eq. (Mason): kappa=0.95, 30 deg, t/c=0.10, CL=0.5 -> M_DD ~ 0.887."""
    assert korn_mdd(0.5, 0.10, 30.0, kappa=0.95) == pytest.approx(0.8867, abs=1e-3)


def test_critical_mach_offset_and_lock() -> None:
    """Mcr = M_DD - (0.1/80)^(1/3) = M_DD - 0.1077; Lock 20 (M-Mcr)^4 is zero below Mcr."""
    assert critical_mach_from_mdd(0.8) == pytest.approx(0.8 - 0.10772, abs=1e-4)
    assert lock_wave_cd(0.6, 0.7) == 0.0
    assert lock_wave_cd(0.8, 0.7) == pytest.approx(20 * 0.1**4)


def test_curve_shape_synthetic() -> None:
    """Fairing: zero below Mcr, monotone rise to the M=1.05 Harris anchor, equals anchors."""
    curve = WaveDragCurve((1.05, 1.1, 1.2, 1.35), (0.004, 0.0037, 0.0033, 0.003))
    m = np.linspace(0.6, 1.4, 161)
    d = curve.d_over_q(m, 0.81)
    assert np.all(d[m < 0.70] == 0.0)
    rise = d[(m >= 0.70) & (m <= 1.05)]
    assert np.all(np.diff(rise) >= -1e-15)
    assert np.argmax(d) == np.argmin(np.abs(m - 1.05))
    assert curve.d_over_q(1.2, 0.81)[0] == pytest.approx(0.0033)
    assert curve.d_over_q(1.05, 0.81)[0] == pytest.approx(0.004)


def test_baseline_mdd_governed_by_body() -> None:
    """Swept delta alone has M_DD > 1; the straight body (t/c = 1/fineness) governs."""
    ac = load_aircraft(BASELINE)
    assert aircraft_mdd(ac, 0.3) == pytest.approx(korn_mdd(0.0, 1.0 / ac.body.fineness(), 0.0))
    assert 0.75 < aircraft_mdd(ac, 0.3) < 0.9


@pytest.mark.slow
def test_wave_drag_vs_mach_ties_to_harris() -> None:
    """Curve equals Harris at M>=1.05 anchors, peaks near 1.05 and is smooth/finite."""
    ac = load_aircraft(BASELINE)
    curve = build_wave_curve(ac, 1.2)
    machs = np.linspace(0.8, 1.2, 81)
    d = wave_drag_vs_mach(ac, machs, 0.0, curve)
    assert np.all(np.isfinite(d)) and np.all(d >= 0.0)
    i = int(np.argmax(d))
    assert machs[i] == pytest.approx(1.05, abs=0.03)
    h12 = harris_wave_drag(ac, 1.2).d_over_q
    assert wave_drag_vs_mach(ac, [1.2], 0.0, curve)[0] == pytest.approx(h12, rel=1e-9)
    assert np.max(np.abs(np.diff(d, 2))) < 0.3 * np.max(d)  # no kinks
