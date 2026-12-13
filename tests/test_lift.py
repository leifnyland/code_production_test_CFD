"""Tests for aero/lift.py (DATCOM/Helmbold, Jones linear theory, Ackeret, Polhamus)."""

from __future__ import annotations

import math

import pytest

from sonicrc.aero.lift import (
    aspect_ratio,
    cl_alpha,
    cl_alpha_datcom,
    cl_alpha_supersonic,
    induced_drag_factor,
    oswald_efficiency,
    vortex_lift_cl,
)
from sonicrc.geometry.wing import Wing

RECT = Wing(0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 0.0, 0.05, 0.05)  # AR = 4, unswept
DELTA = Wing(0.0, 0.0, 0.0, 2.0, 0.0, 1.0, math.degrees(math.atan(2.0)), 0.04, 0.04)  # AR = 2


def test_aspect_ratio() -> None:
    """AR = b^2/S: rectangle 4x1 -> 4; delta b=2, S=2 -> 2."""
    assert aspect_ratio(RECT) == pytest.approx(4.0)
    assert aspect_ratio(DELTA) == pytest.approx(2.0)


def test_datcom_rectangular_ar4() -> None:
    """Raymer 12.6 at M=0, no sweep, AR=4: 2 pi 4/(2+sqrt(4+16)) = 3.883 /rad."""
    assert cl_alpha_datcom(RECT, 0.0) == pytest.approx(3.883, abs=1e-3)


def test_datcom_delta_ar2() -> None:
    """DATCOM delta AR=2 at low speed ~0.040/deg = 2.3 /rad (Hoerner/DATCOM charts)."""
    assert cl_alpha_datcom(DELTA, 0.0) == pytest.approx(2.30, abs=0.1)


def test_slender_limit_and_ackeret() -> None:
    """Jones slender-wing limit pi AR/2 at M->1; Ackeret 4/beta for a supersonic LE."""
    assert cl_alpha_supersonic(DELTA, 1.0 + 1e-9) == pytest.approx(math.pi, rel=1e-6)
    beta = math.sqrt(9.0 - 1.0)  # M=3 > 1/cos(L_LE) -> supersonic LE
    assert cl_alpha_supersonic(DELTA, 3.0) == pytest.approx(4.0 / beta)


def test_cl_alpha_continuous_through_mach_one() -> None:
    """No jump across M=1 and a smooth blend below it."""
    lo, hi = cl_alpha(DELTA, 0.9999), cl_alpha(DELTA, 1.0001)
    assert lo == pytest.approx(hi, rel=1e-3)
    vals = [cl_alpha(DELTA, m) for m in (0.8, 0.9, 0.95, 1.0, 1.1, 1.3)]
    assert all(v > 0 for v in vals)


def test_induced_k_bounds() -> None:
    """K lies between full-suction 1/(pi AR e) and no-suction 1/CLa; supersonic LE -> 1/CLa."""
    k_full = 1.0 / (math.pi * aspect_ratio(DELTA) * oswald_efficiency(DELTA))
    k_none = 1.0 / cl_alpha(DELTA, 0.6)
    assert k_full < induced_drag_factor(DELTA, 0.6) < k_none
    assert induced_drag_factor(DELTA, 3.0) == pytest.approx(1.0 / cl_alpha(DELTA, 3.0))
    assert induced_drag_factor(DELTA, 0.6) < induced_drag_factor(DELTA, 3.0)


def test_polhamus_slender_delta() -> None:
    """Polhamus: small alpha -> CL ~ (Kp + ...) alpha; at 20 deg Kp=pi AR/2 (AR=1): exact form."""
    a = math.radians(20.0)
    kp = math.pi / 2.0
    expect = kp * math.sin(a) * math.cos(a) ** 2 + math.pi * math.sin(a) ** 2 * math.cos(a)
    assert vortex_lift_cl(a, kp) == pytest.approx(expect)
    assert vortex_lift_cl(a, kp) > kp * a * 0.9
