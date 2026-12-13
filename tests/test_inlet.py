"""Tests for propulsion/inlet.py (NACA 1135 normal-shock tables; momentum balance)."""

from __future__ import annotations

import math

import pytest

from sonicrc.core.atmosphere import FlightCondition
from sonicrc.propulsion.inlet import ideal_capture_area, pitot_inlet

A_58 = 2.713e-3  # baseline inlet capture area [m^2]


def test_recovery_m1_is_unity() -> None:
    """Pitot recovery is 1 at M=1 (no shock loss)."""
    assert pitot_inlet(FlightCondition(1.0, 0.0), A_58, 0.7).recovery == 1.0


def test_recovery_m15() -> None:
    """NACA 1135 normal shock table: p02/p01 = 0.9298 at M=1.5."""
    r = pitot_inlet(FlightCondition(1.5, 0.0), A_58, 0.9)
    assert r.recovery == pytest.approx(0.9298, abs=1e-4)


def test_ideal_capture_area_definition() -> None:
    """A0 = mdot/(rho V); at M=1 SL rho V = 1.225*340.29 kg/m^2/s."""
    cond = FlightCondition(1.0, 0.0)
    a0 = ideal_capture_area(cond, 0.7)
    assert a0 == pytest.approx(0.7 / (1.225 * 340.294), rel=2e-3)


def test_58mm_inlet_spills_at_p350_flow() -> None:
    """A 58 mm inlet exceeds the P350 stream-tube demand at M=1: spills, drag > 0."""
    cond = FlightCondition(1.0, 0.0)
    area = math.pi / 4.0 * 0.058**2
    for mdot in (0.65, 0.75):
        r = pitot_inlet(cond, area, mdot)
        assert r.mass_flow_ratio < 0.7
        assert r.spillage_drag_N > 0.0
        assert r.capture_streamtube_area == pytest.approx(mdot / (1.225 * 340.294), rel=2e-3)


def test_matched_inlet_no_spillage() -> None:
    """Capture area equal to the demanded stream tube gives mfr 1 and zero spillage drag."""
    cond = FlightCondition(1.0, 0.0)
    r = pitot_inlet(cond, ideal_capture_area(cond, 0.7), 0.7)
    assert r.mass_flow_ratio == 1.0
    assert r.spillage_drag_N == 0.0


def test_starved_inlet_capped() -> None:
    """Undersized inlet cannot capture more than its own area: mfr capped at 1."""
    r = pitot_inlet(FlightCondition(1.0, 0.0), 1e-3, 0.7)
    assert r.mass_flow_ratio == 1.0 and r.spillage_drag_N == 0.0


def test_spillage_monotone_with_capture_area() -> None:
    """Larger capture area at fixed flow means more spillage drag."""
    cond = FlightCondition(1.0, 0.0)
    d = [pitot_inlet(cond, a, 0.7).spillage_drag_N for a in (2e-3, 2.713e-3, 3.5e-3)]
    assert d[0] < d[1] < d[2]


def test_spillage_drag_small_area_limit() -> None:
    """Near-matched inlet: additive drag tends to zero (momentum balance consistency)."""
    cond = FlightCondition(0.8, 0.0)
    a0 = ideal_capture_area(cond, 0.7)
    r = pitot_inlet(cond, a0 * 1.001, 0.7)
    assert 0.0 <= r.spillage_drag_N < 0.5


def test_invalid_inputs() -> None:
    """Non-positive inputs and zero Mach are rejected."""
    with pytest.raises(ValueError):
        pitot_inlet(FlightCondition(1.0, 0.0), -1.0, 0.7)
    with pytest.raises(ValueError):
        pitot_inlet(FlightCondition(0.0, 0.0), 1e-3, 0.7)
