"""Tests for aero/stability.py (linear theory AC shift, Munk term, static margin sign)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from sonicrc.aero.stability import (
    neutral_point_x,
    planform_centroid_x,
    static_margin,
    wing_ac_x,
)
from sonicrc.geometry.aircraft import Aircraft, FlowThrough, load_aircraft
from sonicrc.geometry.body import Body
from sonicrc.geometry.wing import Wing
from sonicrc.mass.model import MassModel

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"
DELTA = Wing(1.0, 0.0, 0.0, 2.0, 0.0, 1.0, math.degrees(math.atan(2.0)), 0.04, 0.04)


def test_delta_centroid_two_thirds_root_chord() -> None:
    """Delta planform centroid is at 2/3 of the root chord (slender-wing AC, Jones)."""
    assert planform_centroid_x(DELTA) == pytest.approx(1.0 + 2.0 / 3.0 * 2.0, abs=1e-4)


def test_ac_moves_from_quarter_mac_to_half_mac() -> None:
    """AC at 25% MAC subsonic -> 50% MAC (= centroid) for a delta supersonic."""
    mac, x0 = DELTA.mac(), DELTA.x_mac_le()
    assert wing_ac_x(DELTA, 0.5) == pytest.approx(x0 + 0.25 * mac)
    assert wing_ac_x(DELTA, 1.5) == pytest.approx(x0 + 0.50 * mac, abs=1e-3)


def test_np_aft_with_mach_and_margin_sign() -> None:
    """Margin positive for CG ahead of NP, negative behind; body (Munk) moves NP forward."""
    body = Body.von_karman(2.0, 0.1)
    ac = Aircraft(body, (DELTA,), FlowThrough(0.0, 0.0, 1.0, 0.0), "none", (), 2.0, DELTA.mac())
    assert neutral_point_x(ac, 1.3) > neutral_point_x(ac, 0.6)
    assert neutral_point_x(ac, 0.6) < wing_ac_x(DELTA, 0.6)
    x_np = neutral_point_x(ac, 0.6)
    assert static_margin(ac, 0.6, x_np - 0.1).static_margin_pct == pytest.approx(
        0.1 / ac.ref_length * 100.0
    )
    assert static_margin(ac, 0.6, x_np + 0.1).static_margin_pct < 0.0


def test_baseline_with_mass_model_cg() -> None:
    """Baseline CG (~1.28 m) is far ahead of the NP (known CG problem): large margin."""
    ac = load_aircraft(BASELINE)
    mm = MassModel.from_aircraft(ac)
    r = static_margin(ac, 1.0, mm)
    assert r.x_cg == pytest.approx(float(mm.cg()[0]))
    assert r.x_np > r.x_cg
    assert abs(r.static_margin_pct) > 50.0
