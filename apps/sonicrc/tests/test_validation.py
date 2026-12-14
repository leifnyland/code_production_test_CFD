"""Pins the T16 reconciliation with the user's OpenVSP study (see docs/VALIDATION.md).

Source: user's OpenVSP design notes (M1.04: wave ~143 N, friction ~230 N, SH floor ~39 N).
Analytic anchor: Sears-Haack floor with the max-area formula 9 pi Smax^2 / (2 L^2) (D/q).
Bounds are loose; they guard the reconciliation, not the third digit.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from sonicrc.aero.friction import cf_mixed, parasite_drag
from sonicrc.aero.wave_drag import equivalent_sears_haack, harris_wave_drag
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.geometry.aircraft import Aircraft, load_aircraft
from sonicrc.geometry.area import body_cut_area, flow_through_area

CFG = Path(__file__).resolve().parents[1] / "configs" / "design_notes.toml"
COND = FlightCondition(1.04, 0.0)


@pytest.fixture(scope="module")
def notes() -> Aircraft:
    return load_aircraft(CFG)


def test_geometry_matches_notes(notes: Aircraft) -> None:
    assert notes.body.length == pytest.approx(2.4)
    assert 2.0 * notes.body.max_radius() == pytest.approx(0.150)
    assert notes.wing("wing").planform_area() == pytest.approx(0.25, rel=0.02)
    assert notes.flow_through.inlet_area == pytest.approx(2.713e-3)
    assert notes.flow_through.exit_area == pytest.approx(2.820e-3)
    assert notes.ref_area == pytest.approx(0.292)


def test_openvsp_style_sh_floor_matches_notes(notes: Aircraft) -> None:
    """Max-area Sears-Haack on the net body reproduces the notes' ~39 N (within 15%)."""
    x = np.linspace(0.0, 2.4, 2001)
    s_max = float(
        np.max(np.maximum(body_cut_area(notes.body, x, 1.0) - flow_through_area(notes, x), 0))
    )
    floor_n = 4.5 * np.pi * s_max**2 / 2.4**2 * COND.q
    assert floor_n == pytest.approx(39.0, rel=0.15)


def test_volume_based_floor_is_larger(notes: Aircraft) -> None:
    """Our same-volume Sears-Haack floor (~80 N) is the true floor; not the notes' definition."""
    assert 65.0 < equivalent_sears_haack(notes).d_over_q * COND.q < 95.0


def test_body_only_wave_drag_matches_notes(notes: Aircraft) -> None:
    """Body minus stream tube (no wing) gives ~133 N vs the notes' 143 N."""
    body_only = dataclasses.replace(notes, wings=())
    n = harris_wave_drag(body_only, 1.04).d_over_q * COND.q
    assert n == pytest.approx(143.0, rel=0.15)


def test_full_configuration_wave_drag(notes: Aircraft) -> None:
    """Wing + body (~283 N here) is roughly twice the notes' number: the wing is the gap."""
    n = harris_wave_drag(notes, 1.04).d_over_q * COND.q
    assert 230.0 < n < 340.0


def test_flow_through_subtraction_is_essential(notes: Aircraft) -> None:
    """Without the stream-tube subtraction the drag explodes (flat inlet/exit steps)."""
    no_ft = dataclasses.replace(
        notes, flow_through=dataclasses.replace(notes.flow_through, inlet_area=0.0, exit_area=0.0)
    )
    body = dataclasses.replace(no_ft, wings=())
    assert harris_wave_drag(body, 1.04).d_over_q * COND.q > 10.0 * 143.0


def test_friction_matches_notes_when_form_factor_removed(notes: Aircraft) -> None:
    """Cf*Swet*q (no FF, excrescence, base) is ~234 N vs the notes' ~230 N."""
    t = float(COND.atm.T)
    wing = notes.wing("wing")
    cf_b = cf_mixed(COND.reynolds_per_m * notes.body.length, 1.04, 0.0, t)
    cf_w = cf_mixed(COND.reynolds_per_m * wing.mac(), 1.04, 0.0, t)
    bare = COND.q * (cf_b * notes.body.wetted_area() + cf_w * wing.wetted_area(notes.body))
    assert bare == pytest.approx(230.0, rel=0.07)
    comps = parasite_drag(notes, COND).components
    assert comps["body"] + comps["wing"] > bare  # our build-up adds form factors
