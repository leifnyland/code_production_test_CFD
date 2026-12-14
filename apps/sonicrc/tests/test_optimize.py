"""Tests for the area-rule body optimiser and wing-position sweep."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sonicrc.aero.wave_drag import harris_wave_drag, sears_haack_drag, wave_drag_area
from sonicrc.geometry.aircraft import Aircraft, FlowThrough, load_aircraft
from sonicrc.geometry.body import Body
from sonicrc.optimize.area_rule import (
    _env_at,
    default_envelope,
    drag_operator,
    optimize_body,
)
from sonicrc.optimize.sweep import best_wing_position, wing_position_sweep, with_wing_apex

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"
NO_FT = FlowThrough(0.0, 0.0, 1.0, 0.0)
FAST = ((1, 101, 50, 40),)


def _body_only_problem() -> tuple[Aircraft, float, float]:
    length, rmax = 3.0, 0.1
    x = np.linspace(0.0, 1.0, 21)
    body = Body(length, tuple(x), tuple(rmax * 4 * x * (1 - x)))  # parabola start
    return Aircraft(body, (), NO_FT, "P350-PRO-S", (), 1.0, 1.0), length, body.volume()


def test_envelope_from_engine_data() -> None:
    """Default envelope: 136 mm engine + 5 mm wall -> r 0.073; tailpipe 66 mm + 3 mm -> 0.036."""
    ac = load_aircraft(BASELINE)
    env = default_envelope(ac)
    r = _env_at(env, np.array([0.5, 1.8, 2.3]))
    assert r == pytest.approx([0.0, 0.073, 0.036])


@pytest.mark.slow
def test_body_only_converges_to_sears_haack() -> None:
    """Body-only optimisation at fixed volume approaches Sears-Haack 128 V^2/(pi L^4) (10%)."""
    ac, length, vol = _body_only_problem()
    res = optimize_body(
        ac,
        mach=1.0,
        x_start=0.0,
        n_ctrl=16,
        envelope=[(0.0, 0.0), (length, 0.0)],
        v_min=vol,
        r_tail=0.0,
        max_iter=60,
        slope_max=1.0,
        stages=FAST,
        method="slsqp",
    )
    floor = sears_haack_drag(length, vol)
    d0 = harris_wave_drag(ac, 1.0).d_over_q
    d1 = res.drag_after_n / res.q
    assert d1 < d0
    assert d1 == pytest.approx(floor, rel=0.10)
    assert res.volume_after >= vol * (1 - 1e-3)


def test_slsqp_baseline_constraints_honoured() -> None:
    """Optimised baseline body respects the engine/tailpipe envelope, volume floor and length."""
    ac = load_aircraft(BASELINE)
    res = optimize_body(ac, n_ctrl=6, max_iter=2, stages=((1, 61, 40, 30),), method="slsqp")
    body = res.aircraft.body
    x = np.linspace(1.0, body.length, 200)
    assert np.all(body.radius(x) >= _env_at(default_envelope(ac), x) - 1e-6)
    assert res.volume_after >= ac.body.volume() * (1 - 1e-3)
    assert body.length == ac.body.length
    assert res.s_after.shape == res.x_area.shape


def test_wing_position_sweep_changes_drag() -> None:
    """Moving the wing apex changes the unoptimised wave drag; helper picks the minimum."""
    ac = load_aircraft(BASELINE)
    pts = wing_position_sweep(ac, [1.45, 1.65])
    assert with_wing_apex(ac, 1.45).wing("wing").x_apex == 1.45
    assert pts[0].drag_n != pts[1].drag_n
    assert best_wing_position(pts).drag_n == min(p.drag_n for p in pts)


@pytest.mark.slow
def test_wing_position_with_body_optimisation() -> None:
    """Combined run: body re-optimised at each wing position is no worse than feasible start."""
    ac = load_aircraft(BASELINE)
    pts = wing_position_sweep(ac, [1.45, 1.65], optimise_body=True, n_ctrl=10, max_iter=15)
    for p in pts:
        assert p.optimised is not None
        assert p.drag_n <= p.optimised.drag_start_n * 1.001


def test_drag_operator_matches_wave_drag_area() -> None:
    """The linear operator H gives D/q = |H S|^2, equal to wave_drag_area (same Fourier sum)."""
    x = np.linspace(-0.1, 3.0, 201)
    s = 0.01 * np.exp(-(((x - 1.5) / 0.6) ** 2))
    s[0] = 0.0
    assert np.sum((drag_operator(x) @ s) ** 2) == pytest.approx(wave_drag_area(x, s), rel=0.01)


def test_qp_body_only_reaches_sears_haack() -> None:
    """Convex QP, body-only at fixed volume, no envelope: within 3% of Sears-Haack (Sears 1947)."""
    ac, length, vol = _body_only_problem()
    res = optimize_body(
        ac,
        mach=1.0,
        x_start=0.0,
        n_ctrl=50,
        envelope=[(0.0, 0.0), (length, 0.0)],
        v_min=vol,
        r_tail=0.0,
        r_min_frac=0.0,
        n_x=161,
        n_iter_lin=2,
    )
    d1 = res.drag_after_n / res.q
    assert d1 == pytest.approx(sears_haack_drag(length, vol), rel=0.03)
    assert res.volume_after >= vol * (1 - 1e-3)


def test_qp_baseline_constraints_honoured() -> None:
    """QP optimum respects envelope, volume floor, fixed tail and length (fast settings)."""
    ac = load_aircraft(BASELINE)
    res = optimize_body(ac, n_ctrl=30, n_x=121, n_theta=6, n_iter_lin=0)
    body = res.aircraft.body
    x = np.linspace(1.0, body.length, 400)
    assert np.all(body.radius(x) >= _env_at(default_envelope(ac), x) - 1e-6)
    assert res.volume_after >= ac.body.volume() * 0.998
    assert body.radius(body.length) == pytest.approx(ac.body.radius(ac.body.length))
    assert body.length == ac.body.length
    assert res.drag_after_n <= res.drag_start_n


@pytest.mark.slow
def test_qp_not_worse_than_slsqp() -> None:
    """On the baseline the convex QP result is no worse than the v1 SLSQP result."""
    ac = load_aircraft(BASELINE)
    qp = optimize_body(ac)
    sl = optimize_body(ac, method="slsqp", max_iter=25)
    assert qp.drag_after_n <= sl.drag_after_n * 1.001


def test_single_mach_set_matches_default_call() -> None:
    """machs=[M] with weight 1 is the same problem as the legacy single-Mach call."""
    ac = load_aircraft(BASELINE)
    kw = {"n_ctrl": 30, "n_x": 121, "n_theta": 6, "n_iter_lin": 1}
    a = optimize_body(ac, 1.04, **kw)
    b = optimize_body(ac, 1.04, machs=[1.04], weights=[1.0], **kw)
    assert b.drag_after_n == pytest.approx(a.drag_after_n, rel=1e-9)
    assert list(b.dq_after) == [1.04]


def test_multipoint_rejects_bad_weights_and_slsqp() -> None:
    """Weights must match machs; multi-Mach is QP-only."""
    ac = load_aircraft(BASELINE)
    with pytest.raises(ValueError):
        optimize_body(ac, machs=[1.0, 1.1], weights=[1.0])
    with pytest.raises(ValueError):
        optimize_body(ac, machs=[1.0, 1.1], method="slsqp")


@pytest.mark.slow
def test_multipoint_no_worse_than_baseline_at_every_mach() -> None:
    """Weighted 1.0/1.04/1.1/1.2 body beats baseline at each Mach (apex 1.35); the M1.04
    point design is worse than baseline at M1.0 (the artefact this fixes)."""
    ac = with_wing_apex(load_aircraft(BASELINE), 1.35)
    ms, ws = [1.0, 1.04, 1.1, 1.2], [0.4, 0.3, 0.2, 0.1]
    multi = optimize_body(ac, 1.04, machs=ms, weights=ws)
    single = optimize_body(ac, 1.04)
    for m in ms:
        base = harris_wave_drag(ac, m).d_over_q
        assert harris_wave_drag(multi.aircraft, m).d_over_q <= base * 1.001
    assert harris_wave_drag(single.aircraft, 1.0).d_over_q > harris_wave_drag(ac, 1.0).d_over_q
