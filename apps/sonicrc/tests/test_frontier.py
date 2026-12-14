"""Tests for the feasibility frontier (self-consistency, monotonic sanity)."""

from __future__ import annotations

import math

import pytest

from sonicrc.core.constants import G0, RHO0
from sonicrc.design.frontier import (
    BASELINE,
    CL_MAX,
    V_TO_MS,
    build_airframe,
    engine_r_min,
    evaluate,
    make_candidate,
    minimum_drag_airframe,
    thrust_frontier,
)
from sonicrc.geometry.aircraft import load_aircraft
from sonicrc.mass.model import MassModel
from sonicrc.mission.performance import build_aero_cache, drag_N

ENG = "P350-PRO-S"
R = 0.085


def test_wing_area_meets_takeoff_constraint() -> None:
    """W = 0.5 rho V^2 S CL_max at V_to (definition of the lift constraint)."""
    ac = build_airframe(ENG, 2.4, R, 0.04)
    m = MassModel.from_aircraft(ac, engine_x=1.9).total_mass()
    s = ac.wing("wing").planform_area()
    assert 0.5 * RHO0 * V_TO_MS**2 * s * CL_MAX == pytest.approx(m * G0, rel=1e-3)
    assert ac.ref_area == pytest.approx(s)


def test_envelope_respected() -> None:
    """Body radius never drops below engine case + wall; inlet lip clears the inlet."""
    c = make_candidate(ENG, 2.4, R, 0.04, optimise=True)
    assert c is not None
    ac = c.aircraft
    r_inlet = math.sqrt(ac.flow_through.inlet_area / math.pi)
    assert ac.body.radius_pts[0] > r_inlet
    assert max(ac.body.radius_pts) >= engine_r_min(ENG) - 1e-9
    x = ac.body.length - 0.55  # inside the engine bay
    assert float(ac.body.radius(x)) >= engine_r_min(ENG) - 1e-6
    assert c.mass_kg <= 25.0


def test_longer_body_less_wave_more_friction() -> None:
    """Same r_max/wing basis (unoptimised): length up -> body friction up, wave down."""
    short = make_candidate(ENG, 1.8, R, 0.04, mass_budget=40.0, optimise=False)
    long_ = make_candidate(ENG, 2.8, R, 0.04, mass_budget=40.0, optimise=False)
    assert short is not None and long_ is not None
    ps, pl = evaluate(short, 0.0), evaluate(long_, 0.0)
    assert pl.components["wave"] < ps.components["wave"]
    assert pl.components["friction"] > ps.components["friction"]


def test_mass_budget_filters() -> None:
    """A budget below the airframe mass rejects the candidate."""
    assert make_candidate(ENG, 2.4, R, 0.04, mass_budget=10.0, optimise=False) is None


def test_frontier_not_worse_than_baseline_and_thrust_closure() -> None:
    """With the baseline's own landing speed, min-drag search <= baseline drag at M1 SL."""
    base = load_aircraft(BASELINE)
    d_base = drag_N(build_aero_cache(base, 1.05), 0.0, 1.0, base.total_mass() * G0)
    v_base = math.sqrt(2 * base.total_mass() * G0 / (RHO0 * base.ref_area * CL_MAX))
    best, table = minimum_drag_airframe(
        ENG, alt=0.0, lengths=(2.0, 2.4), r_maxes=(0.08,), tcs=(0.03, 0.045),
        optimise=False, v_to_ms=v_base,
    )  # fmt: skip
    assert best.drag_N <= d_base * 1.0 + 1e-6
    assert [p.drag_N for p in table] == sorted(p.drag_N for p in table)
    # thrust frontier: closure measures are consistent with the margin
    rows = thrust_frontier(
        [ENG], (0.0, 5000.0), lengths=(2.4,), r_maxes=(0.08,), tcs=(0.04,), optimise=False
    )
    for r in rows:
        assert r.thrust_ratio == pytest.approx(r.point.drag_N / r.point.thrust_cycle_N)
        assert r.reheat_pct == pytest.approx(max(0.0, 100 * (r.thrust_ratio - 1)))
        if not r.closed:
            assert r.reheat_pct > 0.0
