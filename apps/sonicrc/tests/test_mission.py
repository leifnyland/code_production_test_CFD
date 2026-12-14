"""Tests for mission/performance.py and mission/sizing.py.

Fast tests use synthetic constant/linear thrust and drag (analytic results); the baseline
integration tests that build wave curves (~3-10 s) are marked slow.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sonicrc.core.atmosphere import isa
from sonicrc.core.constants import G0
from sonicrc.geometry.aircraft import load_aircraft
from sonicrc.mission.performance import (
    DeficitRow,
    ThrustDeficit,
    _highest_root,
    accelerate,
    accelerate_generic,
    build_aero_cache,
    dash_endurance,
    max_level_mach_bands,
    specific_excess_power,
    thrust_deficit,
    thrust_drag_curve,
)
from sonicrc.mission.sizing import (
    format_table,
    scale_body_r_max,
    scale_wing_area,
    sizing_trade,
    with_engine,
)

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"
A_SL = float(isa(0.0).a)


def test_accelerate_constant_excess_analytic() -> None:
    """Constant T-D and no fuel flow: t = m dV / (T-D), x = V-average * t (Newton's 2nd law)."""
    m, excess = 20.0, 100.0
    res = accelerate_generic(lambda M: 300.0, lambda M, w: 200.0, lambda M: 0.0, m, A_SL, 0.5, 0.9)
    dv = 0.4 * A_SL
    assert res.reachable
    assert res.time_s == pytest.approx(m * dv / 100.0 * 1.0 * (excess / 100.0), rel=1e-4)
    assert res.distance_m == pytest.approx(0.7 * A_SL * res.time_s, rel=1e-4)
    assert res.fuel_kg == 0.0


def test_accelerate_fuel_and_mass_loss() -> None:
    """Constant fuel flow: burned fuel = mdot * t; mass loss shortens the run vs fixed mass."""
    res = accelerate_generic(
        lambda M: 300.0, lambda M, w: 200.0, lambda M: 0.01, 20.0, A_SL, 0.5, 0.9
    )
    assert res.fuel_kg == pytest.approx(0.01 * res.time_s, rel=1e-6)
    fixed = 20.0 * 0.4 * A_SL / 100.0
    assert res.time_s < fixed


def test_accelerate_unreachable() -> None:
    """T < D at some Mach in the interval gives NaN results and the limiting Mach."""
    res = accelerate_generic(
        lambda M: 300.0 - 300.0 * (M - 0.5), lambda M, w: 100.0, lambda M: 0.0, 20.0, A_SL, 0.5, 1.5
    )
    assert not res.reachable
    assert math.isnan(res.time_s) and math.isnan(res.fuel_kg)
    assert res.mach_limit is not None and res.mach_limit == pytest.approx(1.17, abs=0.02)


def test_highest_root_linear_and_none() -> None:
    """f = 1 - M has its highest zero at M = 1; f < 0 everywhere gives None; f > 0 caps."""
    assert _highest_root(lambda m: 1.0 - m, 0.3, 1.3, 0.05) == pytest.approx(1.0, abs=1e-5)
    assert _highest_root(lambda m: -1.0, 0.3, 1.3, 0.05) is None
    assert _highest_root(lambda m: 1.0, 0.3, 1.3, 0.05) == pytest.approx(1.3)


def test_highest_root_monotone_in_thrust() -> None:
    """More thrust never lowers the maximum level Mach."""
    roots = [_highest_root(lambda m, t=t: t - m**2, 0.3, 1.3, 0.025) for t in (0.5, 0.8, 1.0, 1.2)]
    vals = [r for r in roots if r is not None]
    assert vals == sorted(vals)
    assert vals[-1] == pytest.approx(math.sqrt(1.2), abs=1e-5)


def test_thrust_deficit_synthetic() -> None:
    """Deficit = required - available; best/worst pick the matching pairs, max over Mach."""
    rows = []
    for mach, t_p, t_c, d_f, d_r in (
        (1.0, 100.0, 300.0, 250.0, 400.0),
        (1.05, 90.0, 310.0, 350.0, 350.0),
    ):
        for mod, t in (("pessimistic", t_p), ("cycle", t_c)):
            for band, d in (("fairing", d_f), ("raw", d_r)):
                rows.append(DeficitRow(mach, mod, band, d, t))  # type: ignore[arg-type]
    td = ThrustDeficit(tuple(rows))
    assert td.get(1.0, "cycle", "raw").deficit_N == 100.0
    assert td.best_N == 40.0  # cycle/fairing at 1.05: 350 - 310
    assert td.worst_N == 300.0  # pessimistic/raw at 1.0: 400 - 100
    assert not td.sustainable_optimistic
    assert td.get(1.0, "cycle", "fairing").thrust_ratio == pytest.approx(250 / 300)


@pytest.mark.slow
def test_baseline_bands_and_ordering() -> None:
    """Baseline: raw >= fairing drag, cycle >= pessimistic thrust, bands ordered; M1 not reached."""
    ac = load_aircraft(BASELINE)
    cache = build_aero_cache(ac, 1.05)
    machs = [0.8, 0.9, 0.95, 1.0, 1.05]
    tc = thrust_drag_curve(ac, 0.0, machs, cache=cache)
    for mod in ("pessimistic", "cycle"):
        assert np.all(tc.drag[(mod, "raw")] >= tc.drag[(mod, "fairing")] - 1e-9)  # type: ignore[index]
    assert np.all(tc.thrust["cycle"] > tc.thrust["pessimistic"])
    worst, best = tc.band_excess()
    assert np.all(worst <= best)
    # review-log anchors (T7): cycle/fairing drag 495 N at M1.0, 693 N at M1.05
    assert tc.drag[("cycle", "fairing")][3] == pytest.approx(495.0, rel=0.03)
    assert tc.drag[("cycle", "fairing")][4] == pytest.approx(693.0, rel=0.03)
    td = thrust_deficit(ac, 0.0, cache=cache)
    assert td.best_N > 0.0 and td.worst_N > td.best_N
    mm = max_level_mach_bands(ac, 0.0, cache=cache)
    for v in mm.values():
        assert v is None or v < 1.0
    assert mm[("pessimistic", "raw")] is not None  # sub-M1 level flight is possible
    pess, cyc = mm[("pessimistic", "raw")], mm[("cycle", "fairing")]
    assert pess is not None and cyc is not None and pess <= cyc
    ps = specific_excess_power(ac, 0.0, [0.5, 0.8], cache=cache)
    assert ps[0] > 0.0
    assert not accelerate(ac, 0.8, 1.0, 0.0, cache=cache).reachable
    dash = dash_endurance(ac, 0.0, 1.0, cache=cache)
    assert not dash.sustainable and math.isnan(dash.endurance_s)
    sub = accelerate(ac, 0.5, 0.7, 0.0, cache=cache)
    assert sub.reachable and sub.time_s > 0 and sub.fuel_kg > 0


def test_geometry_transforms() -> None:
    """Scaling helpers hit the requested targets and keep the nose-lip radius."""
    ac = load_aircraft(BASELINE)
    b = scale_body_r_max(ac, 0.085)
    assert max(b.body.radius_pts) == pytest.approx(0.085)
    assert b.body.radius_pts[0] == pytest.approx(ac.body.radius_pts[0])
    w = scale_wing_area(ac, 0.35)
    assert w.wing("wing").planform_area() == pytest.approx(0.35, rel=1e-9)
    assert w.ref_area == pytest.approx(ac.ref_area * 0.35 / ac.wing("wing").planform_area())
    e = with_engine(ac, "P400-PRO")
    assert e.total_mass() == pytest.approx(ac.total_mass() - 2.89 + 3.6)
    with pytest.raises(ValueError):
        sizing_trade(ac, {"bogus": [1]})


@pytest.mark.slow
def test_sizing_trade_reuses_cache_and_monotone() -> None:
    """Engine-only variation reuses the cache; wing area up -> mass and drag up."""
    ac = load_aircraft(BASELINE)
    cache = build_aero_cache(ac, 1.05)
    rows = sizing_trade(ac, {"engine": ["P350-PRO-S", "P400-PRO"]}, cache=cache)
    assert len(rows) == 2 and rows[1].thrust_N[(1.0, "cycle")] > rows[0].thrust_N[(1.0, "cycle")]
    rows = sizing_trade(ac, {"wing_area": [0.25, 0.35]}, cache=cache)
    assert rows[1].mass_kg > rows[0].mass_kg
    assert rows[1].drag_N[(1.0, "cycle", "fairing")] > rows[0].drag_N[(1.0, "cycle", "fairing")]
    assert "wing_area" in format_table(rows)
    assert rows[0].mass_ok and not rows[0].ok
    assert G0 > 0
