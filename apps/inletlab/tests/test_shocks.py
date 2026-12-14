"""Tests for inlet geometry and the external shock system.

References: normal-shock tables (NACA 1135, M1.3 p02/p01 = 0.9794); MIL-E-5008B recovery
1 - 0.075 (M-1)^1.35; Oswatitsch equal-normal-Mach optimum (Seddon & Goldsmith, Intake
Aerodynamics, ch. 5); Taylor-Maccoll cone flow (NACA 1135 charts: M2, 10 deg cone,
beta ~ 31.2 deg).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import minimize
from sonicrc.core.gasdynamics import normal_shock, oblique_shock_beta, taylor_maccoll

from inletlab.geometry import AxiSpike, Pitot, Ramp2D
from inletlab.shocks import (
    ExternalFlow,
    analyze,
    mil_e_5008b_recovery,
    ramp_train,
    shock_on_lip_mach,
    sweep,
)

D = math.radians


def test_pitot_normal_shock_recovery() -> None:
    r = analyze(Pitot(0.05), 1.3)
    assert r.recovery == pytest.approx(0.9794, abs=5e-5)
    assert r.mfr == 1.0 and len(r.shocks) == 1 and r.shocks[0].kind == "normal"
    assert r.throat_mach == pytest.approx(0.7860, abs=1e-3)


@pytest.mark.parametrize("mach", [0.3, 0.8, 1.0])
def test_subsonic_is_pitot(mach: float) -> None:
    for inlet in (Pitot(0.05), AxiSpike(D(5), -0.04, 0.05), Ramp2D((D(5),), 0.1, -0.05, 0.05)):
        r = analyze(inlet, mach)
        assert r.recovery == 1.0 and r.mfr == 1.0 and r.shocks == ()
        assert r.entry_mach == r.throat_mach == mach and not r.shock_on_lip


def test_mil_e_5008b() -> None:
    assert mil_e_5008b_recovery(0.9) == 1.0
    assert mil_e_5008b_recovery(1.3) == pytest.approx(1.0 - 0.075 * 0.3**1.35)
    assert mil_e_5008b_recovery(2.0) == pytest.approx(0.925)


def test_single_ramp_shock_on_lip_mfr_one() -> None:
    r = Ramp2D.on_lip(1.3, (D(5),), 0.1, 0.05)
    on = analyze(r, 1.3)
    assert on.shock_on_lip and on.mfr == pytest.approx(1.0)
    assert on.shock_on_lip_mach == pytest.approx(1.3, abs=1e-9)
    beta = oblique_shock_beta(1.3, D(5))
    assert -r.apex_x * math.tan(beta) == pytest.approx(0.05)
    assert analyze(r, 1.5).mfr == 1.0  # shock swallowed
    assert analyze(r, 1.5).recovery > 0.0


def test_single_ramp_spillage_analytic() -> None:
    r = Ramp2D.on_lip(1.5, (D(6),), 0.1, 0.05)
    m = 1.3
    res = analyze(r, m)
    beta = oblique_shock_beta(m, D(6))
    d = D(6)
    # streamline from the lip, upstream along ramp direction, meets the shock y = tan(b)(x-x0)
    t = (0.05 - math.tan(beta) * (0.0 - r.apex_x)) / (math.sin(d) - math.tan(beta) * math.cos(d))
    y0 = 0.05 - t * math.sin(d)
    assert res.mfr == pytest.approx(y0 / 0.05, rel=1e-9)
    assert 0.5 < res.mfr < 1.0 and not res.shock_on_lip
    mfrs = [analyze(r, mm).mfr for mm in (1.3, 1.4, 1.5)]
    assert mfrs == sorted(mfrs) and mfrs[-1] == pytest.approx(1.0)


def test_ramp_recovery_matches_train_when_on_lip() -> None:
    r = Ramp2D.on_lip(2.0, (D(8), D(8)), 0.1, 0.05)
    res = analyze(r, 2.0)
    p0, _, m, _ = ramp_train(2.0, (D(8), D(8)))
    assert res.mfr == pytest.approx(1.0) and res.shock_on_lip
    assert res.recovery == pytest.approx(p0 * normal_shock(m).p02_p01, rel=1e-9)
    assert res.entry_mach == pytest.approx(m)
    assert [s.kind for s in res.shocks] == ["oblique", "oblique", "normal"]
    # two shocks beat one shock of the same total turning
    one = ramp_train(2.0, (D(16),))
    assert res.recovery > one[0] * normal_shock(one[2]).p02_p01
    # off design: lower Mach spills, recovery stays between 0 and 1
    low = analyze(r, 1.8)
    assert low.mfr < 1.0 and 0.0 < low.recovery < 1.0


def test_oswatitsch_two_oblique_optimum() -> None:
    mach = 2.5

    def neg_rec(x: np.ndarray) -> float:
        p0, _, m, _ = ramp_train(mach, (float(x[0]), float(x[1])))
        return -p0 * normal_shock(m).p02_p01

    res = minimize(neg_rec, [0.15, 0.15], method="Nelder-Mead",
                   options={"xatol": 1e-9, "fatol": 1e-13})
    _, s, m_last, _ = ramp_train(mach, (float(res.x[0]), float(res.x[1])))
    mn1 = mach * math.sin(s[0].beta)
    mn2 = s[0].mach_after * math.sin(s[1].beta)
    assert mn1 == pytest.approx(mn2, rel=1e-3)  # equal normal Mach on the obliques
    assert m_last == pytest.approx(mn1, rel=0.10)  # terminal shock slightly weaker
    equal = ramp_train(mach, (D(14.5), D(14.5)))
    assert -res.fun > equal[0] * normal_shock(equal[2]).p02_p01


def test_cone_surface_mach_vs_naca_1135() -> None:
    sp = AxiSpike.on_lip(2.0, D(10), 0.05)
    r = analyze(sp, 2.0)
    tm = taylor_maccoll(2.0, D(10))
    assert math.degrees(r.shocks[0].beta) == pytest.approx(31.2, abs=0.3)
    assert r.entry_mach == pytest.approx(tm.surface_mach) == pytest.approx(1.834, abs=0.01)
    assert r.shocks[0].kind == "conical" and r.shocks[-1].kind == "normal"
    assert r.recovery == pytest.approx(
        normal_shock(2.0 * math.sin(tm.shock_angle)).p02_p01
        * normal_shock(tm.surface_mach).p02_p01
    )
    assert r.shock_on_lip and r.mfr == pytest.approx(1.0)
    assert r.shock_on_lip_mach == pytest.approx(2.0, abs=1e-6)
    assert r.throat_mach < 1.0 < r.entry_mach


def test_cone_spillage_continuous_and_monotone() -> None:
    sp = AxiSpike.on_lip(2.0, D(10), 0.05)
    near = analyze(sp, 1.9999)
    assert near.mfr == pytest.approx(1.0, abs=1e-4)  # TM mass integral matches shock tube
    lo, mid = analyze(sp, 1.6), analyze(sp, 1.8)
    assert lo.mfr < mid.mfr < 1.0 and lo.mfr > 0.9
    assert analyze(sp, 2.3).mfr == 1.0 and analyze(sp, 2.3).recovery < mid.recovery


def test_cone_detached_falls_back_to_normal_shock() -> None:
    sp = AxiSpike.on_lip(2.0, D(20), 0.05)
    r = analyze(sp, 1.1)  # max attached cone angle at M1.1 is ~13.7 deg
    assert not r.attached
    assert r.recovery == pytest.approx(normal_shock(1.1).p02_p01)
    assert [s.kind for s in r.shocks] == ["normal"]


def test_entry_areas_and_sweep() -> None:
    sp = AxiSpike(D(10), -0.08, 0.05, 0.02)
    assert sp.capture_area == pytest.approx(math.pi * 0.05**2)
    assert sp.entry_area == pytest.approx(math.pi * (0.05**2 - 0.02**2))
    r = Ramp2D.on_lip(1.5, (D(5), D(5)), 0.1, 0.05)
    assert r.capture_area == pytest.approx(0.005)
    assert 0.0 < r.entry_area < r.capture_area
    out = sweep(r, [0.8, 1.2, 1.5])
    assert all(isinstance(o, ExternalFlow) for o in out) and len(out) == 3
    assert shock_on_lip_mach(Pitot(0.05)) != shock_on_lip_mach(Pitot(0.05))  # nan
    with pytest.raises(ValueError):
        Ramp2D((D(5), D(5)), 0.1, -0.05, 0.05)  # missing corner_x
