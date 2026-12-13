"""Tests for cfd/quasi1d.py against analytic quasi-1D isentropic and normal-shock results
(Anderson, Modern Compressible Flow, ch. 5 and 7; NACA 1135)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from sonicrc.cfd.quasi1d import DuctSolution, solve_duct
from sonicrc.core.gasdynamics import (
    area_ratio,
    isentropic_p_ratio,
    mach_from_area_ratio,
    normal_shock,
)

P0 = 202650.0
T0 = 300.0
A_TH = 1.0
A_END = 2.0


def _duct(n: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(0.0, 1.0, n + 1)
    return x, A_TH + (A_END - A_TH) * (2.0 * x - 1.0) ** 2


def _choked_mdot() -> float:
    from sonicrc.core.constants import GAMMA, R_AIR

    g = GAMMA
    return float(
        A_TH * P0 * np.sqrt(g / (R_AIR * T0)) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2 * (g - 1.0)))
    )


def test_subsonic_nozzle_matches_isentropic_area_ratio() -> None:
    """Fully subsonic C-D duct (A* = 0.8): Mach follows isentropic A/A*."""
    a_star = 0.8
    x, a = _duct(100)
    p_b = P0 * float(isentropic_p_ratio(mach_from_area_ratio(A_END / a_star, False)))
    s = solve_duct(x, a, P0, T0, p_back=p_b)
    exact = np.array([mach_from_area_ratio(float(v) / a_star, False) for v in s.area])
    assert np.max(np.abs(s.mach - exact) / exact) < 0.02
    mdot = s.mass_flow
    assert (mdot.max() - mdot.min()) / mdot.mean() < 0.01


def _shock_case(n: int, x_s: float) -> tuple[DuctSolution, float]:
    x, a = _duct(n)
    a_s = A_TH + (A_END - A_TH) * (2.0 * x_s - 1.0) ** 2
    sig = normal_shock(mach_from_area_ratio(a_s / A_TH, True)).p02_p01
    m_e = mach_from_area_ratio(A_END * sig / A_TH, False)
    p_b = P0 * sig * float(isentropic_p_ratio(m_e))
    return solve_duct(x, a, P0, T0, p_back=p_b), x_s


def test_normal_shock_position_within_two_cells() -> None:
    """Shock in the diverging section sits where the analytic A(x_s) relation puts it."""
    n = 200
    s, x_s = _shock_case(n, 0.75)
    i = int(np.argmax(s.p[1:] - s.p[:-1]))
    x_num = 0.5 * (s.x[i] + s.x[i + 1])
    assert abs(x_num - x_s) <= 2.0 / n


def test_mass_conservation_through_shocked_duct() -> None:
    """Inlet and exit mass flow agree to <0.1%; the choked value matches theory."""
    s, _ = _shock_case(200, 0.75)
    m = s.mass_flow
    assert abs(m[-1] - m[0]) / m[0] < 1e-3
    assert m[0] == pytest.approx(_choked_mdot(), rel=5e-3)


def test_supersonic_exit_matches_isentropic() -> None:
    """Back pressure removed: supersonic diverging flow matches isentropic A/A*."""
    x, a = _duct(200)
    s = solve_duct(x, a, P0, T0, p_back=None)
    sel = s.x > 0.6
    exact = np.array([mach_from_area_ratio(float(v) / (0.999 * A_TH), True) for v in s.area[sel]])
    assert np.max(np.abs(s.mach[sel] - exact) / exact) < 0.03
    assert abs(s.mass_flow[-1] - s.mass_flow[0]) / s.mass_flow[0] < 1e-2


def test_area_ratio_helper_consistency() -> None:
    """Sanity check of the analytic helper used above (A/A*(M=2)=1.6875)."""
    assert float(area_ratio(2.0)) == pytest.approx(1.6875, abs=1e-4)
    assert brentq(lambda m: float(area_ratio(m)) - 1.6875, 1.0, 3.0) == pytest.approx(2.0, abs=1e-6)
