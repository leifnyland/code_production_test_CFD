"""Tests for the axisymmetric Euler solver and grid generator.

Reference: Taylor-Maccoll exact conical flow (core.gasdynamics.taylor_maccoll; Anderson,
Modern Compressible Flow, ch. 10) for cone surface Cp; uniform flow must be preserved exactly.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from sonicrc.cfd.axisym import (
    _G,
    _fill_ghosts,
    _residual,
    _Setup,
    _to_prim,
    build_metrics,
    freestream_state,
    solve_axisym,
)
from sonicrc.cfd.grid import generate_grid
from sonicrc.core.constants import GAMMA
from sonicrc.core.gasdynamics import taylor_maccoll
from sonicrc.geometry.body import Body


def _cone_grid(deg: float, ni: int, nj: int, length: float = 1.0):
    t = math.tan(math.radians(deg))
    return generate_grid(lambda x: t * np.asarray(x), ni, nj, length=length)


def test_grid_layout_and_wall() -> None:
    body = Body.von_karman(2.0, 0.2)
    g = generate_grid(body, 20, 10)
    assert g.x.shape == g.r.shape == (21, 11)
    assert np.allclose(g.r[:, 0], body.radius(g.x[:, 0]))
    assert np.allclose(g.r[:, -1] - g.r[:, 0], 1.2 * 2.0)
    assert np.all(np.diff(g.r, axis=1) > 0)
    m = build_metrics(g)
    assert np.all(m.area > 0) and np.all(m.vol > 0)


def test_freestream_preserved() -> None:
    """Uniform flow gives zero residual on a curved grid (axisymmetric source consistent)."""
    g = generate_grid(Body.sears_haack(2.0, r_max=0.15), 30, 16)
    m = build_metrics(g)
    uinf = freestream_state(2.0)
    s = _Setup(g, m, GAMMA, _to_prim(uinf, GAMMA), uinf)
    up = np.empty((4, g.ni + 2 * _G, g.nj + 2 * _G))
    up[:] = uinf[:, None, None]
    rhs, lam = _residual(up, s)
    assert np.max(np.abs(rhs)) < 1e-11
    assert np.all(lam > 0)
    _fill_ghosts(up, s)  # smoke: BC fill leaves uniform far-field/inflow intact
    assert np.all(np.isfinite(up))


def test_smoke_cone_fast() -> None:
    t0 = time.perf_counter()
    res = solve_axisym(_cone_grid(10.0, 48, 32), 2.0, max_iter=600, tol_orders=2.0)
    assert time.perf_counter() - t0 < 10.0
    tm = taylor_maccoll(2.0, math.radians(10.0))
    cp = float(np.mean(res.cp_wall[len(res.cp_wall) // 2 :]))
    assert abs(cp - tm.surface_cp) / tm.surface_cp < 0.10
    assert np.all(np.isfinite(res.u))


@pytest.mark.slow
@pytest.mark.parametrize("deg", [10.0, 15.0])
def test_cone_cp_vs_taylor_maccoll(deg: float) -> None:
    t0 = time.perf_counter()
    res = solve_axisym(_cone_grid(deg, 120, 60), 2.0, max_iter=6000, tol_orders=4.0)
    elapsed = time.perf_counter() - t0
    tm = taylor_maccoll(2.0, math.radians(deg))
    sel = res.x_wall > 0.4
    err = np.abs(res.cp_wall[sel] / tm.surface_cp - 1.0)
    print(f"cone {deg}: max Cp err {err.max():.4f}, iters {res.iterations}, {elapsed:.1f}s")
    assert err.max() < 0.05
    assert res.residual_drop_orders >= 3.0
    assert elapsed < 60.0
    # forebody pressure drag: D/q = Cp * pi R^2
    r_base = math.tan(math.radians(deg))
    assert res.drag_over_q == pytest.approx(tm.surface_cp * math.pi * r_base**2, rel=0.05)
