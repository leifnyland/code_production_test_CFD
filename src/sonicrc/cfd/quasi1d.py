"""Quasi-1D Euler duct solver (finite volume, HLLC, MUSCL-minmod, local-time-step RK2).

Governs d(A U)/dt + d(A F)/dx = [0, p dA/dx, 0] with U = [rho, rho u, rho E].
Reference: Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics" (HLLC);
Anderson, "Modern Compressible Flow" ch. 7 (quasi-1D nozzle). SI units throughout.
All flux evaluation is vectorised over cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sonicrc.core.constants import GAMMA, R_AIR
from sonicrc.core.gasdynamics import (
    area_ratio,
    isentropic_p_ratio,
    isentropic_t_ratio,
    mach_from_area_ratio,
)

ArrayF = NDArray[np.float64]


@dataclass(frozen=True)
class DuctSolution:
    """Steady quasi-1D duct solution at cell centres (SI)."""

    x: ArrayF  # cell-centre station [m]
    area: ArrayF  # cell-centre area [m^2]
    rho: ArrayF  # density [kg/m^3]
    u: ArrayF  # velocity [m/s]
    p: ArrayF  # static pressure [Pa]
    mach: ArrayF  # Mach number [-]
    mass_flow: ArrayF  # rho u A per cell [kg/s]
    residual: ArrayF  # density-residual history, normalised by first iteration [-]
    iterations: int
    converged: bool


def _minmod(a: ArrayF, b: ArrayF) -> ArrayF:
    """Minmod limiter of two slopes."""
    return np.where(a * b > 0.0, np.where(np.abs(a) < np.abs(b), a, b), 0.0)


def _hllc(
    rl: ArrayF, ul: ArrayF, pl: ArrayF, rr: ArrayF, ur: ArrayF, pr: ArrayF, g: float
) -> ArrayF:
    """HLLC flux [3, n] for left/right primitive states (Toro, sec. 10.4)."""
    cl = np.sqrt(g * pl / rl)
    cr = np.sqrt(g * pr / rr)
    el = pl / (g - 1.0) + 0.5 * rl * ul**2
    er = pr / (g - 1.0) + 0.5 * rr * ur**2
    sl = np.minimum(ul - cl, ur - cr)
    sr = np.maximum(ul + cl, ur + cr)
    sm = (pr - pl + rl * ul * (sl - ul) - rr * ur * (sr - ur)) / (rl * (sl - ul) - rr * (sr - ur))
    fl = np.array([rl * ul, rl * ul**2 + pl, ul * (el + pl)])
    fr = np.array([rr * ur, rr * ur**2 + pr, ur * (er + pr)])
    ql = np.array([rl, rl * ul, el])
    qr = np.array([rr, rr * ur, er])

    def star(r: ArrayF, u: ArrayF, p: ArrayF, e: ArrayF, s: ArrayF) -> ArrayF:
        fac = r * (s - u) / (s - sm)
        return np.array([fac, fac * sm, fac * (e / r + (sm - u) * (sm + p / (r * (s - u))))])

    fsl = fl + sl * (star(rl, ul, pl, el, sl) - ql)
    fsr = fr + sr * (star(rr, ur, pr, er, sr) - qr)
    return np.where(sl >= 0.0, fl, np.where(sm >= 0.0, fsl, np.where(sr > 0.0, fsr, fr)))


def solve_duct(
    x_faces: ArrayF,
    area_faces: ArrayF,
    p0: float,
    T0: float,
    p_back: float | None = None,
    cfl: float = 0.8,
    max_iter: int = 40000,
    tol: float = 1e-8,
    gamma: float = GAMMA,
    gas_constant: float = R_AIR,
) -> DuctSolution:
    """Steady quasi-1D Euler flow in a duct A(x).

    Args:
        x_faces: cell-face stations [m], ascending, length n+1.
        area_faces: duct area at faces [m^2], length n+1.
        p0, T0: inflow total pressure [Pa] and temperature [K] (subsonic inflow).
        p_back: exit static pressure [Pa] imposed when the exit flow is subsonic;
            None extrapolates (supersonic exit).
        cfl: local-time-step CFL number [-].
        max_iter: iteration cap; tol: density-residual drop (relative to iteration 1).
    """
    g = gamma
    xf = np.asarray(x_faces, dtype=np.float64)
    af = np.asarray(area_faces, dtype=np.float64)
    n = xf.size - 1
    dx = np.diff(xf)
    xc = 0.5 * (xf[1:] + xf[:-1])
    ac = 0.5 * (af[1:] + af[:-1])
    dadx = np.diff(af)  # integral of dA over the cell, A dA/dx -> p dA/dx dx = p dA
    vol = ac * dx

    # Initial condition: isentropic profile (subsonic, or choked at the throat) from A(x).
    i_thr = int(np.argmin(ac))
    a_thr = float(ac[i_thr])
    if p_back is None:
        a_star = 0.999 * a_thr
    else:
        m_exit = float(np.sqrt(2.0 / (g - 1.0) * ((p0 / p_back) ** ((g - 1.0) / g) - 1.0)))
        a_star = min(float(ac[-1]) / float(area_ratio(max(m_exit, 1e-3), g)), 0.999 * a_thr)
    m0 = np.array([mach_from_area_ratio(max(float(a) / a_star, 1.0), False, g) for a in ac])
    if p_back is None:
        sup = np.arange(n) > i_thr
        m0[sup] = [mach_from_area_ratio(max(float(a) / a_star, 1.0), True, g) for a in ac[sup]]
    t_loc = T0 * isentropic_t_ratio(m0, g)
    p_loc = p0 * isentropic_p_ratio(m0, g)
    r_loc = p_loc / (gas_constant * t_loc)
    u_loc = m0 * np.sqrt(g * gas_constant * t_loc)
    q = np.empty((3, n))
    q[0] = r_loc
    q[1] = r_loc * u_loc
    q[2] = p_loc / (g - 1.0) + 0.5 * r_loc * u_loc**2

    def prims(qq: ArrayF) -> tuple[ArrayF, ArrayF, ArrayF]:
        r = qq[0]
        u = qq[1] / r
        p = (g - 1.0) * (qq[2] - 0.5 * r * u**2)
        return r, u, p

    def residual_rhs(qq: ArrayF, pb: float | None) -> tuple[ArrayF, ArrayF]:
        r, u, p = prims(qq)
        # Inlet (subsonic): total conditions + outgoing Riemann invariant J- = u - 2c/(g-1).
        c0 = float(np.sqrt(g * p[0] / r[0]))
        kk = 2.0 / (g - 1.0)
        jm = float(u[0]) - kk * c0
        a0sq = g * gas_constant * T0
        ug = (jm + np.sqrt((1.0 + kk) * kk**2 * a0sq - kk * jm**2)) / (1.0 + kk)
        cg = (ug - jm) / kk
        tg = cg**2 / (g * gas_constant)
        pg = p0 * (tg / T0) ** (g / (g - 1.0))
        rg = pg / (gas_constant * tg)
        # Outlet: extrapolate; if subsonic, impose p_back keeping entropy and J+ = u + 2c/(g-1).
        ce = float(np.sqrt(g * p[-1] / r[-1]))
        mach_e = float(u[-1]) / ce
        if pb is None or mach_e >= 1.0:
            pe, re_, ue = float(p[-1]), float(r[-1]), float(u[-1])
        else:
            pe = pb
            re_ = float(r[-1]) * (pe / float(p[-1])) ** (1.0 / g)
            ue = float(u[-1]) + kk * (ce - float(np.sqrt(g * pe / re_)))
        rr_ = np.concatenate(([rg, rg], r, [re_, re_]))
        ur_ = np.concatenate(([ug, ug], u, [ue, ue]))
        pr_ = np.concatenate(([pg, pg], p, [pe, pe]))
        w = np.array([rr_, ur_, pr_])
        d = np.diff(w, axis=1)
        slope = _minmod(d[:, :-1], d[:, 1:])  # for cells 1..N-2 of the padded array
        wl = w[:, 1:-2] + 0.5 * slope[:, :-1]  # left state at faces (n+1)
        wr = w[:, 2:-1] - 0.5 * slope[:, 1:]
        wl[0] = np.maximum(wl[0], 1e-6)
        wr[0] = np.maximum(wr[0], 1e-6)
        wl[2] = np.maximum(wl[2], 1e-3)
        wr[2] = np.maximum(wr[2], 1e-3)
        flux = _hllc(wl[0], wl[1], wl[2], wr[0], wr[1], wr[2], g)
        # Inlet face: exact Euler flux of the characteristic boundary state.
        eg = pg / (g - 1.0) + 0.5 * rg * ug**2
        flux[:, 0] = (rg * ug, rg * ug**2 + pg, ug * (eg + pg))
        if pb is not None and mach_e < 1.0:
            ee = pe / (g - 1.0) + 0.5 * re_ * ue**2
            flux[:, -1] = (re_ * ue, re_ * ue**2 + pe, ue * (ee + pe))
        flux = flux * af
        rhs = -(flux[:, 1:] - flux[:, :-1])
        rhs[1] += p * dadx
        c = np.sqrt(g * p / r)
        dt = cfl * dx / (np.abs(u) + c)
        return rhs / vol, dt

    res0 = None
    hist: list[float] = []
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        pb = p_back
        k1, dt = residual_rhs(q, pb)
        q1 = q + dt * k1
        k2, _ = residual_rhs(q1, pb)
        qn = 0.5 * (q + q1 + dt * k2)
        res = float(np.sqrt(np.mean(((qn[0] - q[0]) / dt) ** 2)))
        q = qn
        if res0 is None:
            res0 = max(res, 1e-300)
        hist.append(res / res0)
        if hist[-1] < tol:
            converged = True
            break
        # Stagnation exit: shock-cell limit cycles plateau the residual (not converged).
        if it % 1000 == 0 and it >= 4000 and min(hist[-1000:]) > 0.9 * min(hist[:-1000]):
            break

    r, u, p = prims(q)
    mach = np.abs(u) / np.sqrt(g * p / r)
    return DuctSolution(
        x=xc,
        area=ac,
        rho=r,
        u=u,
        p=p,
        mach=mach,
        mass_flow=r * u * ac,
        residual=np.array(hist),
        iterations=it,
        converged=converged,
    )
