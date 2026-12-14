"""Axisymmetric finite-volume Euler solver for bodies of revolution (Mach > 1).

Per-radian conservative form on a structured (x, r) grid from ``cfd.grid``:
``V dU/dt = -sum_faces r_f F.n l + p A e_r`` with U = (rho, rho u, rho v, rho E), where
``V = A r_c`` and the 2-D cell area ``A`` is computed from the very same face vectors, so the
pressure source cancels the flux sum exactly and a uniform stream is preserved to round-off.
HLLC fluxes, MUSCL (van Albada) primitive reconstruction, SSP-RK3 with local time stepping,
slip wall, characteristic far field and supersonic extrapolation outflow.
The solver is nondimensional (rho_inf = a_inf = 1); Cp and D/q are independent of that scaling.
Arrays inside the solver have shape (4, ni + 4, nj + 4) with two ghost layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sonicrc.cfd.grid import AxisymGrid
from sonicrc.core.constants import GAMMA

FloatArray = NDArray[np.float64]
_G = 2  # ghost layers


@dataclass(frozen=True)
class Metrics:
    """Face vectors scaled by mid-face radius (per radian), cell volumes and wall data."""

    si: FloatArray  # (2, ni+1, nj) i-face vector r_f*(dr, -dx), points +x
    sj: FloatArray  # (2, ni, nj+1) j-face vector r_f*(-dr, dx), points +r
    vol: FloatArray  # (ni, nj) per-radian volume
    area: FloatArray  # (ni, nj) 2-D area from the face-vector sum
    nwall: FloatArray  # (2, ni) unit wall normal pointing into the fluid
    nfar: FloatArray  # (2, ni) unit outer-boundary normal pointing out of the domain
    x_wall: FloatArray  # (ni,) wall face centres
    dr_wall: FloatArray  # (ni,) wall face dr
    r_wall: FloatArray  # (ni,) wall face mid radius


def build_metrics(g: AxisymGrid) -> Metrics:
    """Compute face vectors and cell volumes for ``g``."""
    x, r = g.x, g.r
    dxi = x[:, 1:] - x[:, :-1]
    dri = r[:, 1:] - r[:, :-1]
    rmi = 0.5 * (r[:, 1:] + r[:, :-1])
    si = np.stack([rmi * dri, -rmi * dxi])
    dxj = x[1:, :] - x[:-1, :]
    drj = r[1:, :] - r[:-1, :]
    rmj = 0.5 * (r[1:, :] + r[:-1, :])
    sj = np.stack([-rmj * drj, rmj * dxj])
    area = (si[1, 1:, :] - si[1, :-1, :]) + (sj[1, :, 1:] - sj[1, :, :-1])
    rc = 0.25 * (r[:-1, :-1] + r[1:, :-1] + r[1:, 1:] + r[:-1, 1:])
    vol = area * rc
    nw = np.stack([-drj[:, 0], dxj[:, 0]])
    nw = nw / np.hypot(nw[0], nw[1])
    nf = np.stack([-drj[:, -1], dxj[:, -1]])
    nf = nf / np.hypot(nf[0], nf[1])
    return Metrics(
        si=si, sj=sj, vol=vol, area=area, nwall=nw, nfar=nf,
        x_wall=0.5 * (x[1:, 0] + x[:-1, 0]), dr_wall=drj[:, 0], r_wall=rmj[:, 0],
    )  # fmt: skip


# ----------------------------------------------------------------------------- gas helpers
def freestream_state(mach: float, gamma: float = GAMMA) -> FloatArray:
    """Nondimensional freestream conservative state (rho = a = 1, flow along +x)."""
    p = 1.0 / gamma
    return np.array([1.0, mach, 0.0, p / (gamma - 1.0) + 0.5 * mach**2])


def _to_prim(u: FloatArray, gamma: float) -> FloatArray:
    rho = u[0]
    vx = u[1] / rho
    vr = u[2] / rho
    p = (gamma - 1.0) * (u[3] - 0.5 * rho * (vx * vx + vr * vr))
    return np.stack([rho, vx, vr, p])


def _to_cons(w: FloatArray, gamma: float) -> FloatArray:
    rho, vx, vr, p = w
    return np.stack([rho, rho * vx, rho * vr, p / (gamma - 1.0) + 0.5 * rho * (vx * vx + vr * vr)])


def _hllc(
    wl: FloatArray, wr: FloatArray, n: FloatArray, gamma: float
) -> tuple[FloatArray, FloatArray]:
    """HLLC flux per unit area (4, ...) and max wave speed for unit normals ``n`` (2, ...)."""
    nx, nr = n
    rl, ul, vl, pl = wl
    rr, ur, vr_, pr = wr
    unl = ul * nx + vl * nr
    unr = ur * nx + vr_ * nr
    al = np.sqrt(gamma * pl / rl)
    ar = np.sqrt(gamma * pr / rr)
    el = pl / (gamma - 1.0) + 0.5 * rl * (ul * ul + vl * vl)
    er = pr / (gamma - 1.0) + 0.5 * rr * (ur * ur + vr_ * vr_)
    hl = (el + pl) / rl
    hr = (er + pr) / rr
    sl_, sr_ = np.sqrt(rl), np.sqrt(rr)
    wgt = 1.0 / (sl_ + sr_)
    ut = (sl_ * ul + sr_ * ur) * wgt
    vt = (sl_ * vl + sr_ * vr_) * wgt
    ht = (sl_ * hl + sr_ * hr) * wgt
    at = np.sqrt(np.maximum((gamma - 1.0) * (ht - 0.5 * (ut * ut + vt * vt)), 1e-12))
    unt = ut * nx + vt * nr
    sl = np.minimum(unl - al, unt - at)
    sr = np.maximum(unr + ar, unt + at)
    dl = rl * (sl - unl)
    dr_ = rr * (sr - unr)
    ss = (pr - pl + unl * dl - unr * dr_) / (dl - dr_)

    def flux(r_: FloatArray, u_: FloatArray, v_: FloatArray, p_: FloatArray, un: FloatArray,
             e_: FloatArray) -> FloatArray:  # fmt: skip
        return np.stack([r_ * un, r_ * u_ * un + p_ * nx, r_ * v_ * un + p_ * nr, (e_ + p_) * un])

    def star(r_: FloatArray, u_: FloatArray, v_: FloatArray, p_: FloatArray, un: FloatArray,
             e_: FloatArray, s: FloatArray) -> FloatArray:  # fmt: skip
        f = r_ * (s - un) / (s - ss)
        return np.stack([
            f,
            f * (u_ + (ss - un) * nx),
            f * (v_ + (ss - un) * nr),
            f * (e_ / r_ + (ss - un) * (ss + p_ / (r_ * (s - un)))),
        ])  # fmt: skip

    fl = flux(rl, ul, vl, pl, unl, el)
    fr = flux(rr, ur, vr_, pr, unr, er)
    ql = np.stack([rl, rl * ul, rl * vl, el])
    qr = np.stack([rr, rr * ur, rr * vr_, er])
    fsl = fl + sl * (star(rl, ul, vl, pl, unl, el, sl) - ql)
    fsr = fr + sr * (star(rr, ur, vr_, pr, unr, er, sr) - qr)
    out = np.where(sl >= 0, fl, np.where(ss >= 0, fsl, np.where(sr > 0, fsr, fr)))
    return out, np.maximum(np.abs(unl) + al, np.abs(unr) + ar)


def _reconstruct(w: FloatArray, axis: int, eps: FloatArray) -> tuple[FloatArray, FloatArray]:
    """MUSCL left/right face states along ``axis`` (1 or 2) with van Albada limiting."""
    if axis == 2:
        w = np.swapaxes(w[:, _G:-_G, :], 1, 2)
    else:
        w = w[:, :, _G:-_G]
    d = w[:, 1:] - w[:, :-1]  # (n+3)
    a = d[:, :-2]
    b = d[:, 1:-1]
    c = d[:, 2:]

    def va(p: FloatArray, q: FloatArray) -> FloatArray:
        return (p * (q * q + eps) + q * (p * p + eps)) / (p * p + q * q + 2.0 * eps)

    wl = w[:, 1:-2] + 0.5 * va(a, b)
    wr = w[:, 2:-1] - 0.5 * va(b, c)
    if axis == 2:
        return np.swapaxes(wl, 1, 2), np.swapaxes(wr, 1, 2)
    return wl, wr


@dataclass(frozen=True)
class _Setup:
    g: AxisymGrid
    m: Metrics
    gamma: float
    winf: FloatArray
    uinf: FloatArray


def _fill_ghosts(up: FloatArray, s: _Setup) -> None:
    """Fill the four boundary ghost strips of ``up`` in place."""
    gm = s.gamma
    uinf = s.uinf[:, None]
    ni, nj = s.g.ni, s.g.nj
    sj = slice(_G, _G + nj)
    si = slice(_G, _G + ni)
    # inflow / outflow
    up[:, :_G, sj] = uinf[:, :, None]
    up[:, _G + ni :, sj] = up[:, _G + ni - 1 : _G + ni, sj]
    # slip wall: mirror normal velocity of the first two interior cells
    nw = s.m.nwall
    for k in range(_G):
        src = up[:, si, _G + k]
        w = _to_prim(src, gm)
        vn = w[1] * nw[0] + w[2] * nw[1]
        w[1] = w[1] - 2.0 * vn * nw[0]
        w[2] = w[2] - 2.0 * vn * nw[1]
        up[:, si, _G - 1 - k] = _to_cons(w, gm)
    # characteristic far field
    wi = _to_prim(up[:, si, _G + nj - 1], gm)
    n = s.m.nfar
    un = wi[1] * n[0] + wi[2] * n[1]
    a = np.sqrt(gm * wi[3] / wi[0])
    winf = s.winf
    unf = winf[1] * n[0] + winf[2] * n[1]
    af = np.sqrt(gm * winf[3] / winf[0])
    rp = un + 2.0 * a / (gm - 1.0)
    rm = unf - 2.0 * af / (gm - 1.0)
    unb = 0.5 * (rp + rm)
    ab = 0.25 * (gm - 1.0) * (rp - rm)
    # entropy / tangential velocity from interior (outflow) or freestream (inflow)
    s_ent = np.where(unb > 0.0, wi[3] / wi[0] ** gm, winf[3] / winf[0] ** gm)
    tx = np.where(unb > 0.0, wi[1] - un * n[0], winf[1] - unf * n[0])
    tr = np.where(unb > 0.0, wi[2] - un * n[1], winf[2] - unf * n[1])
    rho_b = (ab * ab / (gm * s_ent)) ** (1.0 / (gm - 1.0))
    wb = np.stack([rho_b, tx + unb * n[0], tr + unb * n[1], rho_b * ab * ab / gm])
    # supersonic normal speed: pure extrapolation (out) or freestream (in)
    sup_out = un > a
    sup_in = un < -a
    wb = np.where(sup_out, wi, np.where(sup_in, winf[:, None], wb))
    cb = _to_cons(wb, gm)
    for k in range(_G):
        up[:, si, _G + nj + k] = cb


def _residual(up: FloatArray, s: _Setup) -> tuple[FloatArray, FloatArray]:
    """Return (dU/dt, spectral-radius sum) for the interior; ghosts must be filled."""
    gm, m = s.gamma, s.m
    w = _to_prim(up, gm)
    eps = (1e-3 * np.array([1.0, 1.0, 1.0, 1.0 / gm])).reshape(4, 1, 1) ** 2

    wl, wr = _reconstruct(w, 1, eps)
    mag_i = np.hypot(m.si[0], m.si[1])
    ni_hat = m.si / mag_i
    fi, lam_i = _hllc(wl, wr, ni_hat, gm)
    fi = fi * mag_i

    wl, wr = _reconstruct(w, 2, eps)
    mag_j = np.hypot(m.sj[0], m.sj[1])
    nj_hat = m.sj / mag_j
    fj, lam_j = _hllc(wl, wr, nj_hat, gm)
    fj = fj * mag_j

    net = (fi[:, 1:, :] - fi[:, :-1, :]) + (fj[:, :, 1:] - fj[:, :, :-1])
    p = w[3, _G:-_G, _G:-_G]
    net[2] -= p * m.area
    rhs = -net / m.vol
    lam = 0.5 * (lam_i[1:, :] * mag_i[1:, :] + lam_i[:-1, :] * mag_i[:-1, :]) + 0.5 * (
        lam_j[:, 1:] * mag_j[:, 1:] + lam_j[:, :-1] * mag_j[:, :-1]
    )
    return rhs, lam


@dataclass(frozen=True)
class AxisymResult:
    """Solution and diagnostics of an axisymmetric Euler run (nondimensional Cp, D/q in m^2)."""

    grid: AxisymGrid
    u: FloatArray  # (4, ni, nj) conservative state, rho_inf = a_inf = 1
    x_wall: FloatArray  # [m] wall-face centres
    cp_wall: FloatArray  # [-] surface pressure coefficient at x_wall
    drag_over_q: float  # [m^2] forebody pressure drag / q_inf (nose to x = L, no base)
    residuals: FloatArray  # L2 norm of d(rho)/dt per iteration
    iterations: int
    mach: float

    @property
    def residual_drop_orders(self) -> float:
        """Orders of magnitude between the peak and final residual."""
        return float(np.log10(self.residuals.max() / self.residuals[-1]))


def solve_axisym(
    grid: AxisymGrid,
    mach: float,
    gamma: float = GAMMA,
    max_iter: int = 4000,
    cfl: float = 1.0,
    tol_orders: float = 5.0,
    u0: FloatArray | None = None,
) -> AxisymResult:
    """Steady axisymmetric Euler solution at ``mach`` (> 1) around the body of ``grid``.

    Stops when the density residual drops ``tol_orders`` below its peak or after ``max_iter``.
    """
    if mach <= 1.0:
        raise ValueError("axisymmetric solver supports supersonic Mach only")
    m = build_metrics(grid)
    uinf = freestream_state(mach, gamma)
    s = _Setup(grid, m, gamma, _to_prim(uinf, gamma), uinf)
    ni, nj = grid.ni, grid.nj
    up = np.empty((4, ni + 2 * _G, nj + 2 * _G))
    up[:] = uinf[:, None, None]
    if u0 is not None:
        up[:, _G:-_G, _G:-_G] = u0
    hist: list[float] = []
    inner = (slice(None), slice(_G, -_G), slice(_G, -_G))
    for _ in range(max_iter):
        _fill_ghosts(up, s)
        r0, lam = _residual(up, s)
        dt = cfl * m.vol / lam
        hist.append(float(np.sqrt(np.mean(r0[0] ** 2))))
        if hist[-1] < max(hist) * 10.0**-tol_orders:
            break
        u0_ = up[inner].copy()
        up[inner] = u0_ + dt * r0
        _fill_ghosts(up, s)
        r1, _ = _residual(up, s)
        up[inner] = 0.75 * u0_ + 0.25 * (up[inner] + dt * r1)
        _fill_ghosts(up, s)
        r2, _ = _residual(up, s)
        up[inner] = (u0_ + 2.0 * (up[inner] + dt * r2)) / 3.0
    _fill_ghosts(up, s)
    w = _to_prim(up, gamma)
    pinf = 1.0 / gamma
    qinf = 0.5 * gamma * pinf * mach**2
    # wall pressure: linear extrapolation from the first two cells to the wall face
    p0 = w[3, _G:-_G, _G]
    p1 = w[3, _G:-_G, _G + 1]
    pw = 1.5 * p0 - 0.5 * p1
    cp = (pw - pinf) / qinf
    drag = float(np.sum((pw - pinf) * m.dr_wall * 2.0 * np.pi * m.r_wall) / qinf)
    return AxisymResult(
        grid=grid,
        u=up[inner].copy(),
        x_wall=m.x_wall,
        cp_wall=cp,
        drag_over_q=drag,
        residuals=np.asarray(hist),
        iterations=len(hist),
        mach=mach,
    )
