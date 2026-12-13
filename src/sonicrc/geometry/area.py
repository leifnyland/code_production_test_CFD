"""Mach-plane cut (equivalent-body) area distributions for the supersonic area rule.

The aircraft is cut by planes ``x = x0 + beta*(y*cos(theta) + z*sin(theta))`` with
``beta = sqrt(M^2 - 1)``; ``A(x0, theta)`` is the area of the cut projected normal to the
x-axis (onto the y-z plane).  At M = 1 (beta = 0) the planes are the normal slices.

* Body: the cut region in the y-z plane is ``{rho <= R(x0 + beta*rho*cos(phi - theta))}``;
  its area is integrated by polar quadrature (rays in phi, fine radial grid).  Because the
  body is axisymmetric the result does not depend on ``theta``.
* Wings/fins are thin surfaces: each span element contributes its local section thickness
  at the plane crossing, ``A_w = integral t(X(s), s) ds`` (thickness strips), excluding the
  part inside the body.
* The body and the internal stream tube are continued aft of the base as cylinders (open
  base: the base step itself is *not* wave drag; base drag belongs to the friction build-up).
* The flow-through area is subtracted from the body part, clipped at zero (an inlet whose
  capture area exceeds the local body area has no external body there).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sonicrc.geometry.aircraft import Aircraft
from sonicrc.geometry.body import Body
from sonicrc.geometry.wing import Wing

FloatArray = NDArray[np.float64]

N_PHI = 48  # polar rays over [0, pi] (the cut is symmetric about the flow-plane direction)
N_RHO = 240  # radial cells per ray
N_SPAN = 800  # span strips per wing half


def mach_beta(mach: float) -> float:
    """Prandtl-Glauert-type factor sqrt(M^2 - 1); 0 for M <= 1 (normal slicing) (-)."""
    return float(np.sqrt(max(mach * mach - 1.0, 0.0)))


def _radius_ext(body: Body, x: FloatArray) -> FloatArray:
    """Body radius (m) with the base radius continued as a cylinder for x > length."""
    return body.radius(np.minimum(x, body.length))


def body_cut_area(body: Body, x0: ArrayLike, mach: float) -> FloatArray:
    """Mach-plane cut area (m^2) of the (cylinder-extended) body at plane offsets ``x0`` (m)."""
    return _revolved_cut_area(lambda x: _radius_ext(body, x), body.max_radius(), x0, mach)


def _revolved_cut_area(
    radius: Callable[[FloatArray], FloatArray], r_max: float, x0: ArrayLike, mach: float
) -> FloatArray:
    """Mach-plane cut area (m^2) of a body of revolution with profile ``radius(x)`` (m)."""
    xa = np.atleast_1d(np.asarray(x0, dtype=float))
    beta = mach_beta(mach)
    if beta == 0.0:
        return np.asarray(np.pi * radius(xa) ** 2, dtype=float)
    rmax = 1.001 * r_max
    rho = np.linspace(0.0, rmax, N_RHO + 1)
    phi = (np.arange(N_PHI) + 0.5) * np.pi / N_PHI
    out = np.empty(xa.size)
    for i in range(0, xa.size, 32):  # chunk to bound memory
        xs = xa[i : i + 32, None, None]
        xx = xs + beta * rho[None, None, :] * np.cos(phi)[None, :, None]
        g = radius(xx) - rho[None, None, :]
        ga, gb = g[..., :-1], g[..., 1:]
        # fraction of each radial cell inside the body (linear crossing of g = R - rho)
        both = (ga >= 0) & (gb >= 0)
        mixed = (ga >= 0) != (gb >= 0)
        denom = np.where(mixed, np.abs(ga) + np.abs(gb), 1.0)
        frac = np.where(both, 1.0, np.where(mixed, np.maximum(ga, gb) / denom, 0.0))
        w = 0.5 * (rho[1:] ** 2 - rho[:-1] ** 2)  # int rho d rho over each cell
        out[i : i + 32] = 2.0 * (np.pi / N_PHI) * np.sum(frac * w, axis=(1, 2))
    return out


def flow_through_area(aircraft: Aircraft, x0: ArrayLike) -> FloatArray:
    """Internal stream-tube area (m^2) at ``x0`` (m); exit area continued aft (jet)."""
    ft = aircraft.flow_through
    xa = np.atleast_1d(np.asarray(x0, dtype=float))
    return np.where(xa > ft.exit_x, ft.exit_area, ft.area(xa))


def wing_cut_area(
    wing: Wing, body: Body, x0: ArrayLike, mach: float, theta: float, n_span: int = N_SPAN
) -> FloatArray:
    """Thickness-strip cut area (m^2) of one surface outside the body (both halves)."""
    xa = np.atleast_1d(np.asarray(x0, dtype=float))
    beta = mach_beta(mach)
    s = (np.arange(n_span) + 0.5) * wing.semi_span / n_span  # midpoint rule, m from root
    ds = wing.semi_span / n_span
    total = np.zeros(xa.size)
    ct, st = np.cos(theta), np.sin(theta)
    signs = (1.0,) if wing.vertical else (1.0, -1.0)
    for sg in signs:
        if wing.vertical:
            y_pt, z_pt, y_arg = np.full_like(s, wing.y_root), wing.z + s, s
        else:
            y_pt, z_pt = sg * (wing.y_root + s), np.full_like(s, wing.z)
            y_arg = y_pt
        xx = xa[:, None] + beta * (y_pt * ct + z_pt * st)[None, :]
        t = wing.thickness(xx, np.broadcast_to(y_arg, xx.shape))
        outside = np.hypot(y_pt, z_pt)[None, :] > _radius_ext(body, xx)
        total += np.sum(t * outside, axis=1) * ds
    return total


def flow_through_cut_area(aircraft: Aircraft, x0: ArrayLike, mach: float) -> FloatArray:
    """Mach-plane cut area (m^2) of the stream tube, modelled as a body of revolution."""
    ft = aircraft.flow_through

    def radius(x: FloatArray) -> FloatArray:
        return np.sqrt(np.where(x > ft.exit_x, ft.exit_area, ft.area(x)) / np.pi)

    r_max = float(np.sqrt(max(ft.inlet_area, ft.exit_area) / np.pi))
    return _revolved_cut_area(radius, r_max, x0, mach)


def net_body_area(aircraft: Aircraft, x0: ArrayLike, mach: float) -> FloatArray:
    """Body cut area minus the stream-tube cut (tilted like the body), clipped at 0 (m^2)."""
    xa = np.atleast_1d(np.asarray(x0, dtype=float))
    net = body_cut_area(aircraft.body, xa, mach) - flow_through_cut_area(aircraft, xa, mach)
    return np.maximum(net, 0.0)


def wings_cut_area(aircraft: Aircraft, x0: ArrayLike, mach: float, theta: float) -> FloatArray:
    """Sum of thickness-strip cut areas (m^2) of all lifting surfaces."""
    xa = np.atleast_1d(np.asarray(x0, dtype=float))
    out = np.zeros(xa.size)
    for w in aircraft.wings:
        out += wing_cut_area(w, aircraft.body, xa, mach, theta)
    return out


def mach_plane_area(aircraft: Aircraft, x0: ArrayLike, mach: float, theta: float) -> FloatArray:
    """External Mach-plane cut area (m^2) at offsets ``x0`` (m), roll angle ``theta`` (rad)."""
    xa = np.atleast_1d(np.asarray(x0, dtype=float))
    return net_body_area(aircraft, xa, mach) + wings_cut_area(aircraft, xa, mach, theta)
