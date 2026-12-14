"""Area-rule body shaping: minimise Harris wave drag over aft-body radius control points.

The body radius is PCHIP-interpolated through fixed stations forward of ``x_start`` and
``n_ctrl`` design stations from ``x_start`` to the tail.  SLSQP minimises D/q at a given Mach
subject to (i) r(x) >= an internal envelope (engine case + wall, tailpipe + wall; user
overridable as ``(x, r_min)`` points, linearly interpolated), (ii) body volume >= ``v_min``,
(iii) a slope limit between control points, plus a small curvature penalty for smoothness.
Length and the nose are fixed.  The search uses a cheap objective (few roll angles, coarse
span strips, coarse x grid, stream-tube cut cached); results are re-evaluated with the full
``harris_wave_drag``.  Drag in newtons = D/q * q (ISA at ``altitude_m``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline
from scipy.optimize import Bounds, minimize

from sonicrc.aero import wave_drag as _wd
from sonicrc.aero.wave_drag import (
    _r_extent,
    _x_end,
    equivalent_sears_haack,
    harris_wave_drag,
    wave_drag_area,
)
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.geometry.aircraft import Aircraft
from sonicrc.geometry.area import (
    body_cut_area,
    flow_through_cut_area,
    mach_beta,
    wing_cut_area,
    wings_cut_area,
)
from sonicrc.geometry.body import Body
from sonicrc.propulsion.data import resolve_engine

FloatArray = NDArray[np.float64]
Envelope = Sequence[tuple[float, float]]

ENGINE_WALL_M = 0.005  # case + bay wall around the engine (m)
TAILPIPE_WALL_M = 0.003  # skin around the tailpipe (m)
ENGINE_X0, ENGINE_X1 = 1.65, 2.0  # assumed engine-case extent (m)
SLOPE_MAX = 0.30  # max |dr/dx| between control points (-)
SMOOTH_WEIGHT = 1e-3  # curvature penalty weight (r in units of max baseline radius)


@dataclass(frozen=True)
class AreaRuleResult:
    """Optimised aircraft and before/after metrics (drag in N at ``mach``, ISA ``altitude_m``)."""

    aircraft: Aircraft
    mach: float
    q: float  # dynamic pressure (Pa)
    drag_before_n: float
    drag_after_n: float
    drag_start_n: float  # envelope-feasible starting body (baseline clipped up to envelope)
    sears_haack_n: float  # Sears-Haack floor, same length and net external volume as optimised
    volume_before: float  # body volume (m^3)
    volume_after: float
    x_ctrl: FloatArray  # design stations (m)
    r_before: FloatArray  # radii at the design stations before / after (m)
    r_after: FloatArray
    x_area: FloatArray  # plane offsets for the area curves (m)
    s_before: FloatArray  # roll-averaged Mach-plane cut area (m^2)
    s_after: FloatArray
    success: bool
    n_iter: int
    # per-Mach D/q (m^2) before / after, keyed by Mach (multi-point set; single entry otherwise)
    dq_before: dict[float, float] = field(default_factory=dict)
    dq_after: dict[float, float] = field(default_factory=dict)


DEFAULT_MACHS: dict[float, float] = {1.0: 0.4, 1.04: 0.3, 1.1: 0.2, 1.2: 0.1}


def default_envelope(aircraft: Aircraft) -> list[tuple[float, float]]:
    """Minimum-radius points (x m, r m): engine case + wall, then tailpipe + wall to the tail."""
    eng, _ = resolve_engine(aircraft.engine_name)
    r_eng = 0.5 * eng.diameter_m + ENGINE_WALL_M
    r_tp = 0.5 * eng.tailpipe_diameter_m + TAILPIPE_WALL_M
    ln = aircraft.body.length
    return [
        (0.0, 0.0),
        (ENGINE_X0 - 0.05, 0.0),
        (ENGINE_X0, r_eng),
        (ENGINE_X1, r_eng),
        (ENGINE_X1 + 0.05, r_tp),
        (ln, r_tp),
    ]


def _env_at(envelope: Envelope, x: FloatArray) -> FloatArray:
    pts = sorted(envelope)
    xs = np.array([p[0] for p in pts])
    rs = np.array([p[1] for p in pts])
    return np.asarray(np.interp(x, xs, rs, left=0.0, right=rs[-1]), dtype=float)


def _build_body(base: Body, x_ctrl: FloatArray, r_ctrl: FloatArray, x_start: float) -> Body:
    """Body with fixed baseline stations forward of ``x_start`` and design radii aft."""
    xi_fixed = [xi for xi in base.x_over_l if xi * base.length < x_start - 1e-9]
    r_fixed = [float(base.radius(xi * base.length)) for xi in xi_fixed]
    xi = tuple(xi_fixed) + tuple(float(v) / base.length for v in x_ctrl)
    rr = tuple(r_fixed) + tuple(float(v) for v in r_ctrl)
    xi = (*xi[:-1], 1.0)
    return Body(base.length, xi, rr)


class _FastDrag:
    """Cheap D/q evaluator for a body-only change (wings, stream tube, grid fixed)."""

    def __init__(
        self, ac: Aircraft, mach: float, n_theta: int, n_x: int, n_span: int, n_modes: int
    ) -> None:
        self.ac, self.mach, self.n_span, self.n_modes = ac, mach, n_span, n_modes
        beta = mach_beta(mach)
        reach = beta * _r_extent(ac)
        self.x = np.linspace(-reach, _x_end(ac) + reach, n_x)
        self.theta = (
            np.zeros(1)
            if beta == 0.0
            else (np.arange(n_theta) + 0.5) * np.pi / n_theta - 0.5 * np.pi
        )
        self.ft = flow_through_cut_area(ac, self.x, mach)

    def __call__(self, body: Body) -> float:
        ac = replace(self.ac, body=body)
        net = np.maximum(body_cut_area(body, self.x, self.mach) - self.ft, 0.0)
        vals = []
        for th in self.theta:
            wing = np.zeros_like(self.x)
            for w in ac.wings:
                wing += wing_cut_area(w, body, self.x, self.mach, float(th), self.n_span)
            vals.append(wave_drag_area(self.x, net + wing, self.n_modes))
        return float(np.mean(vals))


def optimize_body(
    aircraft: Aircraft,
    mach: float = 1.04,
    altitude_m: float = 0.0,
    x_start: float = 1.0,
    n_ctrl: int | None = None,
    envelope: Envelope | None = None,
    v_min: float | None = None,
    r_max: float | None = None,
    r_tail: float | None = None,
    r_min_frac: float = 0.6,
    max_iter: int = 40,
    slope_max: float = SLOPE_MAX,
    stages: Sequence[tuple[int, int, int, int]] = ((4, 121, 120, 60), (8, 161, 300, 90)),
    method: str = "qp",
    n_x: int = 201,
    n_theta: int = 16,
    n_iter_lin: int = 2,
    machs: Sequence[float] | None = None,
    weights: Sequence[float] | None = None,
    smooth: float = 1e-3,
) -> AreaRuleResult:
    """Minimise wave drag over aft body shape; returns the updated Aircraft and curves.

    Multi-point (``method="qp"`` only): ``machs`` with ``weights`` (default equal; normalised)
    minimises sum_k w_k * (D/q)_k / (D/q)_k,start, a sum of convex quadratics, so still convex.
    ``mach`` is then only the reported/primary Mach (``drag_*_n`` are at ``mach``; per-Mach
    values are in ``dq_before``/``dq_after``).  ``machs=None`` is the single-point call at
    ``mach``.  ``smooth`` weights the second-difference curvature penalty on node areas.
    Use ``DEFAULT_MACHS`` for a robust transonic set.

    ``method="qp"`` (default): convex QP in the body areas at ``n_ctrl`` (default 60) nodes,
    linearised about the current body (``n_iter_lin`` re-linearisations; ``n_x``/``n_theta``
    set the Harris grid); global optimum of the linearised problem.  ``method="slsqp"``: v1
    SLSQP on ``n_ctrl`` (default 12) radii (``slope_max``, ``stages``, ``max_iter`` apply).

    ``envelope``: (x, r_min) points in m (default: engine + tailpipe); ``v_min``: body volume
    floor in m^3 (default: baseline volume); ``slope_max``: max |dr/dx| (-); ``r_max``: radius
    cap (default 1.3 x baseline max); ``r_min_frac``: radius floor as a fraction of
    the starting radius (keeps the search near the baseline); ``r_tail``: fixed base radius
    (default: baseline; an open-base tail would otherwise flare, which theory rewards).
    ``stages``: (n_theta, n_x, n_span, n_modes) of successive objective fidelities.
    """
    if method == "qp":
        if machs is None:
            mset = {float(mach): 1.0}
        else:
            w = [1.0] * len(machs) if weights is None else [float(v) for v in weights]
            if len(w) != len(machs) or min(w) < 0.0 or sum(w) <= 0.0:
                raise ValueError("weights must match machs, be >= 0 and not all zero")
            mset = {float(m): v / sum(w) for m, v in zip(machs, w, strict=True)}
        return _optimize_qp(
            aircraft, mach, altitude_m, x_start, 60 if n_ctrl is None else n_ctrl, envelope,
            v_min, r_max, r_tail, r_min_frac, n_x, n_theta, n_iter_lin, mset, smooth,
        )  # fmt: skip
    if machs is not None:
        raise ValueError("multi-Mach (machs=...) requires method='qp'")
    if method != "slsqp":
        raise ValueError("method must be 'qp' or 'slsqp'")
    n_ctrl = 12 if n_ctrl is None else n_ctrl
    base = aircraft.body
    ln = base.length
    env = list(envelope) if envelope is not None else default_envelope(aircraft)
    v_floor = base.volume() if v_min is None else float(v_min)
    cap = 1.3 * base.max_radius() if r_max is None else float(r_max)
    x_ctrl = np.linspace(x_start, ln, n_ctrl)
    r0 = np.maximum(np.asarray(base.radius(x_ctrl), dtype=float), 0.0)
    # node floor = envelope maximum over the neighbouring intervals, so the PCHIP curve (which
    # stays within its node values) can never dip below the envelope between nodes
    r_lo = np.array(
        [
            float(
                np.max(
                    _env_at(
                        env, np.linspace(x_ctrl[max(i - 1, 0)], x_ctrl[min(i + 1, n_ctrl - 1)], 40)
                    )
                )
            )
            for i in range(n_ctrl)
        ]
    )
    r0[-1] = max(float(base.radius(ln)) if r_tail is None else float(r_tail), 0.0)
    r_lo = np.maximum(r_lo, r_min_frac * r0)
    r_lo[-1] = r0[-1]
    r_hi = np.full(n_ctrl, cap)
    r_hi[-1] = r0[-1]
    x_dense = np.linspace(x_start, ln, 6 * n_ctrl)
    env_dense = _env_at(env, x_dense)
    scale = float(np.max(r0))
    dx = np.diff(x_ctrl)

    def body_of(z: FloatArray) -> Body:
        return _build_body(base, x_ctrl, np.maximum(z, 0.0) * scale, x_start)

    cons = [
        {"type": "ineq", "fun": lambda z: (body_of(z).radius(x_dense) - env_dense) / scale},
        {"type": "ineq", "fun": lambda z: (body_of(z).volume() - v_floor) / v_floor},
        {"type": "ineq", "fun": lambda z: slope_max - np.abs(np.diff(z * scale) / dx)},
    ]
    z = np.clip(r0, r_lo, r_hi) / scale
    for _ in range(8):  # make the start volume-feasible by inflating the free radii
        v_now = body_of(z).volume()
        if v_now >= v_floor:
            break
        z = np.clip(z * np.sqrt(v_floor / v_now) * 1.001, r_lo / scale, r_hi / scale)
    z_start = z.copy()
    n_it = 0
    ok = True

    def feasible(zz: FloatArray) -> bool:
        return all(float(np.min(c["fun"](zz))) >= -1e-4 for c in cons)  # type: ignore[operator]

    for n_theta, n_x, n_span, n_modes in stages:
        fast = _FastDrag(aircraft, mach, n_theta, n_x, n_span, n_modes)
        ref = fast(base)
        best: dict[str, Any] = {"f": np.inf, "z": z.copy()}

        def obj(
            zz: FloatArray, fast: _FastDrag = fast, ref: float = ref, best: dict[str, Any] = best
        ) -> float:
            d2 = np.diff(zz, 2)
            f = fast(body_of(zz)) / ref + SMOOTH_WEIGHT * float(np.sum(d2**2))
            if f < best["f"] and feasible(zz):  # keep the best feasible iterate seen
                best["f"], best["z"] = f, zz.copy()
            return float(f)

        obj(z)
        res = minimize(
            obj,
            z,
            method="SLSQP",
            bounds=[
                (float(lo) / scale, float(hi) / scale) for lo, hi in zip(r_lo, r_hi, strict=True)
            ],
            constraints=cons,
            options={"maxiter": max_iter, "ftol": 1e-10, "eps": 1e-5},
        )
        z, n_it, ok = np.asarray(best["z"], dtype=float), n_it + int(res.nit), bool(res.success)
    start = body_of(z_start)
    return _package(aircraft, body_of(z), start, mach, altitude_m, x_ctrl, r0, z * scale, ok, n_it)


def _package(
    aircraft: Aircraft,
    body: Body,
    start: Body,
    mach: float,
    altitude_m: float,
    x_ctrl: FloatArray,
    r_before: FloatArray,
    r_after: FloatArray,
    ok: bool,
    n_it: int,
    guard: bool = True,
) -> AreaRuleResult:
    """Full-fidelity re-evaluation of before/after drag and area curves."""
    new = replace(aircraft, body=body)
    q = FlightCondition(mach, altitude_m).q
    h0 = harris_wave_drag(aircraft, mach)
    h1 = harris_wave_drag(new, mach)
    d_start = harris_wave_drag(replace(aircraft, body=start), mach).d_over_q * q
    if guard and h1.d_over_q > d_start / q:  # optimiser failed to improve: keep the feasible start
        body, new, h1 = (
            start,
            replace(aircraft, body=start),
            harris_wave_drag(replace(aircraft, body=start), mach),
        )
        r_after, ok = r_before, False
    sh = equivalent_sears_haack(new)
    return AreaRuleResult(
        aircraft=new,
        mach=mach,
        q=q,
        drag_before_n=h0.d_over_q * q,
        drag_after_n=h1.d_over_q * q,
        drag_start_n=d_start,
        sears_haack_n=sh.d_over_q * q,
        volume_before=aircraft.body.volume(),
        volume_after=body.volume(),
        x_ctrl=x_ctrl,
        r_before=r_before,
        r_after=r_after,
        x_area=h1.x,
        s_before=np.mean(h0.S_theta, axis=0) if h0.x.shape == h1.x.shape else h0.S_theta[0],
        s_after=np.mean(h1.S_theta, axis=0),
        success=ok,
        n_iter=n_it,
    )


# -- convex QP formulation -------------------------------------------------------------
def drag_operator(x: FloatArray, n_modes: int = _wd.N_MODES) -> FloatArray:
    """Matrix H (n_modes x len(x)) with D/q = |H S|^2 for an area distribution S on ``x``.

    Linear in S: sqrt(n/pi) * b_n (see ``aero.wave_drag``), including its lead-in ramp, so
    ``|H S|^2 == wave_drag_area(x, S)`` (m^2 per m^4 of area-squared).
    """
    n_x = len(x)
    w = _wd.RAMP_FRACTION * (x[-1] - x[0])
    u = np.linspace(0.0, 1.0, 17)[:-1]
    xe = np.concatenate([x[0] - w * (1.0 - u), x])
    ext = np.zeros((len(xe), n_x))  # extended samples = ext @ S (ramp from S[0])
    ext[: len(u), 0] = 3.0 * u**2 - 2.0 * u**3
    ext[len(u) :, :] = np.eye(n_x)
    length = xe[-1] - xe[0]
    g, gw = np.polynomial.legendre.leggauss(_wd.N_THETA_QUAD)
    t = 0.5 * np.pi * (g + 1.0)
    xt = xe[0] + 0.5 * length * (1.0 - np.cos(t))
    spl = CubicSpline(xe, np.eye(len(xe)))(xt) @ ext  # (n_t, n_x), S(xt) = spl @ S
    sw = gw * 0.5 * np.pi
    h = np.zeros((n_modes, n_x))
    w_prev2 = np.zeros_like(t)
    w_prev1 = np.zeros_like(t)
    for n in range(1, n_modes + 1):
        w_n = np.zeros_like(t) if n == 1 else w_prev2 + 2.0 * (n - 1) * np.sin((n - 1) * t)
        u_end = n * (-1.0) ** (n - 1)
        row = (sw * w_n) @ spl
        row[-1] += u_end
        h[n - 1] = np.sqrt(n / np.pi) * (2.0 / length) * row
        w_prev2, w_prev1 = w_prev1, w_n
    return h


def _optimize_qp(
    aircraft: Aircraft,
    mach: float,
    altitude_m: float,
    x_start: float,
    n_nodes: int,
    envelope: Envelope | None,
    v_min: float | None,
    r_max: float | None,
    r_tail: float | None,
    r_min_frac: float,
    n_x: int,
    n_theta: int,
    n_iter_lin: int,
    mset: dict[float, float],
    smooth: float,
) -> AreaRuleResult:
    """Linearised convex QP in node areas S_j = pi r_j^2 (see ``optimize_body``)."""
    base = aircraft.body
    ln = base.length
    env = list(envelope) if envelope is not None else default_envelope(aircraft)
    v_floor = base.volume() if v_min is None else float(v_min)
    cap = 1.3 * base.max_radius() if r_max is None else float(r_max)
    x_ctrl = np.linspace(x_start, ln, n_nodes)
    r0 = np.maximum(np.asarray(base.radius(x_ctrl), dtype=float), 0.0)
    r0[-1] = max(float(base.radius(ln)) if r_tail is None else float(r_tail), 0.0)
    r_env = np.array(
        [
            float(
                np.max(
                    _env_at(
                        env,
                        np.linspace(x_ctrl[max(i - 1, 0)], x_ctrl[min(i + 1, n_nodes - 1)], 12),
                    )
                )
            )
            for i in range(n_nodes)
        ]
    )
    r_lo = np.maximum(r_env, r_min_frac * r0)
    r_hi = np.full(n_nodes, cap)
    fixed = np.zeros(n_nodes, dtype=bool)
    fixed[-1] = True
    if x_start <= 0.0:  # nose node is part of the closure, keep it
        fixed[0] = True
    r_lo = np.where(fixed, r0, r_lo)
    r_hi = np.where(fixed, r0, r_hi)
    r_start = np.clip(r0, r_lo, r_hi)
    s_ref = float(np.pi * np.max(r0) ** 2)
    s_lo, s_hi = np.pi * r_lo**2, np.pi * r_hi**2
    # body volume = V_fixed + int_free S dx (node trapezoid); PCHIP-in-r differs slightly
    wq = np.concatenate(
        [
            [0.5 * (x_ctrl[1] - x_ctrl[0])],
            0.5 * (x_ctrl[2:] - x_ctrl[:-2]),
            [0.5 * (x_ctrl[-1] - x_ctrl[-2])],
        ]
    )
    grids = []
    for m_k in mset:
        beta_k = mach_beta(m_k)
        reach = beta_k * _r_extent(aircraft)
        x_k = np.linspace(-reach, _x_end(aircraft) + reach, n_x)
        th_k = (
            np.zeros(1)
            if beta_k == 0.0
            else (np.arange(n_theta) + 0.5) * np.pi / n_theta - 0.5 * np.pi
        )
        grids.append(
            (m_k, beta_k, x_k, drag_operator(x_k), flow_through_cut_area(aircraft, x_k, m_k), th_k)
        )
    free = np.flatnonzero(~fixed)
    d2 = np.diff(np.eye(n_nodes), 2, axis=0)
    margin = 1.002

    def body_of(r: FloatArray) -> Body:
        return _build_body(base, x_ctrl, r, x_start)

    def dq_of(body: Body) -> dict[float, float]:
        ac_b = replace(aircraft, body=body)
        return {m_k: harris_wave_drag(ac_b, m_k, n_theta, n_x).d_over_q for m_k in mset}

    ref_dq = dq_of(aircraft.body)  # baseline D/q per Mach: normalises the weighted objective
    start_dq = dq_of(body_of(r_start))

    def wsum(dq: dict[float, float]) -> float:
        return sum(w_k * dq[m_k] / ref_dq[m_k] for m_k, w_k in mset.items())

    r_cur = r_start.copy()
    n_it = 0
    best_r, best_d = r_start.copy(), wsum(start_dq)
    for _ in range(n_iter_lin + 1):
        b0 = body_of(r_cur)
        s0 = np.pi * r_cur**2
        quad = np.zeros((n_nodes, n_nodes))
        lin = np.zeros(n_nodes)
        for m_k, beta, x, h_op, ft, theta in grids:
            a0 = body_cut_area(b0, x, m_k)
            # Jacobian of the Mach-plane cut area w.r.t. node areas (finite differences, local)
            jac = np.zeros((len(x), n_nodes))
            span = beta * float(np.max(r_cur)) * 1.05
            for j in (int(k) for k in free):
                dsj = 1e-2 * s0[j] + 1e-6 * s_ref
                lo = x_ctrl[max(j - 2, 0)] - span
                hi = x_ctrl[min(j + 2, n_nodes - 1)] + span
                m = (x >= lo) & (x <= hi)
                if not np.any(m):
                    continue
                r_p, r_m = r_cur.copy(), r_cur.copy()
                r_p[j] = np.sqrt((s0[j] + dsj) / np.pi)
                r_m[j] = np.sqrt(max(s0[j] - dsj, 0.0) / np.pi)
                span_s = (s0[j] + dsj) - max(s0[j] - dsj, 0.0)
                a_p = body_cut_area(body_of(r_p), x[m], m_k)
                a_m = body_cut_area(body_of(r_m), x[m], m_k)
                jac[m, j] = (a_p - a_m) / span_s
            wing = np.mean(
                [wings_cut_area(replace(aircraft, body=b0), x, m_k, float(th)) for th in theta],
                axis=0,
            )
            c_bar = a0 - ft + wing - jac @ s0  # mean affine offset of the cut area
            a_mat = (h_op @ jac) * s_ref  # acts on scaled areas s = S / s_ref
            h_c = h_op @ c_bar
            # NB mean over theta of |H(c_theta + J S)|^2 = |H J S|^2 + 2 HJS.H cbar + const
            # each Mach is normalised by its baseline D/q so the weights are relative drags
            nrm = mset[m_k] / ref_dq[m_k]
            quad += nrm * (a_mat.T @ a_mat)
            lin += nrm * (a_mat.T @ h_c)
        # curvature penalty on node areas, relative to the weighted (normalised) objective
        pen = smooth * (d2.T @ d2)
        f_ref = sum(mset.values())  # weighted relative drag at the baseline is ~ sum(w)
        pen = pen * f_ref

        def fun(
            sv: FloatArray, quad: FloatArray = quad, lin: FloatArray = lin, pen: FloatArray = pen
        ) -> float:
            return float(sv @ (quad + pen) @ sv + 2.0 * lin @ sv)

        def grad(
            sv: FloatArray, quad: FloatArray = quad, lin: FloatArray = lin, pen: FloatArray = pen
        ) -> FloatArray:
            return np.asarray(2.0 * ((quad + pen) @ sv + lin))

        v_fixed = base.volume() - float(np.sum(np.pi * np.asarray(base.radius(x_ctrl)) ** 2 * wq))
        v_row = (wq * s_ref)[None, :]
        v_need = v_floor * margin - v_fixed
        res = minimize(
            fun,
            s0 / s_ref,
            jac=grad,
            method="SLSQP",
            bounds=Bounds(s_lo / s_ref, s_hi / s_ref),
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda sv, vr=v_row, vn=v_need: vr @ sv - vn,
                    "jac": lambda sv, vr=v_row: vr,
                }
            ],
            options={"maxiter": 300, "ftol": 1e-14},
        )
        n_it += int(res.nit)
        r_new = np.sqrt(np.maximum(np.asarray(res.x) * s_ref, 0.0) / np.pi)
        r_cur = np.clip(r_new, r_lo, r_hi)
        b_new = body_of(r_cur)
        d_new = wsum(dq_of(b_new))
        if d_new < best_d and b_new.volume() >= v_floor * 0.999:
            best_d, best_r = d_new, r_cur.copy()
    start = body_of(r_start)
    out = _package(
        aircraft, body_of(best_r), start, mach, altitude_m, x_ctrl, r0, best_r, True, n_it,
        guard=False,
    )  # fmt: skip
    dq_b = dq_of(aircraft.body)
    dq_a = dq_of(out.aircraft.body)
    return replace(out, dq_before=dq_b, dq_after=dq_a)
