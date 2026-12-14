"""Feasibility frontier: least M1 drag of any sensible airframe around an engine, vs thrust.

Units: SI (m, kg, N, Pa); Mach dimensionless. Drag is total level-flight drag at the stated
Mach (friction + form, multi-Mach-optimised wave, base, induced, excrescence, inlet spillage).

Parametrisation (all derived from the baseline config, documented assumptions):
* Body: baseline shape scaled to length ``L`` and max radius ``r_max`` (about the pitot lip
  radius, which is the larger of the baseline lip and 1.02 x the inlet radius), then the aft body
  is area-rule optimised (``optimize_body``, QP, multi-Mach ``DEFAULT_MACHS``). The radius floor
  is the engine envelope: engine radius + wall (``default_envelope``). Volume floor =
  ``v_min_frac`` x the starting volume (fuel/avionics packaging allowance).
* Wing: baseline planform scaled isotropically (AR, sweep fixed) to the area required by the
  take-off/landing constraint W = q_to S CL_max, i.e. S = 2 m g / (rho0 V_to^2 CL_max) with
  V_to = 30 m/s (hand-launch / short-runway speed, rocket-boost class) and CL_max = 0.8 (low-AR
  thin delta; a conservative value without flaps). Mass is iterated with the wing area.
  Root trailing edge stays at the baseline fraction of body length. t/c in {3, 4, 5} %.
* Fin: area from tail volume c_vt = S_fin * arm / (S b) held at the baseline value, arm = fin
  minus wing mid-chord x (scales with ``L``).
* Mass: baseline items; engine from the database, fuel scaled with engine fuel flow (endurance
  held), structure scaled by 1 + 0.5 (L r_max / L0 r0 - 1) + 0.25 (S/S0 sqrt(0.045/tc) - 1);
  other items scale in x with ``L``. Candidate mass must be <= ``mass_budget``.
Wave D/q and the geometry do not depend on altitude, so candidates are built once per engine and
evaluated at each altitude.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from scipy.optimize import brentq

from sonicrc.aero.buildup import total_drag
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.core.constants import G0, RHO0
from sonicrc.geometry.aircraft import Aircraft, FlowThrough, load_aircraft
from sonicrc.geometry.body import Body
from sonicrc.geometry.wing import Wing
from sonicrc.mass.model import MassModel, is_engine_item, is_fuel_item
from sonicrc.mission.performance import AeroCache, build_aero_cache, drag_N, thrust_N
from sonicrc.optimize.area_rule import DEFAULT_MACHS, ENGINE_WALL_M, optimize_body
from sonicrc.propulsion.data import ENGINES, resolve_engine

BASELINE = Path(__file__).resolve().parents[3] / "configs" / "baseline.toml"
V_TO_MS = 30.0  # take-off / landing speed [m/s]
CL_MAX = 0.8  # usable CL_max at take-off [-]
LENGTHS_M: tuple[float, ...] = (1.8, 2.4, 3.0)
TCS: tuple[float, ...] = (0.03, 0.04, 0.05)
ALTITUDES_M: tuple[float, ...] = (0.0, 1500.0, 3000.0, 5000.0)
CACHE_MACH_MAX = 1.05
_BASE_TC = 0.045


@dataclass(frozen=True)
class Candidate:
    """One built airframe (geometry + mass); drag is evaluated per altitude."""

    aircraft: Aircraft
    engine: str
    length: float
    r_max: float
    wing_area: float
    fin_area: float
    t_c: float
    mass_kg: float
    cache: AeroCache


@dataclass(frozen=True)
class FrontierPoint:
    """A candidate evaluated at (altitude, Mach); drag/thrust in N."""

    candidate: Candidate
    altitude_m: float
    mach: float
    components: dict[str, float]  # wave, base, induced, spillage, excrescence, friction
    drag_N: float  # cycle thrust model / fairing wave band
    drag_raw_N: float  # pessimistic thrust model / raw wave band (upper bound)
    thrust_cycle_N: float
    thrust_pess_N: float

    @property
    def margin_N(self) -> float:
        """Best-case thrust margin (cycle thrust - fairing drag) [N]."""
        return self.thrust_cycle_N - self.drag_N

    @property
    def margin_worst_N(self) -> float:
        """Worst-case margin (pessimistic thrust - raw drag) [N]."""
        return self.thrust_pess_N - self.drag_raw_N

    @property
    def thrust_ratio(self) -> float:
        """Required / available cycle thrust (>1 means thrust must grow by that factor)."""
        return self.drag_N / self.thrust_cycle_N


def _tail_volume_coeff(ac: Aircraft) -> float:
    w, f = ac.wing("wing"), ac.wing("fin")
    arm = _mid_x(f) - _mid_x(w)
    return f.planform_area() * arm / (w.planform_area() * 2.0 * w.semi_span)


def _mid_x(w: Wing) -> float:
    return w.x_apex + 0.5 * w.root_chord


def _scaled_wing(w: Wing, area: float, x_te_root: float, t_c: float | None = None) -> Wing:
    s = math.sqrt(area / w.planform_area())
    return replace(
        w,
        root_chord=w.root_chord * s,
        tip_chord=w.tip_chord * s,
        semi_span=w.semi_span * s,
        x_apex=x_te_root - w.root_chord * s,
        t_c_root=w.t_c_root if t_c is None else t_c,
        t_c_tip=w.t_c_tip if t_c is None else t_c,
    )


def engine_r_min(engine: str) -> float:
    """Minimum body radius [m] that contains the engine case plus wall."""
    spec, n = resolve_engine(engine)
    if n != 1:
        raise ValueError("frontier handles single engines; use the database name")
    return 0.5 * spec.diameter_m + ENGINE_WALL_M


def build_airframe(
    engine: str,
    length: float,
    r_max: float,
    t_c: float,
    *,
    v_to_ms: float = V_TO_MS,
    cl_max: float = CL_MAX,
    base: Aircraft | None = None,
) -> Aircraft:
    """Unoptimised airframe: scaled body/wing/fin/mass for ``engine`` (see module docstring)."""
    b0 = base if base is not None else load_aircraft(BASELINE)
    spec, _ = resolve_engine(engine)
    spec0, _ = resolve_engine(b0.engine_name)
    k_inlet = (spec.diameter_m / spec0.diameter_m) ** 2
    ft0 = b0.flow_through
    inlet = ft0.inlet_area * k_inlet
    exit_a = ft0.exit_area * k_inlet
    l0 = b0.body.length
    r_lip0 = b0.body.radius_pts[0]
    r_lip = max(r_lip0, 1.02 * math.sqrt(inlet / math.pi))
    if r_max <= r_lip:
        raise ValueError("r_max must exceed the pitot lip radius")
    rmax0 = max(b0.body.radius_pts)
    k = (r_max - r_lip) / (rmax0 - r_lip0)
    body = Body(length, b0.body.x_over_l,
                tuple(r_lip + k * (r - r_lip0) for r in b0.body.radius_pts))  # fmt: skip
    fx = length / l0
    w0, f0 = b0.wing("wing"), b0.wing("fin")
    te_w = (w0.x_apex + w0.root_chord) * fx
    te_f = (f0.x_apex + f0.root_chord) * fx
    s0 = w0.planform_area()
    struct0 = next(m.mass_kg for m in b0.mass_items if m.name == "structure")
    c_vt = _tail_volume_coeff(b0)

    def items_for(s_wing: float) -> tuple:
        out = []
        for m in b0.mass_items:
            mass = m.mass_kg
            if is_engine_item(m.name):
                mass = spec.mass_kg
            elif is_fuel_item(m.name):
                mass *= spec.fuel_flow_kg_s / spec0.fuel_flow_kg_s
            elif m.name == "structure":
                mass = struct0 * (
                    1.0
                    + 0.5 * (length * r_max / (l0 * rmax0) - 1.0)
                    + 0.25 * (s_wing / s0 * math.sqrt(_BASE_TC / t_c) - 1.0)
                )
            out.append(m._replace(x=m.x * fx, mass_kg=mass))
        return tuple(out)

    s_wing = s0
    for _ in range(6):  # wing area <-> mass fixed point
        mass = sum(m.mass_kg for m in items_for(s_wing))
        s_new = 2.0 * mass * G0 / (RHO0 * v_to_ms**2 * cl_max)
        if abs(s_new - s_wing) < 1e-5:
            break
        s_wing = s_new
    wing = _scaled_wing(w0, s_wing, te_w, t_c)
    span = 2.0 * wing.semi_span
    # fin area from tail volume; arm uses the (fixed-TE) fin placement, so iterate once
    arm = _mid_x(f0) * fx - _mid_x(wing)
    s_fin = c_vt * s_wing * span / arm
    fin = _scaled_wing(f0, s_fin, te_f, t_c)
    arm = _mid_x(fin) - _mid_x(wing)
    fin = _scaled_wing(f0, c_vt * s_wing * span / arm, te_f, t_c)
    return replace(
        b0,
        name=f"frontier_{engine}",
        body=body,
        wings=(wing, fin),
        flow_through=FlowThrough(0.0, inlet, length, exit_a),
        engine_name=engine,
        mass_items=items_for(s_wing),
        ref_area=wing.planform_area(),
        ref_length=wing.mac(),
    )


def make_candidate(
    engine: str,
    length: float,
    r_max: float,
    t_c: float,
    *,
    mass_budget: float = 25.0,
    optimise: bool = True,
    v_min_frac: float = 0.5,
    v_to_ms: float = V_TO_MS,
    cl_max: float = CL_MAX,
    base: Aircraft | None = None,
) -> Candidate | None:
    """Build, area-rule optimise and cache one candidate; None if it exceeds ``mass_budget``."""
    ac = build_airframe(engine, length, r_max, t_c, v_to_ms=v_to_ms, cl_max=cl_max, base=base)
    mass = MassModel.from_aircraft(ac, engine_x=0.8 * length).total_mass()
    if mass > mass_budget:
        return None
    if optimise:
        spec, _ = resolve_engine(engine)
        r_env = 0.5 * spec.diameter_m + ENGINE_WALL_M
        r_tp = 0.5 * spec.tailpipe_diameter_m + 0.003
        env = [
            (0.0, 0.0),
            (length - 0.8, 0.0),
            (length - 0.75, r_env),
            (length - 0.4, r_env),
            (length - 0.35, r_tp),
            (length, r_tp),
        ]
        res = optimize_body(
            ac,
            1.0,
            0.0,
            x_start=0.42 * length,
            envelope=env,
            v_min=v_min_frac * ac.body.volume(),
            r_max=1.15 * r_max,
            machs=tuple(DEFAULT_MACHS),
            weights=tuple(DEFAULT_MACHS.values()),
            n_x=121,
            n_theta=8,
            n_iter_lin=1,
        )
        # accept only if it is not worse on the weighted per-Mach D/q
        rel = sum(w * res.dq_after[m] / res.dq_before[m] for m, w in DEFAULT_MACHS.items()) / sum(
            DEFAULT_MACHS.values()
        )
        if rel <= 1.0:
            ac = res.aircraft
    cache = build_aero_cache(ac, CACHE_MACH_MAX)
    wing = ac.wing("wing")
    return Candidate(
        ac, engine, length, max(ac.body.radius_pts), wing.planform_area(),
        ac.wing("fin").planform_area(), float(wing.t_c_root), mass, cache,
    )  # fmt: skip


def evaluate(cand: Candidate, alt: float, mach: float = 1.0) -> FrontierPoint:
    """Drag components and thrust of ``cand`` at (alt, mach); fairing/cycle and raw/pessimistic."""
    w = cand.mass_kg * G0
    res = total_drag(
        cand.aircraft, FlightCondition(mach, alt), w, wave_curve=cand.cache.curve,
        thrust_model="cycle",
    )  # fmt: skip
    comp = dict(res.components)
    keys = {"wave", "base", "induced", "spillage", "excrescence"}
    comp["friction"] = sum(v for k, v in comp.items() if k not in keys)
    out = {k: comp[k] for k in ("friction", "wave", "base", "induced", "spillage", "excrescence")}
    return FrontierPoint(
        cand, alt, mach, out,
        drag_N(cand.cache, alt, mach, w, "cycle", "fairing"),
        drag_N(cand.cache, alt, mach, w, "pessimistic", "raw"),
        thrust_N(cand.aircraft, alt, mach, "cycle"),
        thrust_N(cand.aircraft, alt, mach, "pessimistic"),
    )  # fmt: skip


def candidate_grid(
    engine: str,
    *,
    lengths: Sequence[float] = LENGTHS_M,
    r_maxes: Sequence[float] | None = None,
    tcs: Sequence[float] = TCS,
    mass_budget: float = 25.0,
    optimise: bool = True,
    **kw: Any,
) -> list[Candidate]:
    """Candidates over body length x r_max x t/c; r_max defaults to engine radius +5/+30 mm."""
    r0 = engine_r_min(engine)
    radii = r_maxes if r_maxes is not None else (r0 + 0.005, r0 + 0.03)
    out: list[Candidate] = []
    for ln, r, tc in itertools.product(lengths, radii, tcs):
        c = make_candidate(
            engine, ln, max(r, r0), tc, mass_budget=mass_budget, optimise=optimise, **kw
        )
        if c is not None:
            out.append(c)
    return out


def minimum_drag_airframe(
    engine: str,
    *,
    mass_budget: float = 25.0,
    alt: float = 0.0,
    mach: float = 1.0,
    lengths: Sequence[float] = LENGTHS_M,
    r_maxes: Sequence[float] | None = None,
    tcs: Sequence[float] = TCS,
    optimise: bool = True,
    candidates: Sequence[Candidate] | None = None,
    **kw: Any,
) -> tuple[FrontierPoint, list[FrontierPoint]]:
    """Drag-minimising design at (alt, mach) and the full candidate table (sorted by drag)."""
    cands = (
        list(candidates)
        if candidates is not None
        else candidate_grid(
            engine, lengths=lengths, r_maxes=r_maxes, tcs=tcs, mass_budget=mass_budget,
            optimise=optimise, **kw,
        )
    )  # fmt: skip
    if not cands:
        raise ValueError("no candidate satisfies the mass budget")
    table = sorted((evaluate(c, alt, mach) for c in cands), key=lambda p: p.drag_N)
    return table[0], table


@dataclass(frozen=True)
class ThrustFrontierRow:
    """Minimum-drag design for (engine, altitude) and what closes the M1 gap."""

    engine: str
    altitude_m: float
    point: FrontierPoint
    thrust_ratio: float  # required / available (cycle); <= 1 closes
    thrust_ratio_pess: float  # raw drag / pessimistic thrust
    reheat_pct: float  # thrust increase needed (cycle), 0 if already closed
    friction_cut_pct: float | None  # friction reduction that closes it (None = cannot)
    laminar_fraction: float | None  # transition_frac that closes it (None = cannot)

    @property
    def closed(self) -> bool:
        """True when cycle thrust covers the frontier drag."""
        return self.point.margin_N >= 0.0


def _close_gap(p: FrontierPoint) -> tuple[float, float | None, float | None]:
    c = p.candidate
    reheat = max(0.0, 100.0 * (p.thrust_ratio - 1.0))
    if p.margin_N >= 0.0:
        return reheat, 0.0, 0.0
    fric = p.components["friction"] + p.components["excrescence"]
    cut = -p.margin_N / fric
    w = c.mass_kg * G0

    def gap(f: float) -> float:
        r = total_drag(
            c.aircraft, FlightCondition(p.mach, p.altitude_m), w, wave_curve=c.cache.curve,
            thrust_model="cycle", transition_frac=f,
        )  # fmt: skip
        return p.thrust_cycle_N - r.total_N

    lam = brentq(gap, 0.0, 1.0) if gap(0.0) < 0.0 < gap(1.0) else None
    return reheat, (100.0 * cut if cut < 1.0 else None), lam


def thrust_frontier(
    engines: Sequence[str] | None = None,
    altitudes: Sequence[float] = ALTITUDES_M,
    *,
    mass_budget: float = 25.0,
    mach: float = 1.0,
    lengths: Sequence[float] = LENGTHS_M,
    r_maxes: Sequence[float] | None = None,
    tcs: Sequence[float] = TCS,
    optimise: bool = True,
    **kw: Any,
) -> list[ThrustFrontierRow]:
    """Frontier table over engines x altitudes (candidates built once per engine)."""
    rows: list[ThrustFrontierRow] = []
    for eng in engines if engines is not None else list(ENGINES):
        cands = candidate_grid(
            eng, lengths=lengths, r_maxes=r_maxes, tcs=tcs, mass_budget=mass_budget,
            optimise=optimise, **kw,
        )  # fmt: skip
        for alt in altitudes:
            best, _ = minimum_drag_airframe(eng, alt=alt, mach=mach, candidates=cands)
            reheat, cut, lam = _close_gap(best)
            rows.append(
                ThrustFrontierRow(
                    eng, alt, best, best.thrust_ratio, best.drag_raw_N / best.thrust_pess_N,
                    reheat, cut, lam,
                )
            )  # fmt: skip
    return rows


def format_frontier(rows: Sequence[ThrustFrontierRow]) -> str:
    """Plain-text frontier table."""
    head = (
        f"{'engine':<12}{'alt':>6}{'L':>5}{'rmax':>6}{'S':>6}{'kg':>6}{'D N':>7}"
        f"{'T c/p':>11}{'margin':>8}{'D/T':>6}{'reheat%':>8}{'fric-cut%':>10}{'lam':>6}"
    )
    lines = [head]
    for r in rows:
        p, c = r.point, r.point.candidate
        cut = "  n/a" if r.friction_cut_pct is None else f"{r.friction_cut_pct:5.0f}"
        lam = " n/a" if r.laminar_fraction is None else f"{r.laminar_fraction:4.2f}"
        lines.append(
            f"{r.engine:<12}{r.altitude_m:6.0f}{c.length:5.2f}{c.r_max:6.3f}{c.wing_area:6.3f}"
            f"{c.mass_kg:6.1f}{p.drag_N:7.0f}{p.thrust_cycle_N:6.0f}/{p.thrust_pess_N:<4.0f}"
            f"{p.margin_N:8.0f}{r.thrust_ratio:6.2f}{r.reheat_pct:8.0f}{cut:>10}{lam:>6}"
        )
    return "\n".join(lines)
