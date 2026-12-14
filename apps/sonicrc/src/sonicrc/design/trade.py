"""Fast feasibility trade map over engine, altitude, wing area and body radius.

Units: SI. Per point: mass <= 25 kg, max level Mach band, and thrust margin at M1.0
(available - required, N; positive = surplus). ``best`` = cycle thrust with fairing drag,
``worst`` = pessimistic thrust with raw drag. Changing the engine count scales the
flow-through areas, the fuel item (fuel flow scales with count, endurance held) and the engine
mass item; ``with_engine`` sets engine mass from the database. The body cross-section is
sized from packaging: n side-by-side engines of diameter d need a stadium of height d + 2 w
and width n d + (n + 1) w (w = ``PACK_WALL_M`` = 10 mm); the body is enlarged to the circle of
equal area (never shrunk), the pitot lip radius grows with the body and structure mass
follows the wetted perimeter. Wave drag and friction are recomputed on that body.
No body optimisation unless ``optimise_top`` > 0 (then only the best N rows).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from sonicrc.aero.buildup import total_drag
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.core.constants import G0
from sonicrc.geometry.aircraft import Aircraft
from sonicrc.geometry.body import Body
from sonicrc.mass.model import MASS_LIMIT_KG, MassModel, is_fuel_item
from sonicrc.mission.performance import (
    AeroCache,
    build_aero_cache,
    drag_N,
    fuel_flow_kg_s,
    max_level_mach,
    thrust_N,
)
from sonicrc.mission.sizing import (
    _scale_structure,
    scale_body_r_max,
    scale_wing_area,
    with_engine,
)
from sonicrc.propulsion.data import resolve_engine

CACHE_MACH_MAX = 1.05


PACK_WALL_M = 0.010  # wall / structure margin around and between engines


def stadium_dims(engine_diameter_m: float, n: int) -> tuple[float, float, float, float]:
    """Stadium enclosing n side-by-side engines: (height, width, area m^2, perimeter m)."""
    h = engine_diameter_m + 2.0 * PACK_WALL_M
    w = n * engine_diameter_m + (n + 1) * PACK_WALL_M
    area = h * (w - h) + math.pi * h * h / 4.0
    perim = 2.0 * (w - h) + math.pi * h
    return h, w, area, perim


def packaging_r_eq(engine_diameter_m: float, n: int) -> float:
    """Radius [m] of the circle with the same area as the engine-packing stadium."""
    return math.sqrt(stadium_dims(engine_diameter_m, n)[2] / math.pi)


def fit_body_to_engines(aircraft: Aircraft) -> Aircraft:
    """Enlarge the body so the engines pack (equal-area circle); no-op if already large enough.

    Radii scale about the lip radius r0' = r0 r_need / r_old so the open nose keeps clearing the
    (scaled) inlet; structure mass scales with the stadium perimeter over the old perimeter.
    """
    spec, n = resolve_engine(aircraft.engine_name)
    b = aircraft.body
    r_old = max(b.radius_pts)
    r_need = packaging_r_eq(spec.diameter_m, n)
    if r_need <= r_old:
        return aircraft
    r0 = b.radius_pts[0]
    r0_new = r0 * r_need / r_old
    k = (r_need - r0_new) / (r_old - r0)
    pts = tuple(r0_new + k * (r - r0) for r in b.radius_pts)
    wet = stadium_dims(spec.diameter_m, n)[3] / (2.0 * math.pi * r_old)
    items = tuple(
        m._replace(mass_kg=m.mass_kg * (1.0 + 0.5 * (wet - 1.0))) if m.name == "structure" else m
        for m in aircraft.mass_items
    )
    return replace(aircraft, body=Body(b.length, b.x_over_l, pts), mass_items=items)


@dataclass(frozen=True)
class TradeRow:
    """One trade point; margins and fuel flow in N and kg/s."""

    engine: str
    altitude_m: float
    wing_area: float  # m^2
    r_max: float  # m
    mass_kg: float
    fuel_kg: float
    max_mach_lo: float  # worst pair (pessimistic/raw); 0 = cannot sustain
    max_mach_hi: float  # best pair (cycle/fairing)
    thrust_m1_pess_N: float
    thrust_m1_cycle_N: float
    fuel_flow_kg_s: float  # cycle model at M1.0
    margin_best_N: float
    margin_worst_N: float
    fits: bool  # engine(s) fit the body (stadium packaging, equal-area circle)
    frontal_area_m2: float  # max body cross-section (pi r_max^2)
    wave_m1_N: float  # M1.0, cycle/fairing
    friction_m1_N: float  # M1.0, all skin-friction components
    drag_m1_N: float  # M1.0 total, cycle/fairing
    mass_ok: bool
    optimised: bool = False

    @property
    def feasible(self) -> bool:
        """Mass within limit and optimistic thrust covers drag at M1.0."""
        return self.mass_ok and self.margin_best_N >= 0.0


def scale_engine_count(aircraft: Aircraft, engine: str) -> Aircraft:
    """Aircraft with ``engine`` ("2xP350-PRO-S" ok); flow-through and fuel follow the count."""
    _, n_old = resolve_engine(aircraft.engine_name)
    _, n_new = resolve_engine(engine)
    ac = with_engine(aircraft, engine)
    k = n_new / n_old
    if k == 1.0:
        return ac
    ft = ac.flow_through
    ft = replace(ft, inlet_area=ft.inlet_area * k, exit_area=ft.exit_area * k)
    items = tuple(
        m._replace(mass_kg=m.mass_kg * k) if is_fuel_item(m.name) else m for m in ac.mass_items
    )
    return replace(ac, flow_through=ft, mass_items=items)


def _m1_components(
    ac: Aircraft, cache: AeroCache, alt: float, weight_N: float
) -> tuple[float, float, float]:
    """(wave, friction, total) drag [N] at M1.0 for cycle thrust / fairing drag."""
    res = total_drag(
        ac,
        FlightCondition(1.0, alt),
        weight_N,
        wave_curve=cache.curve,
        thrust_model="cycle",
    )
    comp = dict(res.components)
    other = {"wave", "base", "induced", "spillage", "excrescence"}
    fric = sum(v for k, v in comp.items() if k not in other)
    return comp["wave"], fric, sum(comp.values())


def _bands(ac: Aircraft, cache: AeroCache, alt: float) -> tuple[float, float, float, float]:
    lo = max_level_mach(ac, alt, "pessimistic", "raw", cache=cache)
    hi = max_level_mach(ac, alt, "cycle", "fairing", cache=cache)
    w = MassModel.from_aircraft(ac, engine_x=0.8 * ac.body.length).total_mass() * G0
    best = thrust_N(ac, alt, 1.0, "cycle") - drag_N(cache, alt, 1.0, w, "cycle", "fairing")
    worst = thrust_N(ac, alt, 1.0, "pessimistic") - drag_N(cache, alt, 1.0, w, "pessimistic", "raw")
    return (lo or 0.0), (hi or 0.0), best, worst


def _evaluate(ac: Aircraft, cache: AeroCache, engine: str, alt: float, optimised: bool) -> TradeRow:
    mm = MassModel.from_aircraft(ac, engine_x=0.8 * ac.body.length)
    lo, hi, best, worst = _bands(ac, cache, alt)
    spec, n = resolve_engine(engine)
    r_max = max(ac.body.radius_pts)
    wave, fric, tot = _m1_components(ac, cache, alt, mm.total_mass() * G0)
    return TradeRow(
        engine=engine,
        altitude_m=alt,
        wing_area=ac.wing("wing").planform_area(),
        r_max=r_max,
        mass_kg=mm.total_mass(),
        fuel_kg=mm.fuel_mass(),
        max_mach_lo=lo,
        max_mach_hi=hi,
        thrust_m1_pess_N=thrust_N(ac, alt, 1.0, "pessimistic"),
        thrust_m1_cycle_N=thrust_N(ac, alt, 1.0, "cycle"),
        fuel_flow_kg_s=fuel_flow_kg_s(ac, alt, 1.0, "cycle"),
        margin_best_N=best,
        margin_worst_N=worst,
        fits=packaging_r_eq(spec.diameter_m, n) <= r_max + 1e-9,
        frontal_area_m2=math.pi * r_max**2,
        wave_m1_N=wave,
        friction_m1_N=fric,
        drag_m1_N=tot,
        mass_ok=mm.total_mass() <= MASS_LIMIT_KG,
        optimised=optimised,
    )


def rank_rows(rows: Sequence[TradeRow]) -> list[TradeRow]:
    """Feasible first, then larger best-case M1 margin."""
    return sorted(rows, key=lambda r: (not r.feasible, not r.mass_ok, -r.margin_best_N))


def trade_map(
    aircraft: Aircraft,
    engines: Sequence[str],
    altitudes: Sequence[float],
    wing_areas: Sequence[float] | None = None,
    r_maxes: Sequence[float] | None = None,
    *,
    optimise_top: int = 0,
    mach: float = 1.04,
) -> list[TradeRow]:
    """Ranked feasibility table over the full factorial; wave cache per (S, r_max, count)."""
    areas: Sequence[float | None] = wing_areas or [None]
    radii: Sequence[float | None] = r_maxes or [None]
    base_area = aircraft.wing("wing").planform_area()
    base_rmax = max(aircraft.body.radius_pts)
    caches: dict[tuple[Any, ...], AeroCache] = {}
    built: list[tuple[Aircraft, str, float]] = []
    rows: list[TradeRow] = []
    for eng, s, r in itertools.product(engines, areas, radii):
        ac = aircraft
        struct = 1.0
        if r is not None:
            ac = scale_body_r_max(ac, float(r))
            struct += 0.5 * (float(r) / base_rmax - 1.0)
        if s is not None:
            ac = scale_wing_area(ac, float(s))
            struct += 0.25 * (float(s) / base_area - 1.0)
        ac = _scale_structure(ac, struct)
        ac = fit_body_to_engines(scale_engine_count(ac, eng))
        key = (s, r, eng)
        if key not in caches:
            caches[key] = build_aero_cache(ac, CACHE_MACH_MAX)
        for alt in altitudes:
            cache = caches[key].with_aircraft(ac)
            rows.append(_evaluate(ac, cache, eng, float(alt), False))
            built.append((ac, eng, float(alt)))
    order = sorted(
        range(len(rows)),
        key=lambda i: (not rows[i].feasible, not rows[i].mass_ok, -rows[i].margin_best_N),
    )
    if optimise_top > 0:
        from sonicrc.optimize.area_rule import optimize_body

        for i in order[:optimise_top]:
            ac, eng, alt = built[i]
            res = optimize_body(ac, mach, alt)
            rows[i] = _evaluate(
                res.aircraft, build_aero_cache(res.aircraft, CACHE_MACH_MAX), eng, alt, True
            )
    return rank_rows(rows)


CSV_FIELDS: tuple[str, ...] = (
    "engine",
    "altitude_m",
    "wing_area",
    "r_max",
    "mass_kg",
    "fuel_kg",
    "max_mach_lo",
    "max_mach_hi",
    "thrust_m1_pess_N",
    "thrust_m1_cycle_N",
    "fuel_flow_kg_s",
    "margin_best_N",
    "margin_worst_N",
    "fits",
    "frontal_area_m2",
    "wave_m1_N",
    "friction_m1_N",
    "drag_m1_N",
    "mass_ok",
    "feasible",
    "optimised",
)


def format_rows(rows: Sequence[TradeRow]) -> str:
    """Plain-text ranked table."""
    head = (
        f"{'#':>2} {'engine':<14}{'alt m':>6}{'S m2':>6}{'rmax':>6}{'mass':>6}{'fuel':>6}"
        f"{'Mach lo-hi':>12}{'T1 p/c N':>12}{'mdot_f':>8}{'marg b/w N':>14} fit feas"
    )
    lines = [head]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"{i:2d} {r.engine:<14}{r.altitude_m:6.0f}{r.wing_area:6.3f}{r.r_max:6.3f}"
            f"{r.mass_kg:6.1f}{r.fuel_kg:6.1f}{r.max_mach_lo:7.2f}-{r.max_mach_hi:<4.2f}"
            f"{r.thrust_m1_pess_N:6.0f}/{r.thrust_m1_cycle_N:<5.0f}{r.fuel_flow_kg_s:8.4f}"
            f"{r.margin_best_N:7.0f}/{r.margin_worst_N:<6.0f}"
            f" {'Y' if r.fits else 'n'}   {'Y' if r.feasible else 'n'}"
        )
    return "\n".join(lines)


def rows_to_csv(rows: Sequence[TradeRow]) -> str:
    """CSV text of the ranked rows."""
    out = [",".join(CSV_FIELDS)]
    for r in rows:
        vals = [getattr(r, f) for f in CSV_FIELDS]
        out.append(",".join(f"{v:.5g}" if isinstance(v, float) else str(v) for v in vals))
    return "\n".join(out) + "\n"
