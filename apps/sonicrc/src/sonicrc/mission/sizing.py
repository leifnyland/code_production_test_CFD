"""Sizing trade: vary body radius, wing area and engine; table of mass, CG, thrust deficit.

Units: SI. Each row reports drag/thrust at M = 1.0 and 1.05 with the full 2 x 2 band (thrust
{pessimistic, cycle} x drag {fairing, raw}), and the thrust deficit (required - available).

Geometry variations (assumptions, documented because the mass model has no structural sizing):
* ``body_r_max`` [m]: radii are scaled about the nose-lip radius r0, r' = r0 + k (r - r0), so the
  open inlet lip and the inlet/exit areas stay consistent with the flow-through tube. The
  structure mass item scales with the mean-radius ratio times ``body_structure_frac``.
* ``wing_area`` [m^2]: the "wing" is scaled isotropically (chords and span by sqrt(S'/S), same AR
  and sweep); ref_area/ref_length follow. The structure mass item scales with the area ratio
  times ``wing_structure_frac``. Both fractions are assumed, not derived.
* ``engine``: engine name; the engine mass item takes the database mass; the inlet is unchanged.
Wave curves are rebuilt only when a geometry parameter changes (~1.4 s per geometry at M <= 1.05).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from sonicrc.aero.stability import static_margin
from sonicrc.core.constants import G0
from sonicrc.geometry.aircraft import Aircraft
from sonicrc.geometry.body import Body
from sonicrc.mass.model import MASS_LIMIT_KG, is_engine_item
from sonicrc.mission.performance import (
    MODELS,
    PAIRS,
    AeroCache,
    DragBand,
    _mass_model,
    build_aero_cache,
    drag_N,
    thrust_N,
)
from sonicrc.propulsion.data import resolve_engine
from sonicrc.propulsion.engine import ThrustModel

GEOMETRY_KEYS: tuple[str, ...] = ("body_r_max", "wing_area")
VARY_KEYS: tuple[str, ...] = (*GEOMETRY_KEYS, "engine")
TRADE_MACHS: tuple[float, ...] = (1.0, 1.05)


def scale_body_r_max(aircraft: Aircraft, r_max: float) -> Aircraft:
    """Aircraft with body radii scaled about the nose-lip radius so max radius = ``r_max`` [m]."""
    b = aircraft.body
    r0 = b.radius_pts[0]
    rmax = max(b.radius_pts)
    if r_max <= r0 or rmax <= r0:
        raise ValueError("r_max must exceed the nose-lip radius")
    k = (r_max - r0) / (rmax - r0)
    pts = tuple(r0 + k * (r - r0) for r in b.radius_pts)
    return replace(aircraft, body=Body(b.length, b.x_over_l, pts))


def scale_wing_area(aircraft: Aircraft, area: float, wing: str = "wing") -> Aircraft:
    """Aircraft whose main wing planform area is ``area`` [m^2] (isotropic scaling)."""
    w = aircraft.wing(wing)
    s = math.sqrt(area / w.planform_area())
    new = replace(
        w,
        root_chord=w.root_chord * s,
        tip_chord=w.tip_chord * s,
        semi_span=w.semi_span * s,
    )
    wings = tuple(new if x.name == wing else x for x in aircraft.wings)
    return replace(
        aircraft,
        wings=wings,
        ref_area=aircraft.ref_area * s * s,
        ref_length=aircraft.ref_length * s,
    )


def with_engine(aircraft: Aircraft, engine: str) -> Aircraft:
    """Aircraft with a different database engine (engine mass item takes its mass)."""
    spec, n_eng = resolve_engine(engine)
    items = tuple(
        m._replace(mass_kg=n_eng * spec.mass_kg) if is_engine_item(m.name) else m
        for m in aircraft.mass_items
    )
    return replace(aircraft, engine_name=engine, mass_items=items)


def _scale_structure(aircraft: Aircraft, factor: float) -> Aircraft:
    items = tuple(
        m._replace(mass_kg=m.mass_kg * factor) if m.name == "structure" else m
        for m in aircraft.mass_items
    )
    return replace(aircraft, mass_items=items)


@dataclass(frozen=True)
class SizingRow:
    """One configuration of the trade; deficits are required - available thrust [N]."""

    params: dict[str, Any]
    mass_kg: float
    x_cg: float
    static_margin_pct: float  # at M = 1, full tank
    drag_N: dict[tuple[float, ThrustModel, DragBand], float]  # (Mach, model, band)
    thrust_N: dict[tuple[float, ThrustModel], float]  # (Mach, model)
    mass_ok: bool
    ok_optimistic: bool  # cycle thrust >= fairing drag at all trade Machs
    ok_conservative: bool  # pessimistic thrust >= raw drag at all trade Machs

    def margin_N(self, mach: float, model: ThrustModel, band: DragBand) -> float:
        """Thrust margin [N] = available - required at ``mach``."""
        return self.thrust_N[(mach, model)] - self.drag_N[(mach, model, band)]

    @property
    def deficit_best_N(self) -> float:
        """Worst-Mach deficit [N] with cycle thrust and fairing drag (negative = surplus)."""
        return max(-self.margin_N(m, "cycle", "fairing") for m in TRADE_MACHS)

    @property
    def deficit_worst_N(self) -> float:
        """Worst-Mach deficit [N] with pessimistic thrust and raw drag."""
        return max(-self.margin_N(m, "pessimistic", "raw") for m in TRADE_MACHS)

    @property
    def ok(self) -> bool:
        """Mass within limit and optimistic bound can sustain M1.0 and M1.05."""
        return self.mass_ok and self.ok_optimistic


def sizing_trade(
    base: Aircraft,
    vary: Mapping[str, Sequence[Any]],
    altitude: float = 0.0,
    *,
    fuel_fraction: float = 1.0,
    cache: AeroCache | None = None,
    wing_structure_frac: float = 0.25,
    body_structure_frac: float = 0.5,
    mass_limit_kg: float = MASS_LIMIT_KG,
) -> list[SizingRow]:
    """Full-factorial trade over ``vary`` keys (body_r_max, wing_area, engine).

    Pass ``cache`` for ``base`` to skip rebuilding its wave curve; engine-only changes reuse it.
    """
    bad = [k for k in vary if k not in VARY_KEYS]
    if bad:
        raise ValueError(f"unknown vary keys {bad}; allowed: {list(VARY_KEYS)}")
    keys = list(vary)
    caches: dict[tuple[Any, ...], AeroCache] = {}
    base_rmax = max(base.body.radius_pts)
    base_area = base.wing("wing").planform_area()
    rows: list[SizingRow] = []
    for combo in itertools.product(*(vary[k] for k in keys)):
        params = dict(zip(keys, combo, strict=True))
        ac = base
        struct = 1.0
        if "body_r_max" in params:
            ac = scale_body_r_max(ac, float(params["body_r_max"]))
            struct += body_structure_frac * (float(params["body_r_max"]) / base_rmax - 1.0)
        if "wing_area" in params:
            ac = scale_wing_area(ac, float(params["wing_area"]))
            struct += wing_structure_frac * (float(params["wing_area"]) / base_area - 1.0)
        ac = _scale_structure(ac, struct)
        if "engine" in params:
            ac = with_engine(ac, str(params["engine"]))
        gkey = tuple(params.get(k) for k in GEOMETRY_KEYS)
        if gkey not in caches:
            if all(v is None for v in gkey) and cache is not None:
                caches[gkey] = cache
            else:
                caches[gkey] = build_aero_cache(ac, max(TRADE_MACHS))
        rows.append(
            _evaluate(
                ac, params, caches[gkey].with_aircraft(ac), altitude, fuel_fraction, mass_limit_kg
            )
        )
    return rows


def _evaluate(
    ac: Aircraft,
    params: dict[str, Any],
    cache: AeroCache,
    altitude: float,
    fuel_fraction: float,
    mass_limit_kg: float,
) -> SizingRow:
    mm = _mass_model(ac, fuel_fraction)
    mass = mm.total_mass()
    w = mass * G0
    thrust = {(m, mod): thrust_N(ac, altitude, m, mod) for m in TRADE_MACHS for mod in MODELS}
    drag = {
        (m, mod, b): drag_N(cache, altitude, m, w, mod, b) for m in TRADE_MACHS for mod, b in PAIRS
    }
    ok_opt = all(thrust[(m, "cycle")] >= drag[(m, "cycle", "fairing")] for m in TRADE_MACHS)
    ok_con = all(thrust[(m, "pessimistic")] >= drag[(m, "pessimistic", "raw")] for m in TRADE_MACHS)
    sm = static_margin(ac, 1.0, mm)
    return SizingRow(
        params,
        mass,
        sm.x_cg,
        sm.static_margin_pct,
        drag,
        thrust,
        mass <= mass_limit_kg,
        ok_opt,
        ok_con,
    )


def format_table(rows: Sequence[SizingRow]) -> str:
    """Plain-text trade table: params, mass, SM, drag/thrust at M1 and deficit band [N]."""
    head = (
        f"{'params':<40} {'mass':>6} {'SM%':>6} {'D1.0 f/r':>13} {'T1.0 p/c':>13} "
        f"{'def best':>9} {'def worst':>9} ok"
    )
    lines = [head]
    for r in rows:
        p = ",".join(f"{k}={v}" for k, v in r.params.items())
        lines.append(
            f"{p:<40} {r.mass_kg:6.2f} {r.static_margin_pct:6.0f} "
            f"{r.drag_N[(1.0, 'cycle', 'fairing')]:6.0f}/{r.drag_N[(1.0, 'cycle', 'raw')]:<6.0f} "
            f"{r.thrust_N[(1.0, 'pessimistic')]:6.0f}/{r.thrust_N[(1.0, 'cycle')]:<6.0f} "
            f"{r.deficit_best_N:9.0f} {r.deficit_worst_N:9.0f} {'Y' if r.ok else 'n'}"
        )
    return "\n".join(lines)
