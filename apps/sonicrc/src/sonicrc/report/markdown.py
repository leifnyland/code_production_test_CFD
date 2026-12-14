"""Analysis driver and markdown rendering for ``sonicrc analyze``.

Units: SI internally; the report prints N, kg, m, mm and Mach. Every thrust/drag figure is
shown as a band over thrust model (pessimistic floor / cycle optimistic) and drag band
(fairing = Korn/Lock into Harris, raw = Harris normal slice), per docs/PLAN.md review log.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from sonicrc.aero.buildup import total_drag
from sonicrc.aero.stability import StabilityResult, static_margin
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.core.constants import G0, MASS_LIMIT_KG
from sonicrc.core.gasdynamics import pitot_recovery
from sonicrc.geometry.aircraft import Aircraft
from sonicrc.mass.model import MassModel
from sonicrc.mission.performance import (
    PAIRS,
    AeroCache,
    Pair,
    ThrustDeficit,
    aircraft_mass_kg,
    build_aero_cache,
    max_level_mach_bands,
    raw_wave_d_over_q,
    thrust_deficit,
    thrust_N,
)
from sonicrc.propulsion.data import resolve_engine
from sonicrc.propulsion.engine import ThrustModel, net_thrust
from sonicrc.propulsion.inlet import ideal_capture_area, pitot_inlet

COMPONENT_ORDER: tuple[str, ...] = ("wave", "base", "induced", "spillage", "excrescence")


@dataclass(frozen=True)
class InletRow:
    """Inlet sizing at one thrust model (SI)."""

    model: ThrustModel
    mass_flow: float  # [kg/s]
    ideal_capture_dia_mm: float
    mass_flow_ratio: float  # A0/Ac [-]
    additive_drag_N: float  # no lip-suction credit


@dataclass(frozen=True)
class Analysis:
    """Everything ``sonicrc analyze`` reports."""

    name: str
    mach: float
    altitude_m: float
    mass_kg: float
    max_mach: dict[Pair, float | None]
    deficit: ThrustDeficit
    thrust: dict[ThrustModel, float]  # at ``mach`` [N]
    components: dict[Pair, dict[str, float]]  # drag by component at ``mach`` [N]
    cl_trim: float
    stability_full: StabilityResult
    stability_empty: StabilityResult
    fuel_kg: float
    inlet_dia_mm: float
    inlet: tuple[InletRow, ...]
    cache: AeroCache


def analyze_aircraft(
    aircraft: Aircraft, mach: float = 1.0, altitude_m: float = 0.0, cache: AeroCache | None = None
) -> Analysis:
    """Run all analyses with one shared wave-drag cache (~3 s on the baseline)."""
    cache = cache if cache is not None else build_aero_cache(aircraft)
    weight = aircraft_mass_kg(aircraft) * G0
    cond = FlightCondition(mach, altitude_m)
    comps: dict[Pair, dict[str, float]] = {}
    cl = 0.0
    for model, band in PAIRS:
        res = total_drag(aircraft, cond, weight, wave_curve=cache.curve, thrust_model=model)
        c = dict(res.components)
        cl = res.cl_trim
        if band == "raw":
            c["wave"] = max(raw_wave_d_over_q(cache, mach, cl) * cond.q, c["wave"])
        comps[(model, band)] = c
    model_full = MassModel.from_aircraft(aircraft, engine_x=0.8 * aircraft.body.length)
    inlet_rows: list[InletRow] = []
    spec, n_eng = resolve_engine(aircraft.engine_name)
    for model in ("pessimistic", "cycle"):
        mdot = n_eng * net_thrust(spec, cond, model, pitot_recovery(mach)).mass_flow
        a0 = ideal_capture_area(cond, mdot)
        inl = pitot_inlet(cond, aircraft.flow_through.inlet_area, mdot)
        inlet_rows.append(
            InletRow(
                model,
                mdot,
                2000.0 * math.sqrt(a0 / math.pi),
                inl.mass_flow_ratio,
                inl.spillage_drag_N,
            )
        )
    return Analysis(
        name=aircraft.name,
        mach=mach,
        altitude_m=altitude_m,
        mass_kg=model_full.total_mass(),
        max_mach=max_level_mach_bands(aircraft, altitude_m, cache=cache),
        deficit=thrust_deficit(aircraft, altitude_m, cache=cache),
        thrust={
            "pessimistic": thrust_N(aircraft, altitude_m, mach, "pessimistic"),
            "cycle": thrust_N(aircraft, altitude_m, mach, "cycle"),
        },
        components=comps,
        cl_trim=cl,
        stability_full=static_margin(aircraft, mach, model_full),
        stability_empty=static_margin(aircraft, mach, model_full.with_fuel_fraction(0.0)),
        fuel_kg=model_full.fuel_mass(),
        inlet_dia_mm=2000.0 * math.sqrt(aircraft.flow_through.inlet_area / math.pi),
        inlet=tuple(inlet_rows),
        cache=cache,
    )


def _fmt_mach(m: float | None) -> str:
    return "none (T<D, M>=0.3)" if m is None else f"{m:.2f}"


def headline(a: Analysis) -> list[str]:
    """Headline lines: max level Mach band and thrust deficit at M1.0."""
    vals = [m if m is not None else 0.0 for m in a.max_mach.values()]
    lo, hi = min(vals), max(vals)
    rows = [r for r in a.deficit.rows if r.mach == 1.0]
    d_lo = min(r.deficit_N for r in rows)
    d_hi = max(r.deficit_N for r in rows)
    sustain = "CANNOT sustain Mach 1.0" if d_lo > 0 else "may sustain Mach 1.0 (optimistic)"
    return [
        f"HEADLINE ({a.name}, ISA h={a.altitude_m:.0f} m, {a.mass_kg:.1f} kg)",
        f"Max level Mach: {lo:.2f} - {hi:.2f}  (pessimistic/raw ... cycle/fairing)",
        f"Thrust deficit at M1.0: {d_lo:.0f} - {d_hi:.0f} N  (required - available) -> {sustain}",
    ]


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def render_markdown(a: Analysis) -> str:
    """Markdown report (also used for console output); headline first."""
    lines: list[str] = [f"# sonicrc analysis: {a.name}", ""]
    lines += ["**" + x + "**  " for x in headline(a)]
    lines += ["", "## Max level Mach and thrust deficit", ""]
    rows = [[mod, band, _fmt_mach(a.max_mach[(mod, band)])] for mod, band in PAIRS]
    lines += _table(["thrust model", "drag band", "max level Mach"], rows)
    lines += [""]
    rows = [
        [
            f"{r.mach:.2f}",
            r.model,
            r.band,
            f"{r.required_N:.0f}",
            f"{r.available_N:.0f}",
            f"{r.deficit_N:+.0f}",
            f"{r.thrust_ratio:.2f}",
        ]
        for r in a.deficit.rows
    ]
    lines += _table(
        ["Mach", "thrust", "drag", "required N", "available N", "deficit N", "D/T"], rows
    )
    lines += ["", f"## Drag breakdown at M{a.mach:.2f} (N, C_L={a.cl_trim:.3f} on ref area)", ""]
    names = [c for c in COMPONENT_ORDER if c in a.components[PAIRS[0]]]
    friction = sorted(c for c in a.components[PAIRS[0]] if c not in COMPONENT_ORDER)
    pair_hdr = [f"{m[:4]}/{b}" for m, b in PAIRS]
    rows = [[c] + [f"{a.components[p][c]:.1f}" for p in PAIRS] for c in [*friction, *names]]
    rows.append(["**total**"] + [f"**{sum(a.components[p].values()):.1f}**" for p in PAIRS])
    rows.append(["thrust available"] + [f"{a.thrust[m]:.1f}" for m, _ in PAIRS])
    lines += _table(["component", *pair_hdr], rows)
    lines += [
        "",
        "pess = pessimistic thrust floor, cycl = optimistic cycle model; fairing = "
        "Korn/Lock wave drag, raw = Harris normal slice. Uncertainty bands, not errors.",
        "",
    ]
    lines += [f"## CG / neutral point / static margin at M{a.mach:.2f}", ""]
    rows = []
    for label, s in (("fuel full", a.stability_full), ("fuel empty", a.stability_empty)):
        rows.append([label, f"{s.x_cg:.3f}", f"{s.x_np:.3f}", f"{s.static_margin_pct:+.0f}"])
    lines += _table(["case", "CG x [m]", "NP x [m]", "static margin [% MAC]"], rows)
    lines += [""]
    if a.stability_full.static_margin_pct > 30.0:
        lines += ["Very nose-heavy: margin far above a tailless delta's trimmable range.", ""]
    ok = "OK" if a.mass_kg <= MASS_LIMIT_KG else "OVER LIMIT"
    lines += [
        "## Mass",
        "",
        f"Total {a.mass_kg:.2f} kg vs {MASS_LIMIT_KG:.0f} kg limit "
        f"({MASS_LIMIT_KG - a.mass_kg:+.2f} kg margin): **{ok}** (fuel {a.fuel_kg:.2f} kg).",
        "",
    ]
    lines += [
        f"## Inlet sizing at M{a.mach:.2f}",
        "",
        f"Installed inlet diameter {a.inlet_dia_mm:.1f} mm.",
        "",
    ]
    rows = [
        [
            r.model,
            f"{r.mass_flow:.3f}",
            f"{r.ideal_capture_dia_mm:.1f}",
            f"{r.mass_flow_ratio:.3f}",
            f"{r.additive_drag_N:.1f}",
        ]
        for r in a.inlet
    ]
    lines += _table(
        ["engine flow", "mdot kg/s", "ideal capture dia mm", "MFR", "additive drag N"], rows
    )
    lines += [""]
    return "\n".join(lines)
