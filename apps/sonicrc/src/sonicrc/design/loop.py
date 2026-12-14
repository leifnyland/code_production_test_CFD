"""Design loop: wing move -> area-rule body optimisation -> CG shift to target SM -> analysis.

Units: SI (m, kg, N); static margin as a fraction of the reference MAC (0.10 = 10 % MAC).
Static margin is evaluated at ``mach`` with full tanks. Movable items are moved axially
(equal moment share, see ``mass.model.cg_shift_to_target``) within the body; if the CG target
cannot be reached, a ``ballast`` item is added (nose ballast to move CG forward, tail ballast
to move it aft) and its mass is counted in the total.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from sonicrc.aero.stability import neutral_point_x
from sonicrc.geometry.aircraft import Aircraft, MassItem
from sonicrc.mass.model import MASS_LIMIT_KG, MassModel, cg_shift_to_target, is_engine_item
from sonicrc.optimize.area_rule import AreaRuleResult, optimize_body
from sonicrc.optimize.sweep import with_wing_apex
from sonicrc.report.markdown import Analysis, analyze_aircraft

DEFAULT_MOVABLE: tuple[str, ...] = ("battery", "avionics", "fuel", "ballast")
X_MIN_FRAC = 0.05  # movable items stay within [5 %, 90 %] of body length
X_MAX_FRAC = 0.90
BALLAST_NAME = "ballast"
BALLAST_NOSE_FRAC = 0.06
BALLAST_TAIL_FRAC = 0.95


@dataclass(frozen=True)
class DesignResult:
    """Outcome of one design iteration; ``aircraft`` is the new (moved/optimised/balanced) one."""

    aircraft: Aircraft
    baseline: Aircraft
    analysis: Analysis
    optimisation: AreaRuleResult | None
    wing_apex: float
    target_sm_mac: float
    sm_mac: float  # achieved static margin / MAC at ``mach``, full tanks
    x_cg: float
    x_np: float
    moved_items: dict[str, float]  # item name -> axial move dx [m] (positive aft)
    ballast_kg: float  # ballast added to reach the target (0 if none needed)
    ballast_x: float
    mass_kg: float
    mass_ok: bool
    max_mach_lo: float
    max_mach_hi: float
    deficit_m1_best_N: float  # smallest deficit at M1.0 (cycle thrust / fairing drag)
    deficit_m1_worst_N: float  # largest deficit at M1.0 (pessimistic thrust / raw drag)
    wave_drag_before_n: float  # at ``mach`` before / after the body optimisation
    wave_drag_after_n: float
    mach: float
    altitude_m: float


def _resolve_movable(items: Sequence[MassItem], movable: Sequence[str]) -> list[str]:
    """Item names matched by ``movable`` (exact, else substring); never engine or ``*system``."""
    names: list[str] = []
    for key in movable:
        exact = [m.name for m in items if m.name == key]
        loose = [
            m.name
            for m in items
            if key.lower() in m.name.lower() and "system" not in m.name.lower()
        ]
        for n in exact or loose:
            if not is_engine_item(n) and n not in names:
                names.append(n)
    return names


def _cg_x(aircraft: Aircraft) -> float:
    return float(MassModel.from_aircraft(aircraft, engine_x=0.8 * aircraft.body.length).cg()[0])


def balance_cg(
    aircraft: Aircraft, target_x: float, movable: Sequence[str] = DEFAULT_MOVABLE
) -> tuple[Aircraft, dict[str, float], float, float]:
    """Shift movable items (clamped to the body), then ballast; (aircraft, moves, kg, ballast x)."""
    ln = aircraft.body.length
    lo, hi = X_MIN_FRAC * ln, X_MAX_FRAC * ln
    names = _resolve_movable(aircraft.mass_items, movable)
    moves: dict[str, float] = {}
    ac = aircraft
    if names:
        model = MassModel.from_aircraft(ac, engine_x=0.8 * ln)
        dx = cg_shift_to_target(model, target_x, names)
        items = []
        for m in ac.mass_items:
            if m.name in dx:
                x_new = min(max(m.x + dx[m.name], lo), hi)
                moves[m.name] = moves.get(m.name, 0.0) + (x_new - m.x)
                items.append(m._replace(x=x_new))
            else:
                items.append(m)
        ac = replace(ac, mass_items=tuple(items))
    # Residual after clamping: add ballast at the nose (CG too far aft) or tail (too far fwd).
    model = MassModel.from_aircraft(ac, engine_x=0.8 * ln)
    mass, cg = model.total_mass(), float(model.cg()[0])
    ballast_kg, ballast_x = 0.0, 0.0
    if abs(cg - target_x) > 1e-6:
        ballast_x = (BALLAST_NOSE_FRAC if cg > target_x else BALLAST_TAIL_FRAC) * ln
        ballast_kg = mass * (cg - target_x) / (target_x - ballast_x)
        if ballast_kg > 0.0:
            existing = [m for m in ac.mass_items if m.name == BALLAST_NAME]
            if existing:  # merge: one ballast item at the new combined moment centre
                e = existing[0]
                tot = e.mass_kg + ballast_kg
                x_comb = (e.mass_kg * e.x + ballast_kg * ballast_x) / tot
                merged = tuple(
                    m._replace(mass_kg=tot, x=x_comb) if m.name == BALLAST_NAME else m
                    for m in ac.mass_items
                )
                ac = replace(ac, mass_items=merged)
            else:
                new = MassItem(BALLAST_NAME, ballast_kg, ballast_x, 0.0, 0.0)
                ac = replace(ac, mass_items=(*ac.mass_items, new))
        else:
            ballast_kg = 0.0
    return ac, moves, ballast_kg, ballast_x


def design_point(
    aircraft: Aircraft,
    *,
    wing_apex: float | None = None,
    target_sm_mac: float = 0.10,
    movable: Sequence[str] = DEFAULT_MOVABLE,
    mach: float = 1.04,
    alt: float = 0.0,
    optimise: bool = True,
    machs: Sequence[float] | None = None,
    weights: Sequence[float] | None = None,
) -> DesignResult:
    """Run the design loop once and analyse the result (a few tens of seconds).

    ``machs``/``weights``: multi-point body optimisation (see ``optimize_body``); ``None`` is
    the single-point optimisation at ``mach``.
    """
    ac = with_wing_apex(aircraft, wing_apex) if wing_apex is not None else aircraft
    apex = ac.wing("wing").x_apex
    opt: AreaRuleResult | None = None
    if optimise:
        opt = optimize_body(ac, mach, alt, machs=machs, weights=weights)
        # Never accept a body worse than the input (the envelope can force a worse start).
        if opt.dq_before and machs is not None:
            w = [1.0] * len(machs) if weights is None else list(weights)
            rel = sum(
                wk * opt.dq_after[float(m)] / opt.dq_before[float(m)]
                for m, wk in zip(machs, w, strict=True)
            )
            better = rel <= sum(w)
        else:
            better = opt.drag_after_n <= opt.drag_before_n
        if better:
            ac = opt.aircraft
    x_np = neutral_point_x(ac, mach)
    target_x = x_np - target_sm_mac * ac.ref_length
    # Ballast mass moves the CG by itself but not the NP, so one pass is exact.
    ac, moves, ballast_kg, ballast_x = balance_cg(ac, target_x, movable)
    ac = replace(ac, name=f"{aircraft.name}_design")
    an = analyze_aircraft(ac, mach, alt)
    x_cg = _cg_x(ac)
    sm = (neutral_point_x(ac, mach) - x_cg) / ac.ref_length
    vals = [m if m is not None else 0.0 for m in an.max_mach.values()]
    m1 = [r.deficit_N for r in an.deficit.rows if r.mach == 1.0]
    return DesignResult(
        aircraft=ac,
        baseline=aircraft,
        analysis=an,
        optimisation=opt,
        wing_apex=apex,
        target_sm_mac=target_sm_mac,
        sm_mac=sm,
        x_cg=x_cg,
        x_np=neutral_point_x(ac, mach),
        moved_items=moves,
        ballast_kg=ballast_kg,
        ballast_x=ballast_x,
        mass_kg=an.mass_kg,
        mass_ok=an.mass_kg <= MASS_LIMIT_KG,
        max_mach_lo=min(vals),
        max_mach_hi=max(vals),
        deficit_m1_best_N=min(m1),
        deficit_m1_worst_N=max(m1),
        wave_drag_before_n=opt.drag_before_n if opt else float("nan"),
        wave_drag_after_n=min(opt.drag_after_n, opt.drag_before_n) if opt else float("nan"),
        mach=mach,
        altitude_m=alt,
    )
