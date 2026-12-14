"""Variable-geometry inlet: evaluate() wiring, blow-in doors, Mach schedule optimiser.

``evaluate`` runs shocks.analyze (external system) then matching.installed_thrust (engine match
and drag). Blow-in doors (open at M <= door_max_mach) are modelled as extra throat/capture area
cd*A_door ingesting near-free-stream air, with a small total-pressure penalty; they relieve the
MFR >> 1 lip-separation suction of a sharp-lip inlet at take-off (Seddon & Goldsmith ch. 7).
Translating spike / cowl change the effective cone-tip station (tip_x - cowl_dx relative to the
lip); ramp scaling multiplies all ramp angles. The schedule picks, per Mach, the actuator
setting maximising installed thrust subject to: attached external shocks, no buzz (subcritical
MFR >= buzz limit + margin), not starved (unstart). SI units; Mach 0 is evaluated at M 0.05.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.propulsion.data import resolve_engine
from sonicrc.propulsion.engine import EngineSpec

from inletlab import shocks
from inletlab.diffuser import Diffuser
from inletlab.geometry import AxiSpike, InletGeometry, Ramp2D
from inletlab.matching import EntryConditions, InstalledThrust, buzz_limit_mfr, installed_thrust

MACH_GRID = (0.0, 0.3, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)
M_STATIC = 0.05  # Mach used for the static (M = 0) grid point
DOOR_CD = 0.7  # door discharge coefficient [-]
DOOR_LOSS = 0.03  # total-pressure loss of the door stream [-]


@dataclass(frozen=True)
class Evaluation:
    """Wired result: installed thrust, external flow and the matcher inputs."""

    installed: InstalledThrust
    external: shocks.ExternalFlow
    entry: EntryConditions

    @property
    def feasible(self) -> bool:
        """Attached shocks, not buzzing, not starved."""
        pt = self.installed.point
        return self.external.attached and pt.mode not in ("buzz", "starved")


def entry_conditions(ext: shocks.ExternalFlow) -> EntryConditions:
    """Map the external-flow result to matcher inputs (capture limit only when supersonic)."""
    if ext.mach <= 1.0:
        return EntryConditions(ext.recovery, math.inf, ext.mach)
    return EntryConditions(ext.recovery, ext.mfr, ext.throat_mach)


def evaluate(
    inlet: InletGeometry,
    engine: str | EngineSpec,
    cond: FlightCondition,
    *,
    throat_ratio: float = 1.0,
    diffuser_area_ratio: float = 2.0,
    door_area: float = 0.0,
    door_max_mach: float = 0.6,
    lip_suction_fraction: float | None = None,
    buzz_mfr: float | None = None,
    cowl_max_area: float | None = None,
    cowl_drag_in_airframe: bool = True,
) -> Evaluation:
    """Installed thrust [N] of ``inlet`` on ``engine`` at ``cond`` (shocks.analyze -> matching).

    Throat = throat_ratio * entry_area; ``door_area`` [m^2] is ignored above ``door_max_mach``.
    ``cowl_drag_in_airframe`` (default True) drops cowl friction/wave drag (airframe has it).
    """
    spec = resolve_engine(engine)[0] if isinstance(engine, str) else engine
    ext = shocks.analyze(inlet, cond.mach)
    entry = entry_conditions(ext)
    a_c = inlet.capture_area
    a_th = throat_ratio * inlet.entry_area
    dif = Diffuser.conical(a_th, diffuser_area_ratio)
    d_eff = DOOR_CD * door_area if (door_area > 0.0 and cond.mach <= door_max_mach) else 0.0
    if d_eff > 0.0:
        a_c += d_eff
        entry = replace(entry, recovery=entry.recovery * (1.0 - DOOR_LOSS * d_eff / (a_th + d_eff)))
        dif = Diffuser(a_th + d_eff, dif.face_area, dif.length)
    inst = installed_thrust(
        spec, cond, a_c, dif, entry, lip_suction_fraction=lip_suction_fraction,
        lip_bluntness=inlet.lip_bluntness,
        cowl_max_area=cowl_max_area, buzz_mfr=buzz_mfr,
        cowl_drag_in_airframe=cowl_drag_in_airframe,
    )
    return Evaluation(inst, ext, entry)


@dataclass(frozen=True)
class Setting:
    """Actuator setting: spike tip station [m] (None = base), cowl shift aft [m], ramp-angle
    scale [-], door area [m^2]."""

    spike_x: float | None = None
    cowl_dx: float = 0.0
    ramp_scale: float = 1.0
    door_area: float = 0.0


@dataclass(frozen=True)
class VariableInlet:
    """Base geometry plus actuator ranges (lo, hi). Zero-width ranges mean fixed."""

    base: InletGeometry
    spike_x_range: tuple[float, float] | None = None  # absolute x_tip bounds (< 0)
    cowl_dx_range: tuple[float, float] = (0.0, 0.0)
    ramp_scale_range: tuple[float, float] = (1.0, 1.0)
    door_area_max: float = 0.0

    def geometry(self, s: Setting) -> InletGeometry:
        """Base geometry moved to setting ``s``."""
        b = self.base
        if isinstance(b, AxiSpike):
            x = b.tip_x if s.spike_x is None else s.spike_x
            return replace(b, tip_x=x - s.cowl_dx)
        if isinstance(b, Ramp2D):
            ang = tuple(a * s.ramp_scale for a in b.ramp_angles)
            return replace(b, ramp_angles=ang, apex_x=b.apex_x - s.cowl_dx)
        return b

    def candidates(self, mach: float, n: int = 17) -> list[Setting]:
        """Setting grid for ``mach``, nominal first (ties keep the nominal)."""
        b = self.base
        doors = [0.0] + (list(np.linspace(0, self.door_area_max, 5)[1:]) if mach <= 0.6 else [])
        xs: list[float | None] = [None]
        if isinstance(b, AxiSpike) and self.spike_x_range and mach > 1.0:
            xs += [float(x) for x in np.linspace(*self.spike_x_range, n)]
        cs = [0.0] + ([float(c) for c in np.linspace(*self.cowl_dx_range, 5)]
                      if self.cowl_dx_range[1] > self.cowl_dx_range[0] and mach > 1.0 else [])
        ramp_var = self.ramp_scale_range[1] > self.ramp_scale_range[0]
        rs = [1.0] + ([float(r) for r in np.linspace(*self.ramp_scale_range, 7)]
                      if isinstance(b, Ramp2D) and ramp_var and mach > 1.0 else [])
        return [Setting(x, c, r, d) for d in doors for x in xs for c in cs for r in rs]


@dataclass(frozen=True)
class SchedulePoint:
    """Optimal setting and result at one Mach."""

    mach: float
    setting: Setting
    fixed_N: float
    variable_N: float
    fixed_mode: str
    variable_mode: str
    variable_recovery: float
    fixed_recovery: float
    variable_mfr: float
    fixed_mfr: float

    @property
    def gain_N(self) -> float:
        """Installed-thrust gain of variable over fixed [N]."""
        return self.variable_N - self.fixed_N


@dataclass(frozen=True)
class Schedule:
    """Optimised schedule with actuator strokes and the fixed-vs-variable table."""

    points: tuple[SchedulePoint, ...]

    @property
    def stroke(self) -> dict[str, float]:
        """Actuator travel (max - min over the schedule): spike_x [m], cowl_dx [m],
        ramp_scale [-], door_area [m^2]."""
        s = [p.setting for p in self.points]
        sx = [x.spike_x for x in s if x.spike_x is not None]
        return {
            "spike_x": max(sx) - min(sx) if sx else 0.0,
            "cowl_dx": max(x.cowl_dx for x in s) - min(x.cowl_dx for x in s),
            "ramp_scale": max(x.ramp_scale for x in s) - min(x.ramp_scale for x in s),
            "door_area": max(x.door_area for x in s) - min(x.door_area for x in s),
        }

    def table(self) -> str:
        """Fixed-vs-variable installed thrust per Mach as text."""
        rows = ["  M   fixed[N]  var[N]  gain[N]  rec_f  rec_v  mfr_v  mode_v"
                "      spike_x  door[cm2]"]
        for p in self.points:
            sx = "   -  " if p.setting.spike_x is None else f"{p.setting.spike_x:7.4f}"
            rows.append(
                f"{p.mach:4.2f} {p.fixed_N:9.1f} {p.variable_N:7.1f} {p.gain_N:8.2f} "
                f"{p.fixed_recovery:6.3f} {p.variable_recovery:6.3f} {p.variable_mfr:6.2f} "
                f"{p.variable_mode:<11} {sx} {p.setting.door_area * 1e4:8.2f}"
            )
        return "\n".join(rows)


def optimise_schedule(
    var: VariableInlet,
    engine: str | EngineSpec,
    altitude: float = 0.0,
    machs: tuple[float, ...] = MACH_GRID,
    *,
    buzz_margin: float = 0.05,
    throat_ratio: float = 1.0,
    diffuser_area_ratio: float = 2.0,
    cowl_drag_in_airframe: bool = True,
) -> Schedule:
    """Per-Mach setting maximising installed thrust s.t. attached, mfr >= buzz + margin, not
    starved. The fixed reference is the base geometry with doors closed. If no candidate is
    feasible the fixed setting is kept."""
    spec = resolve_engine(engine)[0] if isinstance(engine, str) else engine
    bz = buzz_limit_mfr() + buzz_margin
    kw = dict(throat_ratio=throat_ratio, diffuser_area_ratio=diffuser_area_ratio,
              cowl_drag_in_airframe=cowl_drag_in_airframe)
    out: list[SchedulePoint] = []
    for m in machs:
        cond = FlightCondition(max(m, M_STATIC), altitude)
        fixed = evaluate(var.base, spec, cond, **kw)  # type: ignore[arg-type]
        best, best_s, best_t = fixed, Setting(), -math.inf
        fixed_ok = fixed.feasible and not (cond.mach > 1.0 and fixed.installed.point.mfr < bz
                                           and fixed.installed.point.mode == "subcritical")
        if fixed_ok:
            best_t = fixed.installed.installed_N
        for s in var.candidates(m):
            try:
                ev = evaluate(var.geometry(s), spec, cond, door_area=s.door_area, **kw)  # type: ignore[arg-type]
            except ValueError:
                continue
            pt = ev.installed.point
            if not ev.feasible or (cond.mach > 1.0 and pt.mode == "subcritical" and pt.mfr < bz):
                continue
            if ev.installed.installed_N > best_t + 1e-9:
                best, best_s, best_t = ev, s, ev.installed.installed_N
        fp, bp = fixed.installed.point, best.installed.point
        out.append(SchedulePoint(
            m, best_s, fixed.installed.installed_N, best.installed.installed_N, fp.mode, bp.mode,
            bp.recovery, fp.recovery, bp.mfr, fp.mfr))
    return Schedule(tuple(out))
