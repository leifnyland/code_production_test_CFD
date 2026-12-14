"""Level-flight performance: thrust-vs-drag with uncertainty bands, max Mach, acceleration, dash.

Units: SI (N, m, s, kg); Mach dimensionless; excess power in W/N = m/s (specific excess power).

Every thrust-vs-drag output carries a 2 x 2 uncertainty band (never a single number):
* thrust model: ``pessimistic`` (static Ve, floor) and ``cycle`` (optimistic bound), T07 review log;
* drag band: ``fairing`` (default Korn/Lock quartic fairing into Harris at M = 1.05) and ``raw``
  (upper bound: Harris normal-slice wave drag at M <= 1.05, the M = 1 value ramped in with the same
  quartic from Mcr, then linear to the M = 1.05 anchor).
Inlet spillage inside the drag build-up uses the mass flow of the paired thrust model, so each
(model, band) pair is self-consistent.

The headline design metric is ``thrust_deficit``: required thrust (= drag) at M = 1.0 and 1.05
minus available thrust. ``max_level_mach`` returns None when T < D at every scanned Mach.
Wave curves are expensive (~0.7 s per Harris anchor): build one ``AeroCache`` per aircraft
geometry and reuse it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from sonicrc.aero.buildup import total_drag
from sonicrc.aero.transonic import (
    M_PEAK,
    WaveDragCurve,
    aircraft_mdd,
    build_wave_curve,
    critical_mach_from_mdd,
)
from sonicrc.aero.wave_drag import harris_wave_drag
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.core.constants import G0
from sonicrc.core.gasdynamics import pitot_recovery
from sonicrc.geometry.aircraft import Aircraft
from sonicrc.mass.model import MassModel
from sonicrc.propulsion.data import resolve_engine
from sonicrc.propulsion.engine import ThrustModel, net_thrust
from sonicrc.propulsion.table import ThrustTable

FloatArray = NDArray[np.float64]
DragBand = Literal["fairing", "raw"]
MODELS: tuple[ThrustModel, ...] = ("pessimistic", "cycle")
BANDS: tuple[DragBand, ...] = ("fairing", "raw")
Pair = tuple[ThrustModel, DragBand]
PAIRS: tuple[Pair, ...] = tuple((m, b) for m in MODELS for b in BANDS)

MACH_SCAN_LO: float = 0.3
MACH_SCAN_HI: float = 1.3
MACH_SCAN_STEP: float = 0.025
DEFICIT_MACHS: tuple[float, ...] = (1.0, 1.05)

ThrustFn = Callable[[float], float]  # Mach -> net thrust [N]
DragFn = Callable[[float, float], float]  # (Mach, weight [N]) -> drag [N]
FuelFlowFn = Callable[[float], float]  # Mach -> fuel flow [kg/s]


@dataclass(frozen=True)
class AeroCache:
    """Aircraft plus its expensive wave-drag data (Harris anchors and M = 1 normal slice)."""

    aircraft: Aircraft
    curve: WaveDragCurve
    harris_m1: float  # raw Harris normal-slice D/q at M = 1 [m^2]

    def with_aircraft(self, aircraft: Aircraft) -> AeroCache:
        """Same wave data for an aircraft whose wave-relevant geometry is unchanged."""
        return replace(self, aircraft=aircraft)


def build_aero_cache(aircraft: Aircraft, mach_max: float = MACH_SCAN_HI + 0.05) -> AeroCache:
    """Build wave data once per geometry (~0.7 s per anchor; ``mach_max`` 1.05 is cheapest)."""
    curve = build_wave_curve(aircraft, mach_max)
    return AeroCache(aircraft, curve, harris_wave_drag(aircraft, 1.0).d_over_q)


def aircraft_mass_kg(aircraft: Aircraft, fuel_fraction: float = 1.0) -> float:
    """Total mass [kg] with fuel scaled to ``fuel_fraction`` of the full tank."""
    return _mass_model(aircraft, fuel_fraction).total_mass()


def _mass_model(aircraft: Aircraft, fuel_fraction: float) -> MassModel:
    return MassModel.from_aircraft(
        aircraft, engine_x=0.8 * aircraft.body.length
    ).with_fuel_fraction(fuel_fraction)


def raw_wave_d_over_q(cache: AeroCache, mach: float, cl: float) -> float:
    """Upper-bound wave drag area D/q [m^2]: Harris normal slice for M <= 1.05 (see module)."""
    fair = float(cache.curve.d_over_q(mach, aircraft_mdd(cache.aircraft, cl))[0])
    if mach > M_PEAK:
        return fair
    mcr = min(critical_mach_from_mdd(aircraft_mdd(cache.aircraft, cl)), M_PEAK - 0.05)
    if mach <= mcr:
        return 0.0
    h1, h105 = cache.harris_m1, cache.curve.d_over_q_anchor[0]
    if mach < 1.0:
        raw = h1 * ((mach - mcr) / (1.0 - mcr)) ** 4
    else:
        raw = h1 + (h105 - h1) * (mach - 1.0) / (M_PEAK - 1.0)
    return max(raw, fair)


def _table(aircraft: Aircraft) -> ThrustTable:
    if aircraft.thrust_table is None:
        raise ValueError("thrust model 'installed' needs a thrust_table")
    return aircraft.thrust_table


def thrust_N(aircraft: Aircraft, altitude: float, mach: float, model: ThrustModel) -> float:
    """Net installed thrust [N] of the aircraft's engine (pitot inlet recovery for 'cycle').

    Model 'installed' interpolates the aircraft's thrust table (already installed, in N).
    """
    if model == "installed":
        return _table(aircraft).thrust(mach, altitude)
    cond = FlightCondition(mach, altitude)
    spec, n_eng = resolve_engine(aircraft.engine_name)
    return n_eng * net_thrust(spec, cond, model, pitot_recovery(mach)).thrust_N


def fuel_flow_kg_s(aircraft: Aircraft, altitude: float, mach: float, model: ThrustModel) -> float:
    """Full-throttle fuel flow [kg/s] of the aircraft's engine."""
    if model == "installed":
        return _table(aircraft).fuel_flow(mach, altitude)
    cond = FlightCondition(mach, altitude)
    spec, n_eng = resolve_engine(aircraft.engine_name)
    return n_eng * net_thrust(spec, cond, model, pitot_recovery(mach)).fuel_flow


def drag_N(
    cache: AeroCache,
    altitude: float,
    mach: float,
    weight_N: float,
    model: ThrustModel = "cycle",
    band: DragBand = "fairing",
) -> float:
    """Trimmed level-flight drag [N] for a (thrust model, drag band) pair."""
    cond = FlightCondition(mach, altitude)
    res = total_drag(cache.aircraft, cond, weight_N, wave_curve=cache.curve, thrust_model=model)
    total = res.total_N
    if band == "raw":
        raw = raw_wave_d_over_q(cache, mach, res.cl_trim) * cond.q
        total += raw - res.components["wave"]
    elif band != "fairing":
        raise ValueError(f"unknown drag band {band!r}")
    return total


@dataclass(frozen=True)
class ThrustDragCurve:
    """Thrust and drag [N] versus Mach at one altitude and weight, for all (model, band) pairs."""

    machs: FloatArray
    altitude_m: float
    weight_N: float
    thrust: dict[ThrustModel, FloatArray]
    drag: dict[Pair, FloatArray]

    def excess(self, model: ThrustModel, band: DragBand) -> FloatArray:
        """Thrust minus drag [N] for one (model, band) pair."""
        return self.thrust[model] - self.drag[(model, band)]

    def band_excess(self) -> tuple[FloatArray, FloatArray]:
        """(worst, best) excess thrust [N]: pessimistic/raw and cycle/fairing."""
        return self.excess("pessimistic", "raw"), self.excess("cycle", "fairing")


def thrust_drag_curve(
    aircraft: Aircraft,
    altitude: float,
    machs: Sequence[float] | FloatArray,
    *,
    cache: AeroCache | None = None,
    fuel_fraction: float = 1.0,
) -> ThrustDragCurve:
    """Thrust and drag over ``machs`` with the full band (weight at ``fuel_fraction``)."""
    m = np.asarray(machs, dtype=float)
    cache = cache if cache is not None else build_aero_cache(aircraft, float(np.max(m)))
    w = aircraft_mass_kg(aircraft, fuel_fraction) * G0
    thrust = {
        mod: np.array([thrust_N(aircraft, altitude, float(x), mod) for x in m]) for mod in MODELS
    }
    drag = {
        (mod, b): np.array([drag_N(cache, altitude, float(x), w, mod, b) for x in m])
        for mod, b in PAIRS
    }
    return ThrustDragCurve(m, altitude, w, thrust, drag)


def _highest_root(f: Callable[[float], float], lo: float, hi: float, step: float) -> float | None:
    """Highest Mach in [lo, hi] with f >= 0 (f is T - D); None if f < 0 on the whole scan."""
    grid = np.arange(lo, hi + 0.5 * step, step)
    vals = [f(float(x)) for x in grid]
    ok = [i for i, v in enumerate(vals) if v >= 0.0]
    if not ok:
        return None
    i = ok[-1]
    if i == len(grid) - 1:
        return float(grid[i])
    return float(brentq(f, grid[i], grid[i + 1], xtol=1e-6))


def max_level_mach(
    aircraft: Aircraft,
    altitude: float,
    model: ThrustModel = "cycle",
    band: DragBand = "fairing",
    *,
    cache: AeroCache | None = None,
    fuel_fraction: float = 1.0,
    mach_lo: float = MACH_SCAN_LO,
    mach_hi: float = MACH_SCAN_HI,
) -> float | None:
    """Highest Mach with T >= D in level flight, or None if T < D everywhere on the scan.

    Returns ``mach_hi`` if thrust still exceeds drag at the top of the scan.
    """
    cache = cache if cache is not None else build_aero_cache(aircraft, mach_hi + 0.05)
    w = aircraft_mass_kg(aircraft, fuel_fraction) * G0

    def f(mach: float) -> float:
        return thrust_N(aircraft, altitude, mach, model) - drag_N(
            cache, altitude, mach, w, model, band
        )

    return _highest_root(f, mach_lo, mach_hi, MACH_SCAN_STEP)


def max_level_mach_bands(
    aircraft: Aircraft,
    altitude: float,
    *,
    cache: AeroCache | None = None,
    fuel_fraction: float = 1.0,
) -> dict[Pair, float | None]:
    """Max level Mach (None = cannot sustain) for all four (model, band) pairs, plus the two
    ("installed", band) pairs when the aircraft carries a thrust table."""
    cache = cache if cache is not None else build_aero_cache(aircraft)
    pairs: tuple[Pair, ...] = PAIRS
    if aircraft.thrust_table is not None:
        pairs += (("installed", "fairing"), ("installed", "raw"))
    return {
        p: max_level_mach(aircraft, altitude, p[0], p[1], cache=cache, fuel_fraction=fuel_fraction)
        for p in pairs
    }


def specific_excess_power(
    aircraft: Aircraft,
    altitude: float,
    machs: Sequence[float] | FloatArray,
    model: ThrustModel = "cycle",
    band: DragBand = "fairing",
    *,
    cache: AeroCache | None = None,
    fuel_fraction: float = 1.0,
) -> FloatArray:
    """Specific excess power Ps = (T - D) V / W [m/s] over ``machs``."""
    curve = thrust_drag_curve(aircraft, altitude, machs, cache=cache, fuel_fraction=fuel_fraction)
    v = np.array([FlightCondition(float(x), altitude).V for x in curve.machs])
    return np.asarray(curve.excess(model, band) * v / curve.weight_N, dtype=float)


# -- thrust deficit (headline design metric) ----------------------------------------------


@dataclass(frozen=True)
class DeficitRow:
    """Required (= drag) versus available thrust [N] at one Mach for one (model, band) pair."""

    mach: float
    model: ThrustModel
    band: DragBand
    required_N: float
    available_N: float

    @property
    def deficit_N(self) -> float:
        """Thrust deficit [N] = required - available (positive = cannot sustain)."""
        return self.required_N - self.available_N

    @property
    def thrust_ratio(self) -> float:
        """Required thrust / available thrust [-] (> 1 = deficit)."""
        return self.required_N / self.available_N if self.available_N > 0.0 else math.inf


@dataclass(frozen=True)
class ThrustDeficit:
    """Thrust deficit table at M = 1.0 and 1.05 over all four (model, band) pairs."""

    rows: tuple[DeficitRow, ...]

    def get(self, mach: float, model: ThrustModel, band: DragBand) -> DeficitRow:
        """Row for one Mach / model / band."""
        for r in self.rows:
            if (r.mach, r.model, r.band) == (mach, model, band):
                return r
        raise KeyError((mach, model, band))

    @property
    def best_N(self) -> float:
        """Smallest deficit [N]: cycle thrust, fairing drag, at the worse of the Mach points."""
        return self._peak("cycle", "fairing")

    @property
    def worst_N(self) -> float:
        """Largest deficit [N]: pessimistic thrust, raw drag, at the worse of the Mach points."""
        return self._peak("pessimistic", "raw")

    def _peak(self, model: ThrustModel, band: DragBand) -> float:
        return max(r.deficit_N for r in self.rows if r.model == model and r.band == band)

    @property
    def sustainable_optimistic(self) -> bool:
        """True if even the optimistic pair has T >= D at every deficit Mach."""
        return self.best_N <= 0.0


def thrust_deficit(
    aircraft: Aircraft,
    altitude: float,
    *,
    machs: Sequence[float] = DEFICIT_MACHS,
    cache: AeroCache | None = None,
    fuel_fraction: float = 1.0,
) -> ThrustDeficit:
    """Required thrust and thrust deficit at M1.0/M1.05 for the 2 x 2 band (headline metric)."""
    cache = cache if cache is not None else build_aero_cache(aircraft, max(machs))
    w = aircraft_mass_kg(aircraft, fuel_fraction) * G0
    rows = tuple(
        DeficitRow(
            float(mach),
            mod,
            b,
            drag_N(cache, altitude, float(mach), w, mod, b),
            thrust_N(aircraft, altitude, float(mach), mod),
        )
        for mach in machs
        for mod, b in PAIRS
    )
    return ThrustDeficit(rows)


# -- acceleration and dash ----------------------------------------------------------------


@dataclass(frozen=True)
class AccelResult:
    """Level acceleration result; time/distance/fuel are NaN when not reachable."""

    reachable: bool
    time_s: float
    distance_m: float
    fuel_kg: float
    mach_limit: float | None  # Mach where T = D stops the acceleration (None if reachable)


def accelerate_generic(
    thrust_fn: ThrustFn,
    drag_fn: DragFn,
    fuel_flow_fn: FuelFlowFn,
    mass_kg: float,
    a_sound: float,
    mach_start: float,
    mach_end: float,
    *,
    n_check: int = 200,
) -> AccelResult:
    """Level acceleration time [s], distance [m], fuel [kg] by ODE in Mach (any T, D, mdot_f).

    dt/dM = m a / (T - D); dx/dM = V dt/dM; dm_f/dM = mdot_f dt/dM, mass decreasing with burn.
    """
    if mach_end <= mach_start:
        raise ValueError("mach_end must exceed mach_start")
    grid = np.linspace(mach_start, mach_end, n_check)
    for i, x in enumerate(grid):
        if thrust_fn(float(x)) - drag_fn(float(x), mass_kg * G0) <= 0.0:
            lim = float(grid[max(i - 1, 0)]) if i > 0 else mach_start
            return AccelResult(False, math.nan, math.nan, math.nan, lim)

    def rhs(mach: float, y: FloatArray) -> list[float]:
        m = mass_kg - y[2]
        dtdm = m * a_sound / (thrust_fn(mach) - drag_fn(mach, m * G0))
        return [dtdm, mach * a_sound * dtdm, fuel_flow_fn(mach) * dtdm]

    sol = solve_ivp(rhs, (mach_start, mach_end), [0.0, 0.0, 0.0], rtol=1e-6, atol=1e-9)
    t, x_m, fuel = (float(v) for v in sol.y[:, -1])
    return AccelResult(True, t, x_m, fuel, None)


def accelerate(
    aircraft: Aircraft,
    mach_start: float,
    mach_end: float,
    altitude: float,
    model: ThrustModel = "cycle",
    band: DragBand = "fairing",
    *,
    cache: AeroCache | None = None,
    fuel_fraction: float = 1.0,
) -> AccelResult:
    """Level acceleration mach_start -> mach_end at ``altitude`` (time, distance, fuel)."""
    cache = cache if cache is not None else build_aero_cache(aircraft, max(mach_end, 1.05))
    atm_a = float(FlightCondition(0.5, altitude).atm.a)
    return accelerate_generic(
        lambda m: thrust_N(aircraft, altitude, m, model),
        lambda m, w: drag_N(cache, altitude, m, w, model, band),
        lambda m: fuel_flow_kg_s(aircraft, altitude, m, model),
        aircraft_mass_kg(aircraft, fuel_fraction),
        atm_a,
        mach_start,
        mach_end,
    )


@dataclass(frozen=True)
class DashResult:
    """Dash at fixed Mach: endurance [s] and range [m] from usable fuel at full throttle."""

    sustainable: bool  # T >= D at the dash Mach
    endurance_s: float  # NaN if not sustainable
    range_m: float  # NaN if not sustainable
    fuel_flow_kg_s: float
    fuel_kg: float


def dash_endurance(
    aircraft: Aircraft,
    altitude: float,
    mach: float = 1.0,
    model: ThrustModel = "cycle",
    band: DragBand = "fairing",
    *,
    cache: AeroCache | None = None,
    fuel_fraction: float = 1.0,
    usable_fraction: float = 1.0,
) -> DashResult:
    """Dash endurance at ``mach`` from fuel (conservative: full-throttle fuel flow)."""
    cache = cache if cache is not None else build_aero_cache(aircraft, max(mach, 1.05))
    fuel = _mass_model(aircraft, fuel_fraction).fuel_mass() * usable_fraction
    w = aircraft_mass_kg(aircraft, fuel_fraction) * G0
    mdot = fuel_flow_kg_s(aircraft, altitude, mach, model)
    ok = thrust_N(aircraft, altitude, mach, model) >= drag_N(cache, altitude, mach, w, model, band)
    t = fuel / mdot if ok and mdot > 0.0 else math.nan
    v = FlightCondition(mach, altitude).V
    return DashResult(ok, t, t * v if ok else math.nan, mdot, fuel)
