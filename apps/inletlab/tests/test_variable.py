"""Variable-geometry, wiring and schedule tests."""

import math

import pytest
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.propulsion.data import resolve_engine

from inletlab.geometry import AxiSpike, Pitot
from inletlab.matching import installed_thrust, size_capture_area
from inletlab.variable import (
    VariableInlet,
    evaluate,
    optimise_schedule,
)

ENG = "P350-PRO-S"
SPEC = resolve_engine(ENG)[0]
AC = size_capture_area(SPEC, FlightCondition(1.0, 0.0))
R = math.sqrt(AC / math.pi)
MACHS = (0.0, 0.3, 0.6, 0.9, 1.1, 1.3)
SPIKE = AxiSpike.on_lip(1.3, math.radians(12.0), R)
VAR = VariableInlet(SPIKE, spike_x_range=(0.6 * SPIKE.tip_x, 1.4 * SPIKE.tip_x),
                    door_area_max=0.3 * AC)


@pytest.fixture(scope="module")
def sched():
    return optimise_schedule(VAR, SPEC, machs=MACHS)


def test_wiring_reproduces_pitot_numbers() -> None:
    for m in (0.3, 0.9, 1.3):
        c = FlightCondition(m, 0.0)
        ref = installed_thrust(SPEC, c, AC)
        ev = evaluate(Pitot(R), SPEC, c, cowl_drag_in_airframe=False)
        assert ev.installed.installed_N == pytest.approx(ref.installed_N, rel=1e-9)
        assert ev.installed.point.recovery == pytest.approx(ref.point.recovery, rel=1e-9)


def test_cowl_drag_flag() -> None:
    c = FlightCondition(1.3, 0.0)
    on = evaluate(Pitot(R), SPEC, c, cowl_drag_in_airframe=True).installed
    off = evaluate(Pitot(R), SPEC, c, cowl_drag_in_airframe=False).installed
    assert on.drag.cowl_pressure_N == 0.0 and on.drag.cowl_friction_N == 0.0
    assert on.installed_N - off.installed_N == pytest.approx(off.drag.cowl_pressure_N
                                                             + off.drag.cowl_friction_N)


def test_doors_raise_low_mach_recovery() -> None:
    c = FlightCondition(0.3, 0.0)
    shut = evaluate(Pitot(R), SPEC, c).installed.point
    open_ = evaluate(Pitot(R), SPEC, c, door_area=0.3 * AC).installed.point
    assert shut.recovery < 0.9
    assert open_.recovery > shut.recovery + 0.05
    assert open_.mfr < shut.mfr


def test_doors_ignored_supersonic() -> None:
    c = FlightCondition(1.2, 0.0)
    a = evaluate(Pitot(R), SPEC, c)
    b = evaluate(Pitot(R), SPEC, c, door_area=0.3 * AC)
    assert a.installed.installed_N == b.installed.installed_N


def test_variable_not_worse_than_fixed(sched) -> None:
    for p in sched.points:
        assert p.variable_N >= p.fixed_N - 1e-9
    assert sched.points[0].gain_N > 10.0  # doors help static / take-off


def test_schedule_respects_limits(sched) -> None:
    lo, hi = VAR.spike_x_range
    for p in sched.points:
        s = p.setting
        assert 0.0 <= s.door_area <= VAR.door_area_max + 1e-12
        if s.spike_x is not None:
            assert lo - 1e-12 <= s.spike_x <= hi + 1e-12
        if p.mach > 0.6:
            assert s.door_area == 0.0
        assert p.variable_mode not in ("buzz", "starved")
    assert sched.stroke["door_area"] <= VAR.door_area_max + 1e-12
    assert "gain" in sched.table()
