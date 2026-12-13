"""Tests for aero/buildup.py (component build-up, spillage credit, base fit, trim CL)."""

from __future__ import annotations

from pathlib import Path

import pytest

from sonicrc.aero.buildup import (
    base_pressure_coeff,
    drag_polar,
    lip_suction_credit,
    total_drag,
)
from sonicrc.aero.friction import parasite_drag
from sonicrc.aero.lift import induced_drag_factor
from sonicrc.aero.transonic import WaveDragCurve
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.geometry.aircraft import load_aircraft
from sonicrc.propulsion.data import get_engine
from sonicrc.propulsion.engine import net_thrust
from sonicrc.propulsion.inlet import pitot_inlet

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"
CURVE = WaveDragCurve(
    (1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0), (4e-3, 3.7e-3, 3.3e-3, 3e-3, 2.9e-3, 2.8e-3, 2.7e-3)
)
W = 22.0 * 9.80665


def test_lip_credit_schedule() -> None:
    """Assumed schedule: 0.5 subsonic, linear fade to 0 at M=1.1."""
    assert lip_suction_credit(0.5) == 0.5
    assert lip_suction_credit(1.0) == pytest.approx(0.25)
    assert lip_suction_credit(1.1) == 0.0 == lip_suction_credit(1.5)


def test_base_cp_fit() -> None:
    """Raymer fit: subsonic -Cp = 0.12+0.13 M^2; supersonic min near M=1.161; continuous."""
    assert base_pressure_coeff(0.5) == pytest.approx(-(0.12 + 0.13 * 0.25))
    assert base_pressure_coeff(2.0) == pytest.approx(-(0.139 + 0.419 * 0.839**2))
    assert abs(base_pressure_coeff(0.9999) - base_pressure_coeff(1.0001)) < 1e-3
    assert abs(base_pressure_coeff(1.1999) - base_pressure_coeff(1.2001)) < 1e-3


def test_total_drag_components_and_trim() -> None:
    """Components complete, CL=W/(qS), induced = K CL^2 q S, friction equals T4 parasite."""
    ac = load_aircraft(BASELINE)
    cond = FlightCondition(1.05, 0.0)
    r = total_drag(ac, cond, W, wave_curve=CURVE)
    assert {"body", "wing", "fin", "excrescence", "base", "wave", "induced", "spillage"} <= set(
        r.components
    )
    assert r.cl_trim == pytest.approx(W / (cond.q * ac.ref_area))
    wing = ac.wing("wing")
    k = induced_drag_factor(wing, 1.05) * ac.ref_area / wing.planform_area()
    assert r.components["induced"] == pytest.approx(k * r.cl_trim**2 * cond.q * ac.ref_area)
    par = parasite_drag(ac, cond)
    for name in ("body", "wing", "fin", "excrescence"):
        assert r.components[name] == pytest.approx(par.components[name])
    assert r.components["wave"] == pytest.approx(4e-3 * cond.q)
    assert r.total_N == pytest.approx(sum(r.components.values()))


def test_spillage_uses_credit() -> None:
    """Spillage = T11 additive drag x (1 - credit); credit override 0 gives the raw value."""
    ac = load_aircraft(BASELINE)
    cond = FlightCondition(0.95, 0.0)
    spec = get_engine(ac.engine_name)
    from sonicrc.core.gasdynamics import pitot_recovery

    mdot = net_thrust(spec, cond, "cycle", pitot_recovery(0.95)).mass_flow
    raw = pitot_inlet(cond, ac.flow_through.inlet_area, mdot).spillage_drag_N
    d0 = drag_polar(ac, cond, 0.0, wave_curve=CURVE, lip_credit=0.0)
    d1 = drag_polar(ac, cond, 0.0, wave_curve=CURVE)
    assert d0.components["spillage"] == pytest.approx(raw)
    assert d1.components["spillage"] == pytest.approx(raw * (1.0 - lip_suction_credit(0.95)))


def test_wave_drag_rises_through_transonic() -> None:
    """Total drag at M1.05 exceeds M0.8 (drag rise), CL is trimmed per Mach."""
    ac = load_aircraft(BASELINE)
    lo = total_drag(ac, FlightCondition(0.8, 0.0), W, wave_curve=CURVE)
    hi = total_drag(ac, FlightCondition(1.05, 0.0), W, wave_curve=CURVE)
    assert hi.total_N > 2.0 * lo.total_N
    assert hi.cl_trim < lo.cl_trim
