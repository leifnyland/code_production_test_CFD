"""Installed-thrust table: interpolation, round trip, aircraft loading and 'installed' model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sonicrc.mission.performance import fuel_flow_kg_s, thrust_N
from sonicrc.propulsion.table import ThrustTable, dump_thrust_table, load_thrust_table


def _table() -> ThrustTable:
    t = np.array([[100.0, 200.0, 300.0], [50.0, 100.0, 150.0]])
    return ThrustTable(
        np.array([0.0, 0.5, 1.0]), np.array([0.0, 3000.0]), t, t / 300.0, t / 1e4, "unit"
    )


def test_bilinear_interpolation_and_clamp() -> None:
    """Analytic: bilinear on a planar grid is exact; outside the grid values clamp."""
    tb = _table()
    assert tb.thrust(0.25, 0.0) == pytest.approx(150.0)
    assert tb.thrust(0.5, 1500.0) == pytest.approx(150.0)
    assert tb.thrust(2.0, -100.0) == pytest.approx(300.0)
    assert tb.fuel_flow(1.0, 3000.0) == pytest.approx(0.015)
    assert tb.recovery_at(0.0, 0.0) == pytest.approx(100.0 / 300.0)


def test_toml_round_trip(tmp_path: Path) -> None:
    """dump -> load reproduces the grid and flags."""
    p = tmp_path / "t.toml"
    p.write_text(dump_thrust_table(_table()), encoding="utf-8")
    tb = load_thrust_table(p)
    assert np.allclose(tb.thrust_N, _table().thrust_N)
    assert tb.cowl_drag_in_airframe and tb.name == "unit"


def test_installed_model_uses_table(tmp_path: Path) -> None:
    """Aircraft with [propulsion] thrust_table returns the table value for model 'installed'."""
    from dataclasses import replace

    from sonicrc.geometry.aircraft import load_aircraft

    cfg = next(Path(__file__).parents[1].glob("configs/*.toml"))
    ac = replace(load_aircraft(cfg), thrust_table=_table())
    assert thrust_N(ac, 0.0, 0.25, "installed") == pytest.approx(150.0)
    assert fuel_flow_kg_s(ac, 3000.0, 1.0, "installed") == pytest.approx(0.015)
    with pytest.raises(ValueError):
        thrust_N(load_aircraft(cfg), 0.0, 0.5, "installed")
