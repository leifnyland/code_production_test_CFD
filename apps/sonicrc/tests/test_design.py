"""Tests for the design loop and trade map (self-consistency checks, not published data)."""

from __future__ import annotations

from pathlib import Path

import pytest

from sonicrc.aero.stability import neutral_point_x
from sonicrc.cli import main
from sonicrc.design.loop import balance_cg, design_point
from sonicrc.design.trade import rows_to_csv, scale_engine_count, trade_map
from sonicrc.geometry.aircraft import load_aircraft
from sonicrc.mass.model import MassModel
from sonicrc.mission.performance import thrust_N

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"


def test_balance_cg_hits_target_with_movable_items() -> None:
    """A reachable CG target is met exactly by moving battery/avionics, with no ballast."""
    ac = load_aircraft(BASELINE)
    cg0 = float(MassModel.from_aircraft(ac).cg()[0])
    new, moves, ballast, _ = balance_cg(ac, cg0 - 0.05)
    cg1 = float(MassModel.from_aircraft(new).cg()[0])
    assert cg1 == pytest.approx(cg0 - 0.05, abs=1e-6)
    assert ballast == 0.0 and moves
    assert "avionics_servos" in moves and "fuel_system" not in moves


def test_balance_cg_reports_ballast_when_unreachable() -> None:
    """A target forward of what the movable items can reach adds nose ballast."""
    ac = load_aircraft(BASELINE)
    new, _, ballast, bx = balance_cg(ac, 0.9, movable=("battery",))
    assert ballast > 0.0
    assert MassModel.from_aircraft(new).cg()[0] == pytest.approx(0.9, abs=1e-6)
    assert bx < 0.9


@pytest.mark.slow
def test_design_point_hits_sm_and_reduces_wave_drag() -> None:
    """Static margin lands on target and optimised wave drag does not exceed baseline."""
    ac = load_aircraft(BASELINE)
    res = design_point(ac, wing_apex=1.45, target_sm_mac=0.10)
    assert res.sm_mac == pytest.approx(0.10, abs=0.005)
    assert res.wave_drag_after_n <= res.wave_drag_before_n
    assert res.aircraft.wing("wing").x_apex == pytest.approx(1.45)
    assert neutral_point_x(res.aircraft, 1.04) - res.x_cg == pytest.approx(
        0.10 * res.aircraft.ref_length, abs=0.005 * res.aircraft.ref_length
    )
    assert res.mass_ok == (res.mass_kg <= 25.0)


def test_two_engines_double_thrust_and_fuel() -> None:
    """2xP350 doubles thrust, fuel mass and fuel flow versus one engine."""
    ac = load_aircraft(BASELINE)
    ac2 = scale_engine_count(ac, "2xP350-PRO-S")
    assert thrust_N(ac2, 0.0, 1.0, "cycle") == pytest.approx(2 * thrust_N(ac, 0.0, 1.0, "cycle"))
    fuel = lambda a: sum(m.mass_kg for m in a.mass_items if m.name == "fuel")  # noqa: E731
    assert fuel(ac2) == pytest.approx(2 * fuel(ac))
    assert ac2.flow_through.inlet_area == pytest.approx(2 * ac.flow_through.inlet_area)


def test_trade_map_shape_and_ranking() -> None:
    """Rows = engines x altitudes; two engines exceed the 25 kg limit; CSV has all rows."""
    ac = load_aircraft(BASELINE)
    rows = trade_map(ac, ["P350-PRO-S", "2xP350-PRO-S"], [0.0, 3000.0])
    assert len(rows) == 4
    by = {(r.engine, r.altitude_m): r for r in rows}
    one, two = by[("P350-PRO-S", 0.0)], by[("2xP350-PRO-S", 0.0)]
    assert two.thrust_m1_cycle_N == pytest.approx(2 * one.thrust_m1_cycle_N)
    assert two.fuel_kg == pytest.approx(2 * one.fuel_kg)
    assert two.fuel_flow_kg_s == pytest.approx(2 * one.fuel_flow_kg_s)
    assert not two.mass_ok and one.mass_ok
    assert rows[0].mass_ok
    assert len(rows_to_csv(rows).splitlines()) == 5


@pytest.mark.slow
def test_design_cli_writes_html_with_images(tmp_path: Path) -> None:
    """`design` writes design.toml, report.md and a self-contained report.html with PNGs."""
    out = tmp_path / "d"
    assert main(["design", str(BASELINE), "--apex", "1.45", "--out", str(out)]) == 0
    assert load_aircraft(out / "design.toml").wing("wing").x_apex == pytest.approx(1.45)
    assert (out / "report.md").read_text().startswith("# sonicrc design")
    assert "data:image/png;base64," in (out / "report.html").read_text()


def test_trade_cli_prints_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`trade` prints a ranked table and writes the CSV."""
    csv = tmp_path / "t.csv"
    argv = ["trade", str(BASELINE), "--engines", "P350-PRO-S,P400-PRO", "--out", str(csv)]
    assert main(argv) == 0
    assert "P400-PRO" in capsys.readouterr().out
    assert len(csv.read_text().splitlines()) == 3


def test_twin_body_packs_two_engines() -> None:
    """Twin body max area >= two engine faces + walls, lip clears the doubled inlet."""
    import math

    from sonicrc.design.trade import PACK_WALL_M, fit_body_to_engines
    from sonicrc.propulsion.data import P350_PRO_S

    ac = load_aircraft(BASELINE)
    twin = fit_body_to_engines(scale_engine_count(ac, "2xP350-PRO-S"))
    r = max(twin.body.radius_pts)
    d = P350_PRO_S.diameter_m
    faces = 2 * math.pi * (d / 2 + PACK_WALL_M) ** 2
    assert math.pi * r**2 >= faces
    lip = twin.body.radius_pts[0]
    assert math.pi * lip**2 >= twin.flow_through.inlet_area
    assert twin.total_mass() > scale_engine_count(ac, "2xP350-PRO-S").total_mass()


@pytest.mark.slow
def test_design_point_multipoint_keeps_m1_deficit_below_baseline() -> None:
    """Multi-point design at apex 1.35 does not worsen the M1.0 raw thrust deficit."""
    ac = load_aircraft(BASELINE)
    base = design_point(ac, wing_apex=1.35, optimise=False)
    res = design_point(
        ac, wing_apex=1.35, machs=[1.0, 1.04, 1.1, 1.2], weights=[0.4, 0.3, 0.2, 0.1]
    )
    assert res.deficit_m1_worst_N <= base.deficit_m1_worst_N + 1.0
    assert res.optimisation is not None and set(res.optimisation.dq_after) == {1.0, 1.04, 1.1, 1.2}
