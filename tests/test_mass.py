"""Tests for sonicrc.mass.model (point-mass CG, inertia, fuel-burn travel, mass limit).

Analytic references: two-point-mass centre of gravity and the parallel-axis theorem for
point masses; baseline values are hand-summed from configs/baseline.toml.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sonicrc.geometry.aircraft import Aircraft, MassItem, load_aircraft
from sonicrc.mass.model import MASS_LIMIT_KG, MassModel, cg_shift_to_target

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"


@pytest.fixture
def baseline() -> Aircraft:
    return load_aircraft(BASELINE)


def _moved(model: MassModel, moves: dict[str, float]) -> MassModel:
    items = tuple(m._replace(x=m.x + moves[m.name]) if m.name in moves else m for m in model.items)
    return replace(model, items=items)


def test_two_mass_cg_analytic() -> None:
    # 1 kg at x=0 and 3 kg at x=4 -> CG at (3 kg * 4 m) / 4 kg = 3 m.
    m = MassModel((MassItem("a", 1.0, 0.0, 0.0, 0.0), MassItem("b", 3.0, 4.0, 0.0, 0.0)))
    np.testing.assert_allclose(m.cg(), [3.0, 0.0, 0.0], atol=1e-12)
    assert m.total_mass() == pytest.approx(4.0)


def test_two_mass_cg_offset_y() -> None:
    # Equal 2 kg masses at y=0 and y=1 -> CG at y=0.5.
    m = MassModel((MassItem("a", 2.0, 0.0, 0.0, 0.0), MassItem("b", 2.0, 0.0, 1.0, 0.0)))
    np.testing.assert_allclose(m.cg(), [0.0, 0.5, 0.0], atol=1e-12)


def test_inertia_parallel_axis() -> None:
    # Two 2 kg points 0.5 m either side of the CG along y. Parallel-axis form: each point is
    # 0.5 m from the CG perpendicular to the x and z axes, so I_xx = I_zz = 2*2*0.5^2 = 1.0,
    # I_yy = 0 (points lie on the y axis), and there are no products of inertia.
    m = MassModel((MassItem("a", 2.0, 0.0, 0.0, 0.0), MassItem("b", 2.0, 0.0, 1.0, 0.0)))
    inertia = m.inertia_about_cg()
    np.testing.assert_allclose(inertia, np.diag([1.0, 0.0, 1.0]), atol=1e-12)
    np.testing.assert_allclose(inertia, inertia.T, atol=1e-12)


def test_baseline_total_mass(baseline: Aircraft) -> None:
    # 2.89+5.0+8.0+2.0+1.0+0.8+0.8+0.8+0.7 = 21.99 kg at full fuel.
    model = MassModel.from_aircraft(baseline)
    assert model.total_mass() == pytest.approx(21.99)
    assert model.fuel_mass() == pytest.approx(5.0)


def test_baseline_cg_full_and_empty_fuel(baseline: Aircraft) -> None:
    # Full: sum(m*x) = 28.231 kg m over 21.99 kg -> x = 1.283811 m.
    # Empty: fuel (5 kg at x=1.2) removed -> 22.231 / 16.99 = 1.308476 m.
    # Landing skid (0.8 kg at z=-0.05) gives z = -0.04/21.99 (full), -0.04/16.99 (empty).
    model = MassModel.from_aircraft(baseline)
    full = model.cg()
    assert full[0] == pytest.approx(28.231 / 21.99, rel=1e-6)
    assert full[2] == pytest.approx(-0.04 / 21.99, rel=1e-6)
    empty = model.with_fuel_fraction(0.0)
    assert empty.total_mass() == pytest.approx(16.99)
    assert empty.cg()[0] == pytest.approx(22.231 / 16.99, rel=1e-6)
    assert empty.cg()[2] == pytest.approx(-0.04 / 16.99, rel=1e-6)


def test_fuel_burn_cg_travel_monotone(baseline: Aircraft) -> None:
    # Fuel sits forward of the CG, so burning it moves the CG strictly aft.
    model = MassModel.from_aircraft(baseline)
    fractions = np.linspace(1.0, 0.0, 11)
    xs = np.array([model.with_fuel_fraction(f).cg()[0] for f in fractions])
    assert np.all(np.diff(xs) > 0.0)


def test_fuel_scales_only_fuel_items(baseline: Aircraft) -> None:
    # Half fuel: only the 5 kg "fuel" item halves; "fuel_system" (0.8 kg) is not fuel.
    model = MassModel.from_aircraft(baseline).with_fuel_fraction(0.5)
    assert model.fuel_mass() == pytest.approx(2.5)
    assert model.total_mass() == pytest.approx(21.99 - 2.5)
    fs = next(m for m in model.effective_items() if m.name == "fuel_system")
    assert fs.mass_kg == pytest.approx(0.8)


def test_fuel_fraction_validated() -> None:
    m = MassModel((MassItem("fuel", 1.0, 1.0, 0.0, 0.0),))
    with pytest.raises(ValueError):
        m.with_fuel_fraction(1.2)
    with pytest.raises(ValueError):
        m.with_fuel_fraction(-0.1)


def test_check_limit(baseline: Aircraft) -> None:
    assert MassModel.from_aircraft(baseline).check_limit()  # 21.99 kg <= 25 kg
    base = MassModel.from_aircraft(baseline)
    heavy = MassModel((*base.items, MassItem("x", 4.01, 1.0, 0.0, 0.0)))
    assert heavy.total_mass() == pytest.approx(26.0)
    assert not heavy.check_limit()
    assert MASS_LIMIT_KG == 25.0


def test_engine_not_double_counted(baseline: Aircraft) -> None:
    # Baseline already has an "engine" item: a database/argument engine mass must not be added.
    model = MassModel.from_aircraft(baseline, engine_mass_kg=3.6, engine_x=1.9)
    assert model.total_mass() == pytest.approx(21.99)


def test_engine_added_when_missing(baseline: Aircraft) -> None:
    no_engine = replace(
        baseline, mass_items=tuple(m for m in baseline.mass_items if "engine" not in m.name)
    )
    model = MassModel.from_aircraft(no_engine, engine_mass_kg=2.89, engine_x=1.9)
    assert model.total_mass() == pytest.approx(21.99)
    with pytest.raises(ValueError):
        MassModel.from_aircraft(no_engine)  # engine_x required to place the engine


def test_cg_shift_to_target_single_item(baseline: Aircraft) -> None:
    model = MassModel.from_aircraft(baseline)
    target = 1.30
    moves = cg_shift_to_target(model, target, ["battery"])
    # Battery (1 kg at x=0.7, forward of CG) must move aft: dx = M*(target-cg)/m_battery.
    assert moves["battery"] > 0.0
    assert moves["battery"] == pytest.approx(21.99 * target - 28.231)
    assert _moved(model, moves).cg()[0] == pytest.approx(target, abs=1e-9)


def test_cg_shift_to_target_two_items_and_empty_fuel(baseline: Aircraft) -> None:
    empty = MassModel.from_aircraft(baseline).with_fuel_fraction(0.0)
    target = 1.25
    moves = cg_shift_to_target(empty, target, ["battery", "avionics_servos"])
    assert set(moves) == {"battery", "avionics_servos"}
    assert _moved(empty, moves).cg()[0] == pytest.approx(target, abs=1e-9)


def test_cg_shift_rejects_bad_input(baseline: Aircraft) -> None:
    model = MassModel.from_aircraft(baseline)
    with pytest.raises(KeyError):
        cg_shift_to_target(model, 1.3, ["no_such_item"])
    with pytest.raises(ValueError):
        cg_shift_to_target(model, 1.3, [])
