"""CLI, config loader and breakdown tests (configs/p350_*.toml)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from inletlab import shocks
from inletlab.cli import breakdown, main
from inletlab.config import load_config
from inletlab.geometry import AxiSpike, Pitot

ROOT = Path(__file__).resolve().parents[1] / "configs"
SPIKE = ROOT / "p350_spike.toml"
PITOT = ROOT / "p350_pitot.toml"


def test_spike_config_parses_to_on_lip_geometry() -> None:
    cfg = load_config(SPIKE)
    assert isinstance(cfg.inlet, AxiSpike)
    assert cfg.inlet.cone_half_angle == pytest.approx(math.radians(12.0))
    assert cfg.inlet.cowl_lip_r == pytest.approx(0.0274)
    # designed shock-on-lip at M 1.3 (Taylor-Maccoll round trip)
    assert shocks.shock_on_lip_mach(cfg.inlet) == pytest.approx(1.3, abs=1e-6)
    assert cfg.door_area == pytest.approx(7.0e-4)
    assert cfg.door_max_mach == pytest.approx(0.6)


def test_pitot_config_parses() -> None:
    cfg = load_config(PITOT)
    assert isinstance(cfg.inlet, Pitot)
    assert cfg.inlet.lip_radius == pytest.approx(0.0274)
    assert cfg.door_area == 0.0


def test_ramp_config_from_toml(tmp_path: Path) -> None:
    p = tmp_path / "ramp.toml"
    p.write_text(
        '[inlet]\ntype = "ramp2d"\nramp_angles_deg = [5.0, 5.0]\nwidth_m = 0.1\ncowl_h_m = 0.05\n'
        "on_lip_mach = 1.6\n"
    )
    cfg = load_config(p)
    assert cfg.inlet.__class__.__name__ == "Ramp2D"
    assert cfg.inlet.ramp_angles[0] == pytest.approx(math.radians(5.0))


def test_bad_inlet_type_rejected(tmp_path: Path) -> None:
    p = tmp_path / "bad.toml"
    p.write_text('[inlet]\ntype = "scoop"\n')
    with pytest.raises(ValueError, match="pitot, axispike or ramp2d"):
        load_config(p)


@pytest.mark.parametrize("mach", [0.0, 1.0, 1.3])
def test_pitot_breakdown_reconciles(mach: float) -> None:
    b = breakdown(load_config(PITOT), mach)
    assert abs(b.residual) < 1e-6
    assert b.installed < b.uninstalled


def test_static_loss_is_recovery_plus_spillage() -> None:
    """Static (M 0.05) budget of the M1-sized pitot: recovery and momentum/pressure terms only."""
    b = breakdown(load_config(PITOT), 0.0)
    assert b.recovery_loss > 0.0 and b.spillage > 0.0
    assert b.uninstalled - b.installed == pytest.approx(b.recovery_loss + b.spillage, rel=1e-9)
    assert b.door_effect == 0.0 and b.cowl == 0.0


def test_doors_help_at_low_mach() -> None:
    b = breakdown(load_config(SPIKE), 0.5)
    assert b.door_effect > 0.0
    assert abs(b.residual) < 1e-6


def test_analyze_prints_markdown_breakdown(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["analyze", str(PITOT), "--mach", "1.0"]) == 0
    out = capsys.readouterr().out
    assert "THRUST LOSS BREAKDOWN" in out
    assert "| Uninstalled net thrust (recovery 1) |" in out
    assert "**Installed thrust**" in out
    assert "| recovery [-] |" in out


def test_map_writes_png(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("matplotlib")
    png = tmp_path / "map.png"
    assert main(["map", str(SPIKE), "--png", str(png)]) == 0
    assert png.stat().st_size > 1000
    assert png.with_name("map_geometry.png").stat().st_size > 1000
    assert "| 1.30 |" in capsys.readouterr().out


def test_export_requires_an_output(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["export", str(PITOT)]) == 2


def test_export_writes_both_files(tmp_path: Path) -> None:
    csv, stl = tmp_path / "p.csv", tmp_path / "p.stl"
    assert main(["export", str(SPIKE), "--csv", str(csv), "--stl", str(stl)]) == 0
    assert csv.read_text().startswith("part,x_m,r_m")
    assert stl.read_text().startswith("solid ")


@pytest.mark.slow
def test_schedule_never_worse_than_fixed(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["schedule", str(SPIKE)]) == 0
    out = capsys.readouterr().out
    assert "fixed[N]" in out and "door_area" in out
    from inletlab.config import load_config as lc
    from inletlab.variable import optimise_schedule

    cfg = lc(SPIKE)
    sched = optimise_schedule(cfg.variable, cfg.engine, cfg.altitude_m, machs=(0.0, 0.6, 1.0))
    assert all(p.gain_N >= -1e-9 for p in sched.points)


def test_couple_writes_thrust_table(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """`inletlab couple` writes a table sonicrc can load (installed thrust > 0, recovery <= 1)."""
    from sonicrc.propulsion.table import load_thrust_table

    from inletlab.cli import main

    out = tmp_path / "thrust.toml"
    cfg = str(Path(__file__).parents[1] / "configs" / "p350_pitot.toml")
    assert main(["couple", cfg, "--out", str(out), "--alts", "0,3000"]) == 0
    tb = load_thrust_table(out)
    assert tb.thrust_N.shape == (2, 9) and tb.cowl_drag_in_airframe
    assert (tb.thrust_N > 0).all() and (tb.recovery <= 1.0).all()
    assert tb.thrust(1.0, 0.0) > tb.thrust(1.0, 3000.0)
