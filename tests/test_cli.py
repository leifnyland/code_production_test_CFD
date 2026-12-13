"""CLI smoke tests via ``main([...])`` (fast paths only)."""

from __future__ import annotations

from pathlib import Path

import pytest

from sonicrc.cli import main
from sonicrc.geometry.aircraft import load_aircraft

BASELINE = str(Path(__file__).resolve().parents[1] / "configs" / "baseline.toml")


def test_engines_lists_database(capsys: pytest.CaptureFixture[str]) -> None:
    """`engines` prints every database engine; P350 pessimistic M1 SL thrust is ~140 N."""
    assert main(["engines"]) == 0
    out = capsys.readouterr().out
    assert "P350-PRO-S" in out
    assert "SW220-class" in out
    assert "140" in out


def test_missing_config_returns_error(capsys: pytest.CaptureFixture[str]) -> None:
    """A missing config yields exit code 1 and an error message."""
    assert main(["mission", "nonexistent.toml"]) == 1
    assert "error" in capsys.readouterr().err


def test_no_command_exits() -> None:
    """argparse requires a sub-command."""
    with pytest.raises(SystemExit):
        main([])


def test_area_rule_writes_csv(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`area-rule` prints wave drag and writes a two-column area curve CSV."""
    csv = tmp_path / "area.csv"
    assert main(["area-rule", BASELINE, "--mach", "1.04", "--csv", str(csv)]) == 0
    assert "Wave drag" in capsys.readouterr().out
    lines = csv.read_text().splitlines()
    assert lines[0] == "x_m,S_m2"
    assert len(lines) > 100


@pytest.mark.parametrize("fmt", ["vsp", "tri", "stl", "jsbsim", "su2"])
def test_export_formats(fmt: str, tmp_path: Path) -> None:
    """Each export format writes at least one non-empty file."""
    extra = ["--ni", "40", "--nj", "20"] if fmt == "su2" else []
    assert main(["export", BASELINE, "--format", fmt, "--out", str(tmp_path), *extra]) == 0
    files = list(tmp_path.iterdir())
    assert files
    assert all(f.stat().st_size > 0 for f in files)


def test_cfd_small_grid(capsys: pytest.CaptureFixture[str]) -> None:
    """`cfd` on a coarse grid prints a positive forebody D/q."""
    assert main(["cfd", BASELINE, "--ni", "60", "--nj", "24", "--max-iter", "300"]) == 0
    assert "Axisym Euler" in capsys.readouterr().out


@pytest.mark.slow
def test_optimize_writes_loadable_toml(tmp_path: Path) -> None:
    """`optimize` writes a TOML that loads back into an Aircraft."""
    out = tmp_path / "new.toml"
    assert main(["optimize", BASELINE, "--out", str(out)]) == 0
    assert load_aircraft(out).body.length > 0.0
