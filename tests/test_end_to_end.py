"""End-to-end ``sonicrc analyze`` on the baseline config (about 4 s)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from sonicrc.cli import main

BASELINE = str(Path(__file__).resolve().parents[1] / "configs" / "baseline.toml")


def test_analyze_baseline_headline_and_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Headline leads; 2x2 band, deficit, mass, inlet present; runs < 20 s.

    Reference values from the docs/PLAN.md review log: P350 M1 SL thrust 140/227 N, baseline
    22.0 kg, 58.8 mm inlet, wave drag 158 N (fairing) vs 488 N (raw) at M1.0.
    """
    report = tmp_path / "out.md"
    t0 = time.perf_counter()
    assert main(["analyze", BASELINE, "--report", str(report)]) == 0
    assert time.perf_counter() - t0 < 20.0
    out = capsys.readouterr().out
    assert out.lstrip().splitlines()[2].startswith("**HEADLINE")
    assert out.index("Max level Mach") < out.index("Drag breakdown")
    assert out.index("Drag breakdown") < out.index("static margin")
    assert out.index("static margin") < out.index("## Mass")
    assert out.index("## Mass") < out.index("Inlet sizing")
    for token in ("Thrust deficit at M1.0", "25 kg limit", "58.8 mm", "140.2", "227.1", "488.0"):
        assert token in out
    assert report.read_text().startswith("# sonicrc analysis")
