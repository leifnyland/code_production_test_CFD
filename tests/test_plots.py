"""Smoke tests for the matplotlib plots in ``sonicrc.report.plots`` (PNG output only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sonicrc.geometry.aircraft import load_aircraft
from sonicrc.geometry.body import Body
from sonicrc.report.plots import (
    plot_area_compare,
    plot_cfd_field,
    plot_drag_breakdown,
    plot_layout,
)

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _assert_png(path: Path) -> None:
    assert path.exists()
    assert path.stat().st_size > 0
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_plot_layout(tmp_path: Path) -> None:
    """Layout views of the baseline aircraft render to a non-empty PNG with CG/NP markers."""
    pytest.importorskip("matplotlib")
    ac = load_aircraft(BASELINE)
    out = plot_layout(ac, tmp_path / "layout.png", cg_x=1.2, np_x=1.4)
    _assert_png(out)


def test_plot_drag_breakdown(tmp_path: Path) -> None:
    """Drag-breakdown bar chart renders to a non-empty PNG."""
    pytest.importorskip("matplotlib")
    comps = {"wave": 3.2, "friction": 1.1, "base": 0.6, "lift-induced": 0.2}
    out = plot_drag_breakdown(comps, tmp_path / "drag.png", title="baseline")
    _assert_png(out)


def test_plot_area_compare(tmp_path: Path) -> None:
    """Area curves for baseline, a synthetic optimised shape and Sears-Haack render to PNG."""
    pytest.importorskip("matplotlib")
    x = np.linspace(0.0, 2.4, 200)
    sh = Body.sears_haack(2.4, r_max=0.075).area(x)
    base = np.pi * np.interp(x, [0.0, 0.6, 1.7, 2.4], [0.03, 0.075, 0.075, 0.036]) ** 2
    opt = 0.9 * sh + 0.1 * base
    curves = {"baseline": (x, base), "optimised": (x, opt), "Sears-Haack": (x, sh)}
    out = plot_area_compare(curves, tmp_path / "area.png", mach=1.0)
    _assert_png(out)


def test_plot_cfd_field(tmp_path: Path) -> None:
    """Mach field from a coarse, short axisymmetric Euler run renders to PNG."""
    pytest.importorskip("matplotlib")
    from sonicrc.cfd.axisym import solve_axisym
    from sonicrc.cfd.grid import generate_grid

    ac = load_aircraft(BASELINE)
    grid = generate_grid(ac.body, ni=40, nj=20)
    res = solve_axisym(grid, 1.5, max_iter=150, tol_orders=2.0)
    out = plot_cfd_field(res, tmp_path / "field.png")
    _assert_png(out)
