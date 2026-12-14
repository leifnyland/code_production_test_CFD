"""STL and CSV export: closed revolved solid, outward normals, analytic volume, monotone x."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from pathlib import Path

import pytest

from inletlab import export
from inletlab.config import load_config
from inletlab.geometry import Pitot

ROOT = Path(__file__).resolve().parents[1] / "configs"
N = 48
PITOT = Pitot(0.0274)


def _read_stl(path: Path) -> list[tuple[tuple[float, float, float], ...]]:
    tris: list[tuple[tuple[float, float, float], ...]] = []
    verts: list[tuple[float, float, float]] = []
    for line in path.read_text().splitlines():
        s = line.split()
        if s and s[0] == "vertex":
            verts.append((float(s[1]), float(s[2]), float(s[3])))
            if len(verts) == 3:
                tris.append(tuple(verts))
                verts = []
    return tris


def _cross(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _sub(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def test_pitot_stl_counts_and_analytic_volume(tmp_path: Path) -> None:
    stl = tmp_path / "pitot.stl"
    assert export.write_stl(PITOT, stl, n_theta=N) == 4 * N  # side 2N, nose N, aft N
    tris = _read_stl(stl)
    assert len(tris) == 4 * N
    vol = sum(
        sum(a * c for a, c in zip(t[0], _cross(t[1], t[2]), strict=True)) for t in tris
    ) / 6.0
    r, length = PITOT.lip_radius, 1.5 * 2 * PITOT.lip_radius
    # volume of the inscribed N-gon prism (exact for the faceted solid)
    expected = 0.5 * N * r * r * math.sin(2 * math.pi / N) * length
    assert vol == pytest.approx(expected, rel=1e-9)


def test_stl_is_closed_manifold(tmp_path: Path) -> None:
    for inlet in (PITOT, load_config(ROOT / "p350_spike.toml").inlet):
        stl = tmp_path / "solid.stl"
        export.write_stl(inlet, stl, n_theta=N)
        edges: Counter[tuple[tuple[float, ...], tuple[float, ...]]] = Counter()
        for t in _read_stl(stl):
            keys = [tuple(round(c, 9) for c in v) for v in t]
            for i in range(3):
                a, b = keys[i], keys[(i + 1) % 3]
                edges[(min(a, b), max(a, b))] += 1
        assert all(v == 2 for v in edges.values()), "every edge must be shared by two facets"


def test_stl_normals_outward_and_consistent(tmp_path: Path) -> None:
    stl = tmp_path / "pitot.stl"
    export.write_stl(PITOT, stl, n_theta=N)
    lines = stl.read_text().splitlines()
    normals = [tuple(float(v) for v in ln.split()[2:5]) for ln in lines
               if ln.strip().startswith("facet normal")]
    tris = _read_stl(stl)
    assert len(normals) == len(tris)
    cx = cy = cz = 0.0
    for t in tris:
        cx += sum(v[0] for v in t) / 3.0
        cy += sum(v[1] for v in t) / 3.0
        cz += sum(v[2] for v in t) / 3.0
    n_t = len(tris)
    centre = (cx / n_t, cy / n_t, cz / n_t)
    for t, n in zip(tris, normals, strict=True):
        c = _cross(_sub(t[1], t[0]), _sub(t[2], t[0]))
        norm = math.sqrt(sum(v * v for v in c))
        assert norm > 0.0
        assert sum(a * b for a, b in zip(c, n, strict=True)) / norm == pytest.approx(1.0, abs=1e-5)
        mid = tuple(sum(v[i] for v in t) / 3.0 for i in range(3))
        # convex cylinder: outward normal points away from the solid centroid
        assert sum((m - g) * nn for m, g, nn in zip(mid, centre, n, strict=True)) > 0.0


def test_csv_x_is_monotone_and_starts_at_lip(tmp_path: Path) -> None:
    csv = tmp_path / "p.csv"
    cfg = load_config(ROOT / "p350_spike.toml")
    rows = export.write_csv(cfg.inlet, csv)
    lines = csv.read_text().splitlines()
    assert lines[0] == "part,x_m,r_m" and len(lines) - 1 == rows
    xs = [float(ln.split(",")[1]) for ln in lines[1:]]
    assert all(b >= a for a, b in itertools.pairwise(xs))
    assert xs[0] == pytest.approx(cfg.inlet.tip_x)
    cowl = [ln.split(",") for ln in lines[1:] if ln.startswith("cowl")]
    assert float(cowl[0][1]) == pytest.approx(0.0)
    assert float(cowl[0][2]) == pytest.approx(cfg.inlet.cowl_lip_r)


def test_ramp_export_rejected() -> None:
    from inletlab.geometry import Ramp2D

    ramp = Ramp2D.on_lip(1.6, (math.radians(5.0), math.radians(5.0)), 0.1, 0.05)
    with pytest.raises(ValueError, match="axisymmetric"):
        export.profile(ramp)
