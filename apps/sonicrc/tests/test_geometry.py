"""Tests for sonicrc.geometry (body, airfoil, wing, aircraft, mesh)."""

from pathlib import Path

import numpy as np
import pytest

from sonicrc.geometry.aircraft import (
    Aircraft,
    FlowThrough,
    dump_aircraft,
    load_aircraft,
    mesh_volume,
    triangulate,
    triangulate_components,
)
from sonicrc.geometry.airfoil import BICONVEX, DIAMOND, NACA4_SYM, Airfoil
from sonicrc.geometry.body import Body
from sonicrc.geometry.wing import Wing

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"


def _delta(**kw: float) -> Wing:
    d = dict(
        x_apex=0.0,
        y_root=0.0,
        z=0.0,
        root_chord=0.7,
        tip_chord=0.0 + 1e-9,
        semi_span=0.4,
        le_sweep_deg=60.0,
        t_c_root=0.045,
        t_c_tip=0.045,
    )
    d.update(kw)
    return Wing(**d)  # type: ignore[arg-type]


def test_sears_haack_volume_and_area_exact() -> None:
    """Sears-Haack: V = 3 pi^2/16 * r_max^2 * L; S(x) = pi r^2 (4 xi (1-xi))^1.5 (Sears 1947)."""
    b = Body.sears_haack(2.4, r_max=0.075)
    assert b.volume() == pytest.approx(3 * np.pi**2 / 16 * 0.075**2 * 2.4, rel=1e-4)
    xi = np.array([0.1, 0.5, 0.8])
    expect = np.pi * 0.075**2 * (4 * xi * (1 - xi)) ** 1.5
    np.testing.assert_allclose(b.area(xi * 2.4), expect, rtol=1e-12)
    b2 = Body.sears_haack(2.4, volume=b.volume())
    assert b2.max_radius() == pytest.approx(0.075, rel=1e-4)
    assert b.fineness() == pytest.approx(16.0, rel=1e-4)
    with pytest.raises(ValueError):
        Body.sears_haack(2.4)


def test_von_karman_volume() -> None:
    """Von Karman ogive (Haack C=0): V = pi R^2 L / 2."""
    b = Body.von_karman(1.0, 0.1)
    assert b.volume() == pytest.approx(np.pi * 0.01 / 2, rel=1e-4)
    assert b.radius(1.0) == pytest.approx(0.1)
    assert float(b.radius(1.5)) == 0.0


def test_cylinder_wetted_area_volume() -> None:
    """Cylinder: A = 2 pi r L, V = pi r^2 L."""
    b = Body(2.0, (0.0, 0.5, 1.0), (0.1, 0.1, 0.1))
    assert b.wetted_area() == pytest.approx(2 * np.pi * 0.1 * 2.0, rel=1e-9)
    assert b.volume() == pytest.approx(np.pi * 0.01 * 2.0, rel=1e-9)
    assert b.fineness() == pytest.approx(10.0)


def test_cone_wetted_area() -> None:
    """Cone: lateral area = pi r sqrt(r^2 + L^2)."""
    b = Body(1.0, (0.0, 1.0), (0.0, 0.1))
    assert b.wetted_area() == pytest.approx(np.pi * 0.1 * np.sqrt(1.01), rel=1e-4)


def test_airfoil_laws() -> None:
    """Biconvex/diamond peak at 0.5c (normalised to 1); NACA 00xx peaks near 0.30c."""
    assert BICONVEX.max_thickness_location == 0.5
    assert float(BICONVEX.thickness(0.5)) == pytest.approx(1.0)
    assert float(DIAMOND.thickness(0.25)) == pytest.approx(0.5)
    assert 0.28 < NACA4_SYM.max_thickness_location < 0.32
    x = np.linspace(0, 1, 2001)
    assert np.max(NACA4_SYM.thickness(x)) == pytest.approx(1.0, abs=1e-6)
    assert float(NACA4_SYM.thickness(1.0)) == pytest.approx(0.0, abs=1e-9)
    assert BICONVEX.area_factor == pytest.approx(2 / 3)
    assert NACA4_SYM.area_factor == pytest.approx(0.6808, abs=1e-3)
    with pytest.raises(ValueError):
        Airfoil("bogus")


def test_delta_wing_area_and_mac() -> None:
    """Delta (tip chord 0): S = c*b/2 per half, both halves c*b; MAC = 2c/3."""
    w = _delta(tip_chord=0.0)
    assert w.planform_area() == pytest.approx(0.7 * 0.4)
    assert w.mac() == pytest.approx(2 * 0.7 / 3)
    assert w.y_mac() == pytest.approx(0.4 / 3)
    assert w.x_mac_le() == pytest.approx(0.4 / 3 * np.tan(np.radians(60)))
    fin = _delta(tip_chord=0.0, vertical=True)
    assert fin.planform_area() == pytest.approx(0.7 * 0.4 / 2)


def test_wing_chord_thickness_vectorised() -> None:
    """Chord linear in span; thickness 0 outside planform; max = t/c * chord at mid-chord."""
    w = _delta(tip_chord=0.0)
    np.testing.assert_allclose(w.chord([-0.4, 0.0, 0.2, 0.5]), [0.0, 0.7, 0.35, 0.0], atol=1e-12)
    assert float(w.thickness(0.35, 0.0)) == pytest.approx(0.045 * 0.7)
    assert float(w.thickness(-0.1, 0.0)) == 0.0
    assert float(w.thickness(0.35, 0.9)) == 0.0
    t = w.thickness(np.linspace(0, 1, 5)[:, None], np.array([0.0, 0.1]))
    assert t.shape == (5, 2)


def test_wing_volume_analytic() -> None:
    """Biconvex delta volume = 2/3 * t/c * c^2 * b / 3 per half (area-weighted wedge)."""
    w = _delta(tip_chord=0.0)
    per_half = (2 / 3) * 0.045 * 0.7**2 * 0.4 / 3
    assert w.volume() == pytest.approx(2 * per_half, rel=1e-9)


def test_exposed_and_wetted_area() -> None:
    """Exposed area = planform minus body-covered part (cylinder: strip |y| < r)."""
    cyl = Body(2.0, (0.0, 1.0), (0.1, 0.1))
    w = Wing(0.5, 0.0, 0.0, 0.6, 0.6, 0.5, 0.0, 0.04, 0.04)
    assert w.exposed_area(cyl) == pytest.approx(2 * 0.6 * 0.4, rel=2e-3)
    assert w.wetted_area(cyl) == pytest.approx(2.02 * 2 * 0.6 * 0.4 * 1.008, rel=2e-3)
    fin = Wing(0.5, 0.0, 0.0, 0.6, 0.6, 0.5, 0.0, 0.04, 0.04, vertical=True)
    assert fin.exposed_area(cyl) == pytest.approx(0.6 * 0.4, rel=2e-3)


def test_flow_through() -> None:
    """Linear area between inlet and exit, zero outside."""
    ft = FlowThrough(0.0, 2.0e-3, 2.0, 4.0e-3)
    np.testing.assert_allclose(ft.area([-0.1, 0.0, 1.0, 2.0, 2.1]), [0, 2e-3, 3e-3, 4e-3, 0])


def test_baseline_loads() -> None:
    """Baseline config matches the plan's headline numbers."""
    ac = load_aircraft(BASELINE)
    assert ac.body.length == 2.4
    assert ac.body.max_radius() == pytest.approx(0.075, rel=1e-3)
    assert ac.total_mass() == pytest.approx(22.0, abs=0.05)
    assert ac.wing("wing").planform_area() == pytest.approx(0.292, abs=0.005)
    assert ac.wing("fin").vertical
    assert ac.flow_through.inlet_area == 2.713e-3
    assert ac.ref_area == 0.292
    assert ac.engine_name == "P350-PRO-S"
    assert ac.wing("wing").mac() == pytest.approx(ac.ref_length, abs=1e-3)


def test_toml_round_trip(tmp_path: Path) -> None:
    """dump -> load reproduces an equal Aircraft."""
    ac = load_aircraft(BASELINE)
    p = tmp_path / "rt.toml"
    p.write_text(dump_aircraft(ac))
    ac2 = load_aircraft(p)
    assert ac2 == ac
    assert isinstance(ac2, Aircraft)


def _assert_closed(t: np.ndarray) -> None:
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2)
    # consistent orientation: each directed edge appears exactly once
    d = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    _, dc = np.unique(d, axis=0, return_counts=True)
    assert np.all(dc == 1)


def test_mesh_closed_and_volume() -> None:
    """Each component mesh is watertight and its volume matches the analytic one within 1%."""
    ac = load_aircraft(BASELINE)
    parts = triangulate_components(ac, 65, 80)
    assert set(parts) == {"body", "wing", "fin"}
    expected = {
        "body": ac.body.volume(),
        "wing": ac.wing("wing").volume(),
        "fin": ac.wing("fin").volume(),
    }
    for name, (v, t) in parts.items():
        _assert_closed(t)
        assert mesh_volume(v, t) == pytest.approx(expected[name], rel=0.01), name
    v, t = triangulate(ac, 65, 80)
    assert v.shape[1] == 3 and t.shape[1] == 3
    _assert_closed(t)


def test_mesh_offset_wing_two_halves() -> None:
    """A wing with y_root > 0 yields two closed solids."""
    ac = load_aircraft(BASELINE)
    w = Wing(1.0, 0.1, 0.0, 0.3, 0.1, 0.3, 30.0, 0.05, 0.05, name="wing")
    ac2 = Aircraft(ac.body, (w,), ac.flow_through, "x", (), 0.1, 0.2)
    v, t = triangulate_components(ac2, 65, 40)["wing"]
    _assert_closed(t)
    assert mesh_volume(v, t) == pytest.approx(w.volume(), rel=0.01)
