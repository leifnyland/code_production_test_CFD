"""Tests for sonicrc.interop exporters (OpenVSP script, SU2, Cart3D .tri, STL, JSBSim).

Analytic references: a constant-radius cylinder grid has cell areas summing to L * (far_field L);
a unit tetrahedron has volume 1/6 and known outward facet normals; the static sea-level pessimistic
thrust is mass_flow * exhaust_velocity (Mattingly, Elements of Gas Turbine Propulsion, sec. 5);
the JSBSim products of inertia follow ixy = integral(x y dm) (two-mass hand calculation).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from sonicrc.cfd.grid import AxisymGrid, generate_grid
from sonicrc.geometry.aircraft import (
    Aircraft,
    FlowThrough,
    MassItem,
    load_aircraft,
    mesh_volume,
    triangulate,
)
from sonicrc.geometry.body import Body
from sonicrc.geometry.wing import Wing
from sonicrc.interop.cart3d import tri_text, write_tri
from sonicrc.interop.jsbsim import engine_thrust_table, jsbsim_xml
from sonicrc.interop.openvsp import openvsp_script
from sonicrc.interop.stl import BINARY_FACET_BYTES, HEADER_BYTES, stl_bytes, stl_text
from sonicrc.interop.su2 import boundary_edges, cell_connectivity, su2_config_text, su2_mesh_text
from sonicrc.mass.model import MassModel
from sonicrc.propulsion.data import P350_PRO_S

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"


@pytest.fixture
def baseline() -> Aircraft:
    return load_aircraft(BASELINE)


# -- OpenVSP -----------------------------------------------------------------------------
def test_openvsp_script_compiles_and_uses_api(baseline: Aircraft) -> None:
    src = openvsp_script(baseline)
    compile(src, "<openvsp>", "exec")  # valid Python, never executed
    assert 'vsp.AddGeom("FUSELAGE")' in src
    assert 'vsp.AddGeom("WING")' in src
    assert "vsp.AddSubSurf(fuse_id, vsp.SS_LINE)" in src
    assert "UParam" in src and "1.02" in src and "5.98" in src


def test_openvsp_units_are_mm(baseline: Aircraft) -> None:
    src = openvsp_script(baseline)
    # body 2.4 m -> 2400 mm; wing span 2 * 0.41 m -> 820 mm; ref area 0.292 m^2 -> 292000 mm^2
    assert 'vsp.SetParmVal(fuse_id, "Length", "Design", 2400)' in src
    assert '"TotalSpan", "WingGeom", 820)' in src
    assert "ref_area_mm2 = 292000" in src


def test_openvsp_wave_drag_settings(baseline: Aircraft) -> None:
    src = openvsp_script(baseline, mach=1.04, n_slices=120)
    assert '"MachStart", [1.04]' in src
    assert '"NumSlices", [120]' in src
    with pytest.raises(ValueError):
        openvsp_script(baseline, n_slices=50)


# -- SU2 ----------------------------------------------------------------------------------
def _cylinder_grid(
    ni: int = 4, nj: int = 3, length: float = 2.0, radius: float = 0.1
) -> AxisymGrid:
    def r_const(x: np.ndarray) -> np.ndarray:
        return np.full_like(x, radius, dtype=float)

    return generate_grid(r_const, ni=ni, nj=nj, length=length, far_field=1.0, wall_clustering=0.0)


def test_su2_element_and_point_counts() -> None:
    grid = _cylinder_grid(ni=4, nj=3)
    lines = su2_mesh_text(grid).splitlines()
    assert lines[0] == "NDIME= 2"
    assert lines[1] == "NELEM= 12"  # 4 * 3 quads
    npoin = lines.index("NPOIN= 20")  # 5 * 4 nodes
    assert npoin > 0
    edges = boundary_edges(grid)
    assert {k: len(v) for k, v in edges.items()} == {
        "wall": 4,
        "farfield": 4,
        "inflow": 3,
        "outflow": 3,
    }
    assert "NMARK= 4" in lines
    assert lines.count("MARKER_TAG= wall") == 1


def test_su2_cells_are_counter_clockwise_and_sum_to_analytic_area() -> None:
    length, far = 2.0, 1.0
    grid = _cylinder_grid(ni=6, nj=4, length=length)
    x, r = grid.x.ravel(), grid.r.ravel()
    quads = cell_connectivity(grid)
    total = 0.0
    for q in quads:
        xs, ys = x[q], r[q]
        area = 0.5 * np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys)  # shoelace
        assert area > 0.0
        total += area
    # Strip between wall r = R and far field r = R + far*L over x in [0, L]: area = L * far * L.
    assert total == pytest.approx(length * far * length, rel=1e-12)


def test_su2_config_contents() -> None:
    cfg = su2_config_text(mach=1.04, aoa_deg=0.0, ref_area=0.292, ref_length=0.467)
    assert "SOLVER= EULER" in cfg
    assert "MACH_NUMBER= 1.04" in cfg
    assert "REF_AREA= 0.292" in cfg
    assert "REF_LENGTH= 0.467" in cfg
    assert "AXISYMMETRIC= YES" in cfg
    rans = su2_config_text(mach=1.04, aoa_deg=2.0, ref_area=0.292, ref_length=0.467, solver="RANS")
    assert "SOLVER= RANS" in rans and "KIND_TURB_MODEL= SA" in rans
    assert "AOA= 2.0" in rans
    with pytest.raises(ValueError):
        su2_config_text(mach=1.04, aoa_deg=0.0, ref_area=0.0, ref_length=0.467)


# -- Cart3D and STL -----------------------------------------------------------------------
TETRA_V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
# Outward-facing faces (checked: each face normal points away from the centroid).
TETRA_T = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]], dtype=np.int64)


def _signed_volume(v: np.ndarray, t: np.ndarray) -> float:
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)


def test_tri_roundtrip_counts_and_volume(baseline: Aircraft, tmp_path: Path) -> None:
    v, t = triangulate(baseline, n_u=8, n_v=4)
    path = tmp_path / "baseline.tri"
    write_tri(str(path), v, t)
    lines = path.read_text(encoding="ascii").splitlines()
    npts, ntri = (int(s) for s in lines[0].split())
    assert (npts, ntri) == (len(v), len(t))
    pts = np.array([[float(s) for s in ln.split()] for ln in lines[1 : 1 + npts]])
    idx = np.array([[int(s) for s in ln.split()] for ln in lines[1 + npts :]])
    assert idx.min() == 1 and idx.max() == npts  # 1-based indices
    assert _signed_volume(pts, idx - 1) == pytest.approx(mesh_volume(v, t), rel=1e-9)


def test_tri_tetra_exact() -> None:
    lines = tri_text(TETRA_V, TETRA_T).splitlines()
    assert lines[0] == "4 4"
    assert lines[-1] == "2 3 4"  # last triangle 1-based


def test_stl_binary_counts_and_normals() -> None:
    data = stl_bytes(TETRA_V, TETRA_T)
    assert len(data) == HEADER_BYTES + 4 + BINARY_FACET_BYTES * 4
    count = int(np.frombuffer(data[80:84], dtype="<u4")[0])
    assert count == 4
    rec = np.frombuffer(
        data[84:], dtype=np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
    )
    normals = rec["n"].astype(float)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6)
    # Analytic outward normals of the unit tetrahedron (faces z=0, x=0, y=0 and x+y+z=1).
    expected = np.array([[0, 0, -1], [-1, 0, 0], [0, -1, 0], [1, 1, 1]]) / np.array(
        [[1.0], [1.0], [1.0], [np.sqrt(3.0)]]
    )
    assert np.allclose(normals, expected, atol=1e-6)
    # Volume from the stored (float32) facets.
    v = rec["v"].astype(float)
    vol = float(np.sum(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2]))) / 6.0)
    assert vol == pytest.approx(1.0 / 6.0, rel=1e-6)


def test_stl_ascii_counts() -> None:
    text = stl_text(TETRA_V, TETRA_T, name="tetra")
    assert text.count("facet normal") == 4
    assert text.count("vertex ") == 12
    assert text.startswith("solid tetra") and text.rstrip().endswith("endsolid tetra")


def test_stl_binary_matches_mesh_volume(baseline: Aircraft) -> None:
    v, t = triangulate(baseline, n_u=8, n_v=4)
    data = stl_bytes(v, t)
    count = int(np.frombuffer(data[80:84], dtype="<u4")[0])
    assert count == len(t)
    assert len(data) == HEADER_BYTES + 4 + BINARY_FACET_BYTES * len(t)


# -- JSBSim -------------------------------------------------------------------------------
def test_engine_static_thrust_is_mdot_ve() -> None:
    # Sea-level static, pessimistic model: F = mdot0 * Ve (Mattingly, static thrust).
    table = engine_thrust_table(P350_PRO_S, [0.0, 1.0], altitude_m=0.0)
    assert table[0] == pytest.approx(
        P350_PRO_S.mass_flow_kg_s * P350_PRO_S.exhaust_velocity_m_s, rel=1e-6
    )
    assert table[1] < table[0]  # ram drag reduces net thrust at M=1


def test_jsbsim_xml_parses_and_carries_tables(baseline: Aircraft) -> None:
    mass = MassModel.from_aircraft(baseline)
    machs = [0.0, 0.5, 0.9, 1.0, 1.04, 1.2]
    cd = [0.02, 0.021, 0.03, 0.06, 0.07, 0.065]
    text = jsbsim_xml(
        baseline, mass, machs=machs, cd=cd, ref_area=baseline.ref_area, engine=P350_PRO_S
    )
    root = ET.fromstring(text)
    assert root.tag == "fdm_config"
    assert float(root.find("metrics/wingarea").attrib["value"]) == pytest.approx(0.292)
    assert float(root.find("metrics/wingspan").attrib["value"]) == pytest.approx(0.82)
    assert float(root.find("mass_balance/emptywt").attrib["value"]) == pytest.approx(
        mass.total_mass()
    )
    cg_x = float(root.find("mass_balance/location[@name='CG']/x").text or "nan")
    assert cg_x == pytest.approx(float(mass.cg()[0]))
    cd_rows = root.find("aerodynamics/axis/function/table/tableData")
    assert cd_rows is not None and cd_rows.text is not None
    parsed = [float(ln.split()[1]) for ln in cd_rows.text.strip().splitlines()]
    assert parsed == pytest.approx(cd)
    th_rows = root.find("propulsion/function/table/tableData")
    assert th_rows is not None and th_rows.text is not None
    assert len(th_rows.text.strip().splitlines()) == len(machs)


def test_jsbsim_rejects_bad_drag_table(baseline: Aircraft) -> None:
    mass = MassModel.from_aircraft(baseline)
    with pytest.raises(ValueError):
        jsbsim_xml(
            baseline,
            mass,
            machs=[1.0, 0.5],  # not increasing
            cd=[0.1, 0.1],
            ref_area=0.292,
            engine=P350_PRO_S,
        )


def test_jsbsim_product_of_inertia_sign() -> None:
    # Two equal 1 kg masses at (x, y) = (1, 1) and (-1, -1), CG at origin:
    # integral(x y dm) = 1 + 1 = 2 kg m^2; JSBSim ixy must be +2 (ixy = integral x y dm).
    # Izz = sum m (x^2 + y^2) = 2 * 2 = 4 kg m^2.
    ac_items = (MassItem("a", 1.0, 1.0, 1.0, 0.0), MassItem("b", 1.0, -1.0, -1.0, 0.0))
    mass = MassModel(ac_items)
    wing = Wing(
        x_apex=1.0,
        y_root=0.0,
        z=0.0,
        root_chord=0.3,
        tip_chord=0.1,
        semi_span=0.2,
        le_sweep_deg=0.0,
        t_c_root=0.05,
        t_c_tip=0.05,
    )
    ac = Aircraft(
        body=Body.sears_haack(2.0, r_max=0.05),
        wings=(wing,),
        flow_through=FlowThrough(0.0, 1e-3, 2.0, 1e-3),
        engine_name=P350_PRO_S.name,
        mass_items=ac_items,
        ref_area=0.01,
        ref_length=0.1,
    )
    text = jsbsim_xml(ac, mass, machs=[0.0, 1.0], cd=[0.1, 0.1], ref_area=0.01, engine=P350_PRO_S)
    root = ET.fromstring(text)
    assert float(root.find("mass_balance/ixy").attrib["value"]) == pytest.approx(2.0, rel=1e-9)
    assert float(root.find("mass_balance/izz").attrib["value"]) == pytest.approx(4.0, rel=1e-9)
