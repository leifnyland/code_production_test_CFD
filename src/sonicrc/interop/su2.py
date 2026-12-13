"""SU2 exporters: native ``.su2`` 2-D mesh from the axisymmetric (x, r) grid, and config text.

Mesh: node (i, j) of ``AxisymGrid`` gets index ``i * (nj + 1) + j``; the (x, r) plane is written
as SU2 2-D coordinates (x, y = r). Each cell (i, j) becomes a VTK quadrilateral (type 9) with
nodes ordered (i, j), (i+1, j), (i+1, j+1), (i, j+1), counter-clockwise in the (x, r) plane.

Markers: ``wall`` (j = 0, body), ``farfield`` (j = nj), ``inflow`` (i = 0), ``outflow`` (i = ni).
Lengths in m. The config uses ``AXISYMMETRIC= YES`` so SU2 treats y as the radial coordinate.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from sonicrc.cfd.grid import AxisymGrid

IntArray = NDArray[np.int64]

VTK_LINE = 3
VTK_QUAD = 9

Solver = Literal["EULER", "RANS"]


def _node_ids(grid: AxisymGrid) -> IntArray:
    """Node index array of shape (ni + 1, nj + 1): ``i * (nj + 1) + j``."""
    ni, nj = grid.ni, grid.nj
    return np.arange((ni + 1) * (nj + 1), dtype=np.int64).reshape(ni + 1, nj + 1)


def cell_connectivity(grid: AxisymGrid) -> IntArray:
    """Quad connectivity (ni * nj, 4) of 0-based node indices, counter-clockwise."""
    nid = _node_ids(grid)
    a = nid[:-1, :-1]
    b = nid[1:, :-1]
    c = nid[1:, 1:]
    d = nid[:-1, 1:]
    return np.stack([a, b, c, d], axis=-1).reshape(-1, 4)


def boundary_edges(grid: AxisymGrid) -> dict[str, IntArray]:
    """Boundary edges per marker tag, each (n, 2) of 0-based node indices."""
    nid = _node_ids(grid)
    ni, nj = grid.ni, grid.nj
    edges = {
        "wall": np.stack([nid[:-1, 0], nid[1:, 0]], axis=-1),
        "farfield": np.stack([nid[:-1, nj], nid[1:, nj]], axis=-1),
        "inflow": np.stack([nid[0, :-1], nid[0, 1:]], axis=-1),
        "outflow": np.stack([nid[ni, :-1], nid[ni, 1:]], axis=-1),
    }
    return {k: v.reshape(-1, 2) for k, v in edges.items()}


def su2_mesh_text(grid: AxisymGrid) -> str:
    """Native SU2 mesh (``NDIME= 2``) for an axisymmetric (x, r) grid; coordinates in m."""
    pts = np.column_stack([grid.x.ravel(), grid.r.ravel()])
    quads = cell_connectivity(grid)
    markers = boundary_edges(grid)
    lines = ["NDIME= 2", f"NELEM= {len(quads)}"]
    for k, q in enumerate(quads):
        lines.append(f"{VTK_QUAD} " + " ".join(str(int(v)) for v in q) + f" {k}")
    lines.append(f"NPOIN= {len(pts)}")
    for k, (x, y) in enumerate(pts):
        lines.append(f"{float(x)!r} {float(y)!r} {k}")
    lines.append(f"NMARK= {len(markers)}")
    for tag, edges in markers.items():
        lines.append(f"MARKER_TAG= {tag}")
        lines.append(f"MARKER_ELEMS= {len(edges)}")
        lines += [f"{VTK_LINE} {int(a)} {int(b)}" for a, b in edges]
    return "\n".join(lines) + "\n"


def su2_config_text(
    *,
    mach: float,
    aoa_deg: float,
    ref_area: float,
    ref_length: float,
    mesh_file: str = "mesh.su2",
    solver: Solver = "EULER",
    cfl: float = 2.0,
    iterations: int = 2000,
) -> str:
    """SU2 config for a steady axisymmetric Euler or RANS run.

    Args:
        mach: freestream Mach number [-].
        aoa_deg: angle of attack [deg] (the only angle in this file; SU2 requires degrees).
        ref_area: reference area [m^2] (for the drag coefficients).
        ref_length: reference length [m].
        solver: "EULER" (slip wall) or "RANS" (adiabatic no-slip wall, SA turbulence).
    """
    if mach <= 0.0:
        raise ValueError("mach must be positive")
    if ref_area <= 0.0 or ref_length <= 0.0:
        raise ValueError("ref_area and ref_length must be positive")
    if solver not in ("EULER", "RANS"):
        raise ValueError(f"unknown solver {solver!r}")
    if solver == "EULER":
        wall_marker = "MARKER_EULER= ( wall )"
    else:
        wall_marker = "MARKER_HEATFLUX= ( wall, 0.0 )"
    lines = [
        "% sonicrc generated SU2 config: axisymmetric " + solver + " run",
        f"SOLVER= {solver}",
        "KIND_TURB_MODEL= NONE" if solver == "EULER" else "KIND_TURB_MODEL= SA",
        "AXISYMMETRIC= YES",
        "MATH_PROBLEM= DIRECT",
        f"MACH_NUMBER= {mach!r}",
        f"AOA= {aoa_deg!r}",
        f"REF_AREA= {ref_area!r}",
        f"REF_LENGTH= {ref_length!r}",
        "REF_DIMENSIONALIZATION= FREESTREAM_VEL_EQ_MACH",
        "CONV_NUM_METHOD_FLOW= JST" if solver == "EULER" else "CONV_NUM_METHOD_FLOW= ROE",
        "TIME_DISCRE_FLOW= EULER_IMPLICIT",
        f"CFL_NUMBER= {cfl!r}",
        f"ITER= {iterations}",
        f"MESH_FILENAME= {mesh_file}",
        "MESH_FORMAT= SU2",
        "OUTPUT_FILES= (RESTART, PARAVIEW)",
        "% boundary conditions (axisymmetric strip; see mesh markers)",
        "MARKER_FAR= ( inflow, farfield )",
        "MARKER_SUPERSONIC_OUTLET= ( outflow )",
        wall_marker,
        "",
    ]
    return "\n".join(lines)
