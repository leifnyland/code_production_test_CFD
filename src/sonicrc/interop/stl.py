"""STL writers (binary and ASCII) for a triangle surface mesh; coordinates in m.

Facet normals are computed from the vertex order (right-hand rule), which is outward for the
meshes produced by ``geometry.aircraft.triangulate``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# 80-byte header, uint32 count, then per facet: normal(3 f4), vertices(9 f4), attribute u2.
_FACET = np.dtype([("normal", "<f4", (3,)), ("verts", "<f4", (3, 3)), ("attr", "<u2")])
BINARY_FACET_BYTES = 50
HEADER_BYTES = 80


def _facets(vertices: FloatArray, triangles: IntArray) -> tuple[FloatArray, FloatArray]:
    """Corner coordinates (M, 3, 3) and unit normals (M, 3) for each triangle."""
    v = np.asarray(vertices, dtype=float)
    t = np.asarray(triangles, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if t.ndim != 2 or t.shape[1] != 3:
        raise ValueError("triangles must have shape (M, 3)")
    corners = v[t]  # (M, 3, 3)
    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    unit = np.divide(n, norm, out=np.zeros_like(n), where=norm > 0.0)
    return corners, unit


def stl_bytes(vertices: FloatArray, triangles: IntArray) -> bytes:
    """Binary STL file contents for the mesh (metres, little-endian float32)."""
    corners, unit = _facets(vertices, triangles)
    rec = np.zeros(len(corners), dtype=_FACET)
    rec["normal"] = unit
    rec["verts"] = corners
    header = b"sonicrc binary STL".ljust(HEADER_BYTES, b" ")
    return header + np.uint32(len(corners)).tobytes() + rec.tobytes()


def stl_text(vertices: FloatArray, triangles: IntArray, name: str = "sonicrc") -> str:
    """ASCII STL text for the mesh (metres)."""
    corners, unit = _facets(vertices, triangles)
    lines = [f"solid {name}"]
    for n, tri in zip(unit, corners, strict=True):
        lines.append(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}")
        lines.append("    outer loop")
        for p in tri:
            lines.append(f"      vertex {p[0]:.9e} {p[1]:.9e} {p[2]:.9e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {name}")
    return "\n".join(lines) + "\n"


def write_stl(path: str, vertices: FloatArray, triangles: IntArray, *, binary: bool = True) -> None:
    """Write a binary (default) or ASCII STL file at ``path`` (metres)."""
    if binary:
        with open(path, "wb") as fh:
            fh.write(stl_bytes(vertices, triangles))
    else:
        with open(path, "w", encoding="ascii") as fh:
            fh.write(stl_text(vertices, triangles))
