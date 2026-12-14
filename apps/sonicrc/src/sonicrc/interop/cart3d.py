"""Cart3D ASCII ``.tri`` writer for a triangle surface mesh (coordinates in m).

Format: first line ``npts ntris``; then ``npts`` lines ``x y z``; then ``ntris`` lines of three
1-based vertex indices. Triangles keep the orientation given by ``triangulate`` (outward).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def tri_text(vertices: FloatArray, triangles: IntArray) -> str:
    """Cart3D ASCII ``.tri`` text for vertices (N, 3) m and 0-based triangles (M, 3)."""
    v = np.asarray(vertices, dtype=float)
    t = np.asarray(triangles, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if t.ndim != 2 or t.shape[1] != 3:
        raise ValueError("triangles must have shape (M, 3)")
    if t.size and (t.min() < 0 or t.max() >= len(v)):
        raise ValueError("triangle index out of range")
    lines = [f"{len(v)} {len(t)}"]
    lines += [f"{x:.9e} {y:.9e} {z:.9e}" for x, y, z in v]
    lines += [f"{a + 1} {b + 1} {c + 1}" for a, b, c in t]
    return "\n".join(lines) + "\n"


def write_tri(path: str, vertices: FloatArray, triangles: IntArray) -> None:
    """Write the Cart3D ``.tri`` file at ``path`` (metres)."""
    with open(path, "w", encoding="ascii") as fh:
        fh.write(tri_text(vertices, triangles))
