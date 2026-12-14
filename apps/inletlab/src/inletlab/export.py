"""Spike/centrebody + cowl meridian profile as CSV, and a revolved closed ASCII STL.

x is aft from the cowl lip (lip plane x = 0, spike tip x < 0), r is radius [m]. The STL is the
closed solid of revolution of the meridian loop (spike or centrebody, lip face, cowl outer skin,
aft face); the duct interior is not modelled. Cowl length = 1.5 x lip diameter (as drag.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from inletlab.geometry import AxiSpike, InletGeometry, Ramp2D

COWL_LENGTH_PER_DIAMETER = 1.5
Point = tuple[float, float]  # (x, r) [m]
Vec = tuple[float, float, float]
Tri = tuple[Vec, Vec, Vec]


@dataclass(frozen=True)
class Profile:
    """Meridian pieces: centrebody polyline (empty if none), cowl polyline, cowl length [m].

    ``axis_start``: the centrebody starts on the axis (spike tip or flat nose), so the loop
    closes along the axis; otherwise it is a constant-radius body closed by the aft face.
    """

    centrebody: tuple[Point, ...]
    cowl: tuple[Point, ...]
    length: float
    axis_start: bool


def _spike_points(s: AxiSpike) -> tuple[Point, ...]:
    t = math.tan(s.cone_half_angle)
    r0 = -s.tip_x * t  # cone radius at the lip plane
    rc = s.centrebody_r
    if 0.0 < rc < r0:  # cone truncated to a constant-radius centrebody before the lip
        return (s.tip_x, 0.0), (s.tip_x + rc / t, rc), (0.0, rc)
    return (s.tip_x, 0.0), (0.0, r0)


def profile(inlet: InletGeometry) -> Profile:
    """Meridian profile of a Pitot or AxiSpike inlet (SI metres)."""
    if isinstance(inlet, Ramp2D):
        raise ValueError("export supports axisymmetric inlets (pitot, axispike) only")
    if isinstance(inlet, AxiSpike):
        r_lip = inlet.cowl_lip_r
        centre = _spike_points(inlet)
        axis = True
    else:
        r_lip = inlet.lip_radius
        rc = inlet.centrebody_radius
        length_tmp = COWL_LENGTH_PER_DIAMETER * 2.0 * r_lip
        axis = rc == 0.0
        centre = () if axis else ((0.0, rc), (length_tmp, rc))
    length = COWL_LENGTH_PER_DIAMETER * 2.0 * r_lip
    return Profile(centre, ((0.0, r_lip), (length, r_lip)), length, axis)


def profile_rows(p: Profile) -> list[tuple[str, float, float]]:
    """(part, x, r) rows with x non-decreasing: centrebody then cowl."""
    rows = [("centrebody", x, r) for x, r in p.centrebody]
    rows += [("cowl", x, r) for x, r in p.cowl]
    return rows


def write_csv(inlet: InletGeometry, path: str | Path) -> int:
    """Write the profile CSV (columns part,x_m,r_m); returns the number of rows."""
    rows = profile_rows(profile(inlet))
    lines = ["part,x_m,r_m"] + [f"{part},{x:.6e},{r:.6e}" for part, x, r in rows]
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")
    return len(rows)


def _loop(p: Profile) -> list[Point]:
    """Closed meridian loop (x, r) in order."""
    if p.axis_start:
        start = list(p.centrebody) if p.centrebody else [(0.0, 0.0)]
        return start + list(p.cowl) + [(p.length, 0.0)]
    return [p.centrebody[0], *p.cowl, p.centrebody[-1]]


def _sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(a: Vec) -> float:
    return math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)


def _volume6(tri: Tri) -> float:
    """Six times the signed tetrahedron volume to the origin (positive if outward)."""
    a, b, c = tri
    return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (
        b[0] * c[1] - b[1] * c[0]
    )


def revolve(inlet: InletGeometry, n_theta: int = 48) -> list[Tri]:
    """Facets (3 vertices of (x, y, z) [m]) of the closed solid of revolution, outward normals."""
    loop = _loop(profile(inlet))
    tris: list[Tri] = []

    def vert(p: Point, j: int) -> Vec:
        th = 2.0 * math.pi * j / n_theta
        return (p[0], p[1] * math.cos(th), p[1] * math.sin(th))

    for k in range(len(loop)):
        p, q = loop[k], loop[(k + 1) % len(loop)]
        if p[1] == 0.0 and q[1] == 0.0:  # edge on the axis collapses to nothing
            continue
        for j in range(n_theta):
            j1 = (j + 1) % n_theta
            a, b, c, d = vert(p, j), vert(q, j), vert(q, j1), vert(p, j1)
            for tri in ((a, b, c), (a, c, d)):
                if _norm(_cross(_sub(tri[1], tri[0]), _sub(tri[2], tri[0]))) > 1e-18:
                    tris.append(tri)
    if sum(_volume6(t) for t in tris) < 0.0:  # flip the whole set if it came out inward
        tris = [(t[0], t[2], t[1]) for t in tris]
    return tris


def write_stl(
    inlet: InletGeometry, path: str | Path, n_theta: int = 48, name: str = "inlet"
) -> int:
    """Write the revolved solid as ASCII STL (metres); returns the facet count."""
    tris = revolve(inlet, n_theta)
    out = [f"solid {name}"]
    for tri in tris:
        c = _cross(_sub(tri[1], tri[0]), _sub(tri[2], tri[0]))
        n = _norm(c)
        out.append(f"  facet normal {c[0] / n:.6e} {c[1] / n:.6e} {c[2] / n:.6e}")
        out.append("    outer loop")
        out.extend(f"      vertex {v[0]:.9e} {v[1]:.9e} {v[2]:.9e}" for v in tri)
        out.append("    endloop")
        out.append("  endfacet")
    out.append(f"endsolid {name}")
    Path(path).write_text("\n".join(out) + "\n", encoding="ascii")
    return len(tris)
