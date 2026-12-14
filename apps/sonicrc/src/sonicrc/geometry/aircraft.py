"""Aircraft assembly, TOML config loader and watertight surface triangulation.

TOML schema (lengths in m, areas in m^2, masses in kg, angles in degrees):
  [aircraft]  name, engine, ref_area, ref_length
  [body]      length, then either ``x_over_l`` + ``radius`` arrays, or
              ``kind = "sears_haack"`` (+ ``r_max`` or ``volume``), or
              ``kind = "von_karman"`` (+ ``r_base``)
  [wings.<name>]  x_apex, y_root, z, root_chord, tip_chord, semi_span, le_sweep_deg,
                  t_c_root, t_c_tip, airfoil, vertical
  [flow_through]  inlet_x, inlet_area, exit_x, exit_area
  [[mass_items]]  name, mass_kg, x, y, z
"""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sonicrc.geometry.airfoil import Airfoil
from sonicrc.geometry.body import Body
from sonicrc.geometry.wing import Wing
from sonicrc.propulsion.table import ThrustTable, load_thrust_table

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Mesh = tuple[FloatArray, IntArray]


@dataclass(frozen=True)
class FlowThrough:
    """Internal flow stream tube: area grows linearly from inlet to exit, 0 elsewhere."""

    inlet_x: float
    inlet_area: float
    exit_x: float
    exit_area: float

    def __post_init__(self) -> None:
        if self.exit_x <= self.inlet_x:
            raise ValueError("exit_x must be aft of inlet_x")

    def area(self, x: ArrayLike) -> FloatArray:
        """Stream-tube cross-section area (m^2) at station ``x`` (m)."""
        xa = np.asarray(x, dtype=float)
        f = (xa - self.inlet_x) / (self.exit_x - self.inlet_x)
        a = self.inlet_area + (self.exit_area - self.inlet_area) * f
        return np.where((f >= 0.0) & (f <= 1.0), a, 0.0)


class MassItem(NamedTuple):
    """Point mass: ``mass_kg`` (kg) located at (x, y, z) (m)."""

    name: str
    mass_kg: float
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class Aircraft:
    """Complete geometry contract; ``ref_area`` (m^2) and ``ref_length`` (m) normalise C_D etc."""

    body: Body
    wings: tuple[Wing, ...]
    flow_through: FlowThrough
    engine_name: str
    mass_items: tuple[MassItem, ...]
    ref_area: float
    ref_length: float
    name: str = "aircraft"
    thrust_table: ThrustTable | None = field(default=None, repr=False, compare=False)
    _by_name: dict[str, Wing] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        names = [w.name for w in self.wings]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate wing names: {names}")
        object.__setattr__(self, "_by_name", {w.name: w for w in self.wings})

    def wing(self, name: str) -> Wing:
        """Return the lifting surface called ``name`` (e.g. "wing", "fin", "canard")."""
        return self._by_name[name]

    def total_mass(self) -> float:
        """Sum of mass items (kg)."""
        return float(sum(m.mass_kg for m in self.mass_items))


# -- TOML I/O ---------------------------------------------------------------------------
def _body_from_toml(d: dict[str, Any]) -> Body:
    length = float(d["length"])
    kind = d.get("kind", "points")
    if kind == "sears_haack":
        return Body.sears_haack(length, volume=d.get("volume"), r_max=d.get("r_max"))
    if kind == "von_karman":
        return Body.von_karman(length, float(d["r_base"]))
    if kind != "points":
        raise ValueError(f"unknown body kind {kind!r}")
    return Body(
        length, tuple(float(v) for v in d["x_over_l"]), tuple(float(v) for v in d["radius"])
    )


def _wing_from_toml(name: str, d: dict[str, Any]) -> Wing:
    return Wing(
        x_apex=float(d["x_apex"]),
        y_root=float(d.get("y_root", 0.0)),
        z=float(d.get("z", 0.0)),
        root_chord=float(d["root_chord"]),
        tip_chord=float(d["tip_chord"]),
        semi_span=float(d["semi_span"]),
        le_sweep_deg=float(d["le_sweep_deg"]),
        t_c_root=float(d["t_c_root"]),
        t_c_tip=float(d.get("t_c_tip", d["t_c_root"])),
        airfoil=Airfoil(str(d.get("airfoil", "biconvex"))),
        vertical=bool(d.get("vertical", False)),
        name=name,
    )


def aircraft_from_dict(cfg: dict[str, Any], base_dir: str | Path | None = None) -> Aircraft:
    """Build an Aircraft from a parsed TOML dictionary (see module docstring).

    Optional ``[propulsion] thrust_table = "path.toml"`` (relative to ``base_dir``) attaches an
    installed-thrust table used by the "installed" thrust model.
    """
    tt = cfg.get("propulsion", {}).get("thrust_table")
    table = load_thrust_table(Path(base_dir or ".") / str(tt)) if tt else None
    ac = cfg["aircraft"]
    ft = cfg["flow_through"]
    return Aircraft(
        body=_body_from_toml(cfg["body"]),
        wings=tuple(_wing_from_toml(n, d) for n, d in cfg["wings"].items()),
        flow_through=FlowThrough(
            float(ft["inlet_x"]),
            float(ft["inlet_area"]),
            float(ft["exit_x"]),
            float(ft["exit_area"]),
        ),
        engine_name=str(ac["engine"]),
        mass_items=tuple(
            MassItem(
                str(m["name"]), float(m["mass_kg"]), float(m["x"]), float(m["y"]), float(m["z"])
            )
            for m in cfg.get("mass_items", [])
        ),
        ref_area=float(ac["ref_area"]),
        ref_length=float(ac["ref_length"]),
        name=str(ac.get("name", "aircraft")),
        thrust_table=table,
    )


def load_aircraft(path: str | Path) -> Aircraft:
    """Load an Aircraft from a TOML file (angles in degrees, lengths in metres)."""
    with open(path, "rb") as fh:
        return aircraft_from_dict(tomllib.load(fh), Path(path).parent)


def dump_aircraft(ac: Aircraft) -> str:
    """Serialise to TOML text readable by ``load_aircraft`` (analytic bodies become point sets)."""

    def arr(v: Sequence[float]) -> str:
        return "[" + ", ".join(repr(float(x)) for x in v) + "]"

    b = ac.body
    out = [
        "[aircraft]",
        f'name = "{ac.name}"',
        f'engine = "{ac.engine_name}"',
        f"ref_area = {ac.ref_area!r}",
        f"ref_length = {ac.ref_length!r}",
        "",
        "[body]",
        f"length = {b.length!r}",
        f"x_over_l = {arr(b.x_over_l)}",
        f"radius = {arr(b.radius_pts)}",
        "",
    ]
    for w in ac.wings:
        out += [
            f"[wings.{w.name}]",
            f"x_apex = {w.x_apex!r}",
            f"y_root = {w.y_root!r}",
            f"z = {w.z!r}",
            f"root_chord = {w.root_chord!r}",
            f"tip_chord = {w.tip_chord!r}",
            f"semi_span = {w.semi_span!r}",
            f"le_sweep_deg = {w.le_sweep_deg!r}",
            f"t_c_root = {w.t_c_root!r}",
            f"t_c_tip = {w.t_c_tip!r}",
            f'airfoil = "{w.airfoil.name}"',
            f"vertical = {str(w.vertical).lower()}",
            "",
        ]
    f = ac.flow_through
    out += [
        "[flow_through]",
        f"inlet_x = {f.inlet_x!r}",
        f"inlet_area = {f.inlet_area!r}",
        f"exit_x = {f.exit_x!r}",
        f"exit_area = {f.exit_area!r}",
        "",
    ]
    for m in ac.mass_items:
        out += [
            "[[mass_items]]",
            f'name = "{m.name}"',
            f"mass_kg = {m.mass_kg!r}",
            f"x = {m.x!r}",
            f"y = {m.y!r}",
            f"z = {m.z!r}",
            "",
        ]
    return "\n".join(out)


# -- triangulation ----------------------------------------------------------------------
def _loft(sections: list[FloatArray]) -> Mesh:
    """Close a stack of sections into a watertight solid with outward-facing triangles.

    Each section is an (L, 3) closed loop of points, or (1, 3) for a single apex point (only
    allowed at either end).  Loop sections get a centroid-fan cap.
    """
    verts: list[FloatArray] = []
    index: list[IntArray] = []
    n = 0
    for sec in sections:
        verts.append(sec)
        index.append(np.arange(n, n + len(sec)))
        n += len(sec)
    tris: list[tuple[int, int, int]] = []
    for ia, ib in pairwise(index):
        if len(ia) == 1:
            tris += [(int(ia[0]), int(ib[(i + 1) % len(ib)]), int(ib[i])) for i in range(len(ib))]
        elif len(ib) == 1:
            tris += [(int(ia[i]), int(ia[(i + 1) % len(ia)]), int(ib[0])) for i in range(len(ia))]
        else:
            k = len(ia)
            for i in range(k):
                j = (i + 1) % k
                a, b, c, d = int(ia[i]), int(ia[j]), int(ib[j]), int(ib[i])
                tris += [(a, b, c), (a, c, d)]
    cap_pts: list[FloatArray] = []
    for sec, ids, first in ((sections[0], index[0], True), (sections[-1], index[-1], False)):
        if len(sec) == 1:
            continue
        c_id = n + len(cap_pts)
        cap_pts.append(sec.mean(axis=0, keepdims=True))
        k = len(ids)
        for i in range(k):
            a, b = int(ids[i]), int(ids[(i + 1) % k])
            tris.append((c_id, b, a) if first else (c_id, a, b))
    v = np.vstack(verts + cap_pts)
    t = np.asarray(tris, dtype=np.int64)
    if _signed_volume(v, t) < 0:
        t = t[:, ::-1].copy()
    return v, t


def _signed_volume(v: FloatArray, t: IntArray) -> float:
    """Signed volume (m^3) of a closed triangle mesh (positive for outward normals)."""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)


def mesh_volume(vertices: FloatArray, triangles: IntArray) -> float:
    """Enclosed volume (m^3) of a closed, consistently-oriented triangle mesh."""
    return abs(_signed_volume(vertices, triangles))


def _body_mesh(body: Body, n_u: int, n_v: int) -> Mesh:
    x = 0.5 * body.length * (1.0 - np.cos(np.linspace(0.0, np.pi, n_v + 1)))
    r = body.radius(x)
    th = np.linspace(0.0, 2.0 * np.pi, n_u, endpoint=False)
    sections: list[FloatArray] = []
    for xi, ri in zip(x, r, strict=True):
        if ri <= 1e-12 and xi in (x[0], x[-1]):
            sections.append(np.array([[xi, 0.0, 0.0]]))
        else:
            sections.append(np.column_stack([np.full(n_u, xi), ri * np.cos(th), ri * np.sin(th)]))
    return _loft(sections)


def _wing_sections(w: Wing, s: FloatArray, n_u: int) -> list[FloatArray]:
    """Closed airfoil loops (upper surface LE->TE then lower TE->LE) at root-distance ``s``."""
    xc = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_u)))
    secs: list[FloatArray] = []
    for si in s:
        y_arg = si if w.vertical else w.y_root + si
        c = float(w.chord(y_arg))
        half = 0.5 * w.airfoil.thickness(xc) * float(w.t_c(y_arg)) * c
        xs = float(w.x_le(y_arg)) + xc * c
        xs_loop = np.concatenate([xs, xs[-2:0:-1]])
        off = np.concatenate([half, -half[-2:0:-1]])
        m = len(xs_loop)
        if w.vertical:
            pts = np.column_stack([xs_loop, w.y_root + off, np.full(m, w.z + si)])
        else:
            pts = np.column_stack([xs_loop, np.full(m, y_arg), w.z + off])
        secs.append(pts)
    return secs


def _wing_meshes(w: Wing, n_u: int, n_v: int) -> list[Mesh]:
    s = np.linspace(0.0, w.semi_span, n_v + 1)
    secs = _wing_sections(w, s, n_u)
    if w.vertical:
        return [_loft(secs)]
    if w.y_root == 0.0:  # one solid spanning both halves
        mirror = [p * np.array([1.0, -1.0, 1.0]) for p in secs[:0:-1]]
        return [_loft(mirror + secs)]
    mirrored = [p * np.array([1.0, -1.0, 1.0]) for p in secs]
    return [_loft(secs), _loft(mirrored)]


def _merge(meshes: Sequence[Mesh]) -> Mesh:
    verts, tris, off = [], [], 0
    for v, t in meshes:
        verts.append(v)
        tris.append(t + off)
        off += len(v)
    return np.vstack(verts), np.vstack(tris)


def triangulate_components(ac: Aircraft, n_u: int, n_v: int) -> dict[str, Mesh]:
    """Closed watertight triangle meshes per component (``"body"`` and each wing name).

    ``n_u``: points around the body circumference / around each airfoil is ``2*(n_u-1)``
    (chordwise stations).  ``n_v``: axial segments on the body / spanwise segments per half-wing.
    Components are independent solids; they are not boolean-unioned (wings overlap the body).
    """
    if n_u < 4 or n_v < 2:
        raise ValueError("need n_u >= 4 and n_v >= 2")
    out: dict[str, Mesh] = {"body": _body_mesh(ac.body, n_u, n_v)}
    for w in ac.wings:
        out[w.name] = _merge(_wing_meshes(w, n_u, n_v))
    return out


def triangulate(ac: Aircraft, n_u: int, n_v: int) -> Mesh:
    """Merged mesh ``(vertices (N,3) m, triangles (M,3) int)``; each component is closed."""
    return _merge(list(triangulate_components(ac, n_u, n_v).values()))
