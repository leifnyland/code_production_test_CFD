"""Body-fitted structured grid generator for axisymmetric (x, r) meridional planes.

Array layout (the contract consumed by solvers and mesh exporters, e.g. SU2)
-----------------------------------------------------------------------------
``AxisymGrid.x`` and ``AxisymGrid.r`` are node coordinate arrays, shape ``(ni + 1, nj + 1)``,
float64, SI metres, indexed ``[i, j]``:

* ``i`` runs streamwise (aft, +x) from the inflow plane ``i = 0`` (x = 0, the nose tip
  plane) to the outflow plane ``i = ni`` (x = L, the body base plane).
* ``j`` runs wall-normal from the body surface ``j = 0`` to the outer boundary ``j = nj``.
* ``r[i, 0] = Body.radius(x[i, 0])`` (wall); ``r[i, nj] = r[i, 0] + far_field * L``.
* Node ``(0, 0)`` is the nose tip on the axis (r = 0).  The axis itself is *inside* the
  body, so there are no axis cells: the grid is a pure O-free "wall + far field" strip.
* The cell ``(i, j)`` is bounded by nodes ``(i, j), (i+1, j), (i+1, j+1), (i, j+1)``;
  cell arrays have shape ``(ni, nj)``.  With +x to the right and +r up, ``(i, j) ->
  (i+1, j) -> (i+1, j+1) -> (i, j+1)`` is counter-clockwise (positive 2-D area).
* Boundaries: ``i = 0`` inflow (freestream), ``i = ni`` supersonic outflow, ``j = 0`` slip
  wall (body), ``j = nj`` far field.  A 3-D wedge/revolved mesh is obtained by rotating the
  (x, r) plane about the x axis: ``y = r cos(phi)``, ``z = r sin(phi)``.

Grid lines ``i = const`` are straight lines of constant x (algebraic grid); wall-normal
spacing is clustered toward the wall with a tanh law.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sonicrc.geometry.body import Body

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class AxisymGrid:
    """Structured (x, r) node grid; see the module docstring for the array layout."""

    x: FloatArray  # [m], shape (ni + 1, nj + 1)
    r: FloatArray  # [m], shape (ni + 1, nj + 1)
    length: float  # body length [m]

    @property
    def ni(self) -> int:
        """Number of cells in the streamwise direction."""
        return int(self.x.shape[0] - 1)

    @property
    def nj(self) -> int:
        """Number of cells in the wall-normal direction."""
        return int(self.x.shape[1] - 1)


def generate_grid(
    body: Body | Callable[[FloatArray], FloatArray],
    ni: int,
    nj: int,
    length: float | None = None,
    far_field: float = 1.2,
    wall_clustering: float = 1.5,
) -> AxisymGrid:
    """Algebraic body-fitted grid with ``ni`` x ``nj`` cells; lengths in m.

    Args:
        body: a ``Body`` or a radius function r(x) [m] valid on [0, length].
        length: body length [m]; required if ``body`` is a function.
        far_field: outer boundary offset from the wall in body lengths (1-1.5 typical).
        wall_clustering: tanh stretching strength (0 = uniform, ~2-3 = strong).
    """
    if ni < 2 or nj < 2:
        raise ValueError("ni and nj must be >= 2")
    if isinstance(body, Body):
        length = body.length
        radius: Callable[[FloatArray], FloatArray] = body.radius
    else:
        if length is None:
            raise ValueError("length is required when body is a function")
        radius = body
    assert length is not None
    xi = np.linspace(0.0, 1.0, ni + 1)
    eta = np.linspace(0.0, 1.0, nj + 1)
    if wall_clustering > 0.0:
        s = 1.0 + np.tanh(wall_clustering * (eta - 1.0)) / np.tanh(wall_clustering)
    else:
        s = eta
    xw = length * xi
    rw = np.asarray(radius(xw), dtype=float)
    x = np.repeat(xw[:, None], nj + 1, axis=1)
    r = rw[:, None] + s[None, :] * (far_field * length)
    return AxisymGrid(x=x, r=r, length=float(length))
