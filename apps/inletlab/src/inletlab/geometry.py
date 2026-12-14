"""Inlet geometry: Pitot, axisymmetric spike and 2D multi-ramp inlets (SI, angles in rad).

Coordinates: x aft from the cowl lip (highlight, x = 0), so the external compression
surface starts at x < 0. Axisymmetric r >= 0; 2D y measured up from the first-ramp apex.
``capture_area`` is the reference area for the mass-flow ratio (cowl-lip area projected
on the freestream, measured from the apex/axis); ``entry_area`` is the open annulus/duct
area at the lip plane that feeds the diffuser.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from sonicrc.core.constants import GAMMA
from sonicrc.core.gasdynamics import (
    oblique_shock_beta,
    oblique_shock_post_mach,
)

DEFAULT_LIP_BLUNTNESS: float = 0.03  # lip radius / capture radius (rounded RC cowl; sharp ~0.005)


@dataclass(frozen=True)
class Pitot:
    """Pitot (normal-shock) inlet: lip radius [m], optional centrebody radius [m]."""

    lip_radius: float
    centrebody_radius: float = 0.0
    lip_bluntness: float = DEFAULT_LIP_BLUNTNESS  # cowl-lip radius / capture radius [-]

    def __post_init__(self) -> None:
        if not 0.0 <= self.centrebody_radius < self.lip_radius:
            raise ValueError("need 0 <= centrebody_radius < lip_radius")
        if self.lip_bluntness < 0.0:
            raise ValueError("lip_bluntness must be >= 0")

    @property
    def capture_area(self) -> float:
        """Capture (cowl-lip) area [m^2]."""
        return math.pi * self.lip_radius**2

    @property
    def entry_area(self) -> float:
        """Annular flow area at the lip plane [m^2]."""
        return math.pi * (self.lip_radius**2 - self.centrebody_radius**2)


@dataclass(frozen=True)
class AxiSpike:
    """Axisymmetric conical-spike inlet.

    cone_half_angle [rad]; tip_x [m] (< 0, tip upstream of the lip); cowl_lip_r [m];
    centrebody_r [m] constant-radius body radius at the lip plane (cone is truncated to it).
    """

    cone_half_angle: float
    tip_x: float
    cowl_lip_r: float
    centrebody_r: float = 0.0
    lip_bluntness: float = DEFAULT_LIP_BLUNTNESS  # cowl-lip radius / capture radius [-]

    def __post_init__(self) -> None:
        if self.cone_half_angle <= 0.0 or self.tip_x >= 0.0 or self.cowl_lip_r <= 0.0:
            raise ValueError("need cone_half_angle > 0, tip_x < 0, cowl_lip_r > 0")
        if not 0.0 <= self.centrebody_r < self.cowl_lip_r:
            raise ValueError("need 0 <= centrebody_r < cowl_lip_r")

    @property
    def capture_area(self) -> float:
        """Capture area pi*r_lip^2 [m^2]."""
        return math.pi * self.cowl_lip_r**2

    @property
    def entry_area(self) -> float:
        """Annular area at the lip plane [m^2]."""
        return math.pi * (self.cowl_lip_r**2 - self.centrebody_r**2)

    @property
    def lip_ray_angle(self) -> float:
        """Angle [rad] of the ray from the tip to the cowl lip, atan(r_lip/-x_tip)."""
        return math.atan2(self.cowl_lip_r, -self.tip_x)

    @classmethod
    def on_lip(
        cls,
        mach: float,
        cone_half_angle: float,
        cowl_lip_r: float,
        centrebody_r: float = 0.0,
        lip_bluntness: float = DEFAULT_LIP_BLUNTNESS,
        gamma: float = GAMMA,
    ) -> AxiSpike:
        """Spike whose conical shock lands on the cowl lip at freestream ``mach``."""
        from sonicrc.core.gasdynamics import taylor_maccoll

        beta = taylor_maccoll(mach, cone_half_angle, gamma).shock_angle
        return cls(cone_half_angle, -cowl_lip_r / math.tan(beta), cowl_lip_r, centrebody_r,
                   lip_bluntness)


@dataclass(frozen=True)
class Ramp2D:
    """Two-dimensional external-compression multi-ramp inlet.

    ramp_angles: incremental turning angle of each ramp [rad]; width [m];
    apex_x: x of the first-ramp apex [m] (< 0); cowl_h: lip height above the apex plane [m];
    corner_x: x of the corners between ramps [m] (len = n_ramps - 1, increasing, < 0).
    """

    ramp_angles: tuple[float, ...]
    width: float
    apex_x: float
    cowl_h: float
    corner_x: tuple[float, ...] = ()
    lip_bluntness: float = DEFAULT_LIP_BLUNTNESS  # cowl-lip radius / capture height [-]

    def __post_init__(self) -> None:
        n = len(self.ramp_angles)
        if n < 1 or any(a <= 0.0 for a in self.ramp_angles):
            raise ValueError("need >= 1 ramp, all angles > 0")
        if self.apex_x >= 0.0 or self.cowl_h <= 0.0 or self.width <= 0.0:
            raise ValueError("need apex_x < 0, cowl_h > 0, width > 0")
        if len(self.corner_x) != n - 1:
            raise ValueError("corner_x must have n_ramps - 1 entries")
        xs = (self.apex_x, *self.corner_x, 0.0)
        if any(b <= a for a, b in itertools.pairwise(xs)):
            raise ValueError("corners must increase from apex_x and stay < 0")

    @property
    def n_ramps(self) -> int:
        """Number of ramps (= number of external oblique shocks)."""
        return len(self.ramp_angles)

    def corners(self) -> list[tuple[float, float]]:
        """(x, y) of the apex and each ramp corner [m]."""
        pts = [(self.apex_x, 0.0)]
        phi = 0.0
        for i, cx in enumerate(self.corner_x):
            phi += self.ramp_angles[i]
            x0, y0 = pts[-1]
            pts.append((cx, y0 + (cx - x0) * math.tan(phi)))
        return pts

    def surface_height(self, x: float = 0.0) -> float:
        """Ramp surface height [m] at station ``x`` (<= 0 region of the ramps)."""
        pts = self.corners()
        k = max(i for i, p in enumerate(pts) if p[0] <= x)
        phi = sum(self.ramp_angles[: k + 1])
        return pts[k][1] + (x - pts[k][0]) * math.tan(phi)

    @property
    def capture_area(self) -> float:
        """Capture area width*cowl_h [m^2] (lip height above the apex plane)."""
        return self.width * self.cowl_h

    @property
    def entry_area(self) -> float:
        """Duct area at the lip plane width*(cowl_h - y_surface(0)) [m^2]."""
        return self.width * (self.cowl_h - self.surface_height(0.0))

    @classmethod
    def on_lip(
        cls,
        mach: float,
        ramp_angles: tuple[float, ...],
        width: float,
        cowl_h: float,
        lip_bluntness: float = DEFAULT_LIP_BLUNTNESS,
        gamma: float = GAMMA,
    ) -> Ramp2D:
        """Ramps whose oblique shocks all focus on the cowl lip at ``mach``."""
        lip = np.array([0.0, cowl_h])
        m = mach
        phi = 0.0
        apex_x = 0.0
        corners: list[float] = []
        prev = np.zeros(2)
        for i, d in enumerate(ramp_angles):
            beta = oblique_shock_beta(m, d, True, gamma)
            a = phi + beta
            if i == 0:
                prev = np.array([-cowl_h / math.tan(a), 0.0])
                apex_x = float(prev[0])
            else:
                # corner = intersection of previous ramp line with line from lip at angle a
                mat = np.array([[math.cos(phi), math.cos(a)], [math.sin(phi), math.sin(a)]])
                s, _t = np.linalg.solve(mat, lip - prev)
                prev = prev + s * np.array([math.cos(phi), math.sin(phi)])
                corners.append(float(prev[0]))
            m = oblique_shock_post_mach(m, d, beta, gamma)
            phi += d
        return cls(tuple(ramp_angles), width, apex_x, cowl_h, tuple(corners), lip_bluntness)


InletGeometry = Pitot | AxiSpike | Ramp2D
