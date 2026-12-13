"""Longitudinal static stability: aerodynamic centre, neutral point, static margin.

Units: x in m aft of the nose tip, margins as fraction/percent of the reference MAC.

Wing AC: 25 % MAC (subsonic) -> planform-area centroid (slender/supersonic linear theory; for
a delta this is 2/3 root chord = 50 % MAC), blended with a smoothstep over 0.8 <= M <= 1.2.
Neutral point (moment about the nose, nose-up positive, d/dalpha = 0):
    x_np = (sum_i a_i x_ac,i - 2 Vol (k2-k1)) / sum_i a_i,   a_i = CLa_i S_i  [m^2/rad]
where the Munk body term 2 (k2-k1) q Vol alpha (k2-k1 ~ 1, slender body) is a destabilising couple
that moves the NP forward. Downwash, inlet normal force and wing-body interference are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sonicrc.aero.lift import cl_alpha
from sonicrc.geometry.aircraft import Aircraft
from sonicrc.geometry.wing import Wing
from sonicrc.mass.model import MassModel

M_AC_LO: float = 0.8
M_AC_HI: float = 1.2
MUNK_K: float = 1.0  # apparent-mass factor k2 - k1 for slender bodies


@dataclass(frozen=True)
class StabilityResult:
    """Longitudinal stability at one Mach number."""

    mach: float
    x_np: float  # neutral point [m]
    x_cg: float  # centre of gravity [m]
    static_margin_pct: float  # (x_np - x_cg)/MAC * 100; positive = stable


def planform_centroid_x(wing: Wing) -> float:
    """x of the planform-area centroid [m] (trapezoid, linear chord/LE variation)."""
    s = np.linspace(0.0, wing.semi_span, 401)
    c = wing.root_chord + (wing.tip_chord - wing.root_chord) * s / wing.semi_span
    x_mid = wing.x_le(s if wing.vertical else s + wing.y_root) + 0.5 * c
    return float(np.trapezoid(x_mid * c, s) / np.trapezoid(c, s))


def wing_ac_x(wing: Wing, mach: float) -> float:
    """Aerodynamic-centre x of one wing [m] versus Mach (subsonic 25 % MAC -> centroid)."""
    sub = wing.x_mac_le() + 0.25 * wing.mac()
    t = min(max((mach - M_AC_LO) / (M_AC_HI - M_AC_LO), 0.0), 1.0)
    w = t * t * (3.0 - 2.0 * t)
    return (1.0 - w) * sub + w * planform_centroid_x(wing)


def lift_curve_slope(aircraft: Aircraft, mach: float) -> float:
    """Aircraft CLa [1/rad] on ``ref_area`` from the non-vertical surfaces."""
    return (
        sum(cl_alpha(w, mach) * w.planform_area() for w in aircraft.wings if not w.vertical)
        / aircraft.ref_area
    )


def neutral_point_x(aircraft: Aircraft, mach: float) -> float:
    """Neutral point x [m] including the Munk body contribution."""
    a = [
        (cl_alpha(w, mach) * w.planform_area(), wing_ac_x(w, mach))
        for w in aircraft.wings
        if not w.vertical
    ]
    total = sum(ai for ai, _ in a)
    if total <= 0.0:
        raise ValueError("aircraft has no lifting surface")
    moment = sum(ai * x for ai, x in a) - 2.0 * MUNK_K * aircraft.body.volume()
    return float(moment / total)


def static_margin(aircraft: Aircraft, mach: float, mass: MassModel | float) -> StabilityResult:
    """Static margin at ``mach`` for a ``MassModel`` (its CG) or a CG x [m]."""
    x_cg = float(mass.cg()[0]) if isinstance(mass, MassModel) else float(mass)
    x_np = neutral_point_x(aircraft, mach)
    return StabilityResult(mach, x_np, x_cg, (x_np - x_cg) / aircraft.ref_length * 100.0)
