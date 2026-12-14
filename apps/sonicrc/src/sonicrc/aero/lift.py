"""Lift-curve slope and induced drag from DATCOM/Helmbold and linear supersonic theory.

Units: slopes per radian, referenced to the planform area of the wing in question; lengths m.

* Subsonic (M <= 0.85): DATCOM / Raymer Eq. 12.6 (Helmbold-type for low AR)
  CLa = 2 pi AR / (2 + sqrt(4 + AR^2 (beta^2 + tan^2 L_half)))   (kappa = 1).
* Supersonic, subsonic leading edge (m = beta cot L_LE < 1): Jones/Lomax slender-to-linear
  result CLa = pi AR / (2 E(k)), k^2 = 1 - m^2 (exact for deltas; pi AR/2 at M = 1).
* Supersonic leading edge (m >= 1): Ackeret 4/beta.
* 0.85 < M < 1: smoothstep blend between DATCOM(M) and the M = 1 slender value (the two
  theories disagree by ~20 % at M = 1 for swept low-AR wings).
Planform area counts the part inside the body, so no wing-body carry-over factor is applied
(slender-body: wing + body lift ~ full-planform wing lift).

Induced drag: CD_i = K(M) CL^2 with K = s/(pi AR e) + (1 - s)/CLa, where s is the fraction of
leading-edge suction recovered (S_SUB = 0.9 subsonic, fading to 0 as the LE becomes sonic,
M cos L_LE = 1). Oswald e from Raymer Eq. 12.49/12.50. Polhamus vortex lift is optional.
"""

from __future__ import annotations

import math

from scipy.special import ellipe

from sonicrc.geometry.wing import Wing

M_BLEND_LO: float = 0.85
S_SUB: float = 0.9  # LE-suction efficiency, subsonic


def _smoothstep(x: float) -> float:
    t = min(max(x, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def aspect_ratio(wing: Wing) -> float:
    """Geometric aspect ratio b^2/S [-]; vertical surfaces use the image (doubled) span."""
    s = wing.planform_area()
    if wing.vertical:
        return 2.0 * wing.semi_span**2 / s
    b = 2.0 * (wing.semi_span + wing.y_root)
    return b * b / s


def sweep_at_chord_fraction_deg(wing: Wing, x_frac: float) -> float:
    """Sweep [deg] of the constant-x/c line at chord fraction ``x_frac``."""
    tan_x = (
        math.tan(math.radians(wing.le_sweep_deg))
        - x_frac * (wing.root_chord - wing.tip_chord) / wing.semi_span
    )
    return math.degrees(math.atan(tan_x))


def cl_alpha_datcom(wing: Wing, mach: float) -> float:
    """Subsonic lift-curve slope [1/rad] (DATCOM/Raymer 12.6), M < 1."""
    ar = aspect_ratio(wing)
    beta2 = 1.0 - mach**2
    tan_h = math.tan(math.radians(sweep_at_chord_fraction_deg(wing, 0.5)))
    return 2.0 * math.pi * ar / (2.0 + math.sqrt(4.0 + ar**2 * (beta2 + tan_h**2)))


def cl_alpha_supersonic(wing: Wing, mach: float) -> float:
    """Linear supersonic lift-curve slope [1/rad], M >= 1 (Jones / Ackeret)."""
    ar = aspect_ratio(wing)
    beta = math.sqrt(max(mach**2 - 1.0, 0.0))
    tan_le = math.tan(math.radians(wing.le_sweep_deg))
    m = beta / tan_le if tan_le > 1e-9 else math.inf
    if m >= 1.0:
        return 4.0 / beta
    return float(math.pi * ar / (2.0 * ellipe(1.0 - m * m)))


def cl_alpha(wing: Wing, mach: float) -> float:
    """Lift-curve slope [1/rad] on the wing planform area, continuous through M = 1."""
    if mach >= 1.0:
        return cl_alpha_supersonic(wing, mach)
    w = _smoothstep((mach - M_BLEND_LO) / (1.0 - M_BLEND_LO))
    return (1.0 - w) * cl_alpha_datcom(wing, mach) + w * cl_alpha_supersonic(wing, 1.0)


def oswald_efficiency(wing: Wing) -> float:
    """Oswald factor e [-] (Raymer Eq. 12.49 straight / 12.50 swept, clipped to 0.3-1)."""
    ar = aspect_ratio(wing)
    lam = wing.le_sweep_deg
    if lam <= 30.0:
        e = 1.78 * (1.0 - 0.045 * ar**0.68) - 0.64
    else:
        e = 4.61 * (1.0 - 0.045 * ar**0.68) * math.cos(math.radians(lam)) ** 0.15 - 3.1
    return min(max(e, 0.3), 1.0)


def suction_fraction(wing: Wing, mach: float) -> float:
    """Recovered leading-edge suction fraction s [-]: S_SUB up to M = 1, 0 at a sonic LE."""
    if mach <= 1.0:
        return S_SUB
    cs = math.cos(math.radians(wing.le_sweep_deg))
    if 1.0 - cs < 1e-6:
        return 0.0
    return S_SUB * min(max((1.0 - mach * cs) / (1.0 - cs), 0.0), 1.0)


def induced_drag_factor(wing: Wing, mach: float) -> float:
    """Induced-drag factor K [-] in CD_i = K CL^2 (both on the wing planform area)."""
    s = suction_fraction(wing, mach)
    k_full = 1.0 / (math.pi * aspect_ratio(wing) * oswald_efficiency(wing))
    return s * k_full + (1.0 - s) / cl_alpha(wing, mach)


def vortex_lift_cl(alpha_rad: float, kp: float, kv: float = math.pi) -> float:
    """Polhamus leading-edge-suction-analogy CL [-]: Kp sin(a) cos^2(a) + Kv sin^2(a) cos(a).

    ``kp`` is the potential-flow slope [1/rad]; ``kv`` defaults to pi (slender sharp-edged delta).
    """
    s, c = math.sin(alpha_rad), math.cos(alpha_rad)
    return kp * s * c * c + kv * s * s * c
