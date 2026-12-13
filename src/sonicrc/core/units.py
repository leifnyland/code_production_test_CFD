"""Simple unit conversions for I/O boundaries. Each works on floats and numpy arrays."""

import numpy as np
from numpy.typing import NDArray

type FloatOrArray = float | NDArray[np.float64]

_M_PER_FT: float = 0.3048
_M_S_PER_KNOT: float = 1852.0 / 3600.0


def mm_to_m(x_mm: FloatOrArray) -> FloatOrArray:
    """Convert millimetres to metres."""
    return x_mm * 1e-3


def m_to_mm(x_m: FloatOrArray) -> FloatOrArray:
    """Convert metres to millimetres."""
    return x_m * 1e3


def deg_to_rad(x_deg: FloatOrArray) -> FloatOrArray:
    """Convert degrees to radians."""
    return np.deg2rad(x_deg)


def rad_to_deg(x_rad: FloatOrArray) -> FloatOrArray:
    """Convert radians to degrees."""
    return np.rad2deg(x_rad)


def kg_min_to_kg_s(x_kg_min: FloatOrArray) -> FloatOrArray:
    """Convert a mass flow from kg/min to kg/s."""
    return x_kg_min / 60.0


def kg_s_to_kg_min(x_kg_s: FloatOrArray) -> FloatOrArray:
    """Convert a mass flow from kg/s to kg/min."""
    return x_kg_s * 60.0


def knots_to_m_s(x_kt: FloatOrArray) -> FloatOrArray:
    """Convert knots (international nautical miles per hour) to m/s."""
    return x_kt * _M_S_PER_KNOT


def m_s_to_knots(x_m_s: FloatOrArray) -> FloatOrArray:
    """Convert m/s to knots."""
    return x_m_s / _M_S_PER_KNOT


def ft_to_m(x_ft: FloatOrArray) -> FloatOrArray:
    """Convert feet to metres."""
    return x_ft * _M_PER_FT


def m_to_ft(x_m: FloatOrArray) -> FloatOrArray:
    """Convert metres to feet."""
    return x_m / _M_PER_FT
