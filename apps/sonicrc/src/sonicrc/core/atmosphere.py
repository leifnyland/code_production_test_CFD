"""ISA 1976 standard atmosphere (0-20 km geopotential altitude) and flight condition state."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from sonicrc.core.constants import (
    G0,
    GAMMA,
    MU_REF,
    P0,
    R_AIR,
    S_SUTHERLAND,
    T0,
    T_REF_SUTHERLAND,
)

FloatArr = NDArray[np.float64]

H_TROPOPAUSE: float = 11000.0  # [m]
H_MAX: float = 20000.0  # [m]
LAPSE_RATE: float = 0.0065  # troposphere lapse rate [K/m]
T_TROPOPAUSE: float = T0 - LAPSE_RATE * H_TROPOPAUSE  # 216.65 K
P_TROPOPAUSE: float = P0 * (T_TROPOPAUSE / T0) ** (G0 / (R_AIR * LAPSE_RATE))  # ~22632 Pa


@dataclass(frozen=True)
class Atmosphere:
    """Air state at one or more altitudes. SI units: K, Pa, kg/m^3, m/s, Pa s, m^2/s."""

    T: float | FloatArr  # static temperature [K]
    p: float | FloatArr  # static pressure [Pa]
    rho: float | FloatArr  # density [kg/m^3]
    a: float | FloatArr  # speed of sound [m/s]
    mu: float | FloatArr  # dynamic viscosity [Pa s]
    nu: float | FloatArr  # kinematic viscosity [m^2/s]


def _scalar_or_array(x: FloatArr, was_scalar: bool) -> float | FloatArr:
    return float(x) if was_scalar else x


def isa(h_m: float | FloatArr) -> Atmosphere:
    """ISA 1976 state at geopotential altitude h_m [m], valid 0-20 km; vectorised."""
    h = np.asarray(h_m, dtype=np.float64)
    if np.any(h < 0.0) or np.any(h > H_MAX):
        raise ValueError("ISA model is valid for 0 <= h <= 20000 m")

    trop = h <= H_TROPOPAUSE
    T = np.where(trop, T0 - LAPSE_RATE * h, T_TROPOPAUSE)
    p_trop = P0 * (T / T0) ** (G0 / (R_AIR * LAPSE_RATE))
    p_iso = P_TROPOPAUSE * np.exp(-G0 * (h - H_TROPOPAUSE) / (R_AIR * T_TROPOPAUSE))
    p = np.where(trop, p_trop, p_iso)

    rho = p / (R_AIR * T)
    a = np.sqrt(GAMMA * R_AIR * T)
    mu = (
        MU_REF
        * (T / T_REF_SUTHERLAND) ** 1.5
        * (T_REF_SUTHERLAND + S_SUTHERLAND)
        / (T + S_SUTHERLAND)
    )
    nu = mu / rho

    was_scalar = h.ndim == 0
    return Atmosphere(
        T=_scalar_or_array(T, was_scalar),
        p=_scalar_or_array(p, was_scalar),
        rho=_scalar_or_array(rho, was_scalar),
        a=_scalar_or_array(a, was_scalar),
        mu=_scalar_or_array(mu, was_scalar),
        nu=_scalar_or_array(nu, was_scalar),
    )


@dataclass(frozen=True)
class FlightCondition:
    """Free-stream Mach number at a geopotential altitude in the ISA 0-20 km range."""

    mach: float  # free-stream Mach number [-]
    altitude_m: float  # geopotential altitude [m]

    def __post_init__(self) -> None:
        if self.mach < 0.0:
            raise ValueError("mach must be non-negative")
        if not 0.0 <= self.altitude_m <= H_MAX:
            raise ValueError("altitude_m must lie in [0, 20000] m")

    @cached_property
    def atm(self) -> Atmosphere:
        """ISA atmosphere at the flight altitude."""
        return isa(self.altitude_m)

    @cached_property
    def V(self) -> float:
        """True airspeed [m/s]."""
        return self.mach * float(self.atm.a)

    @cached_property
    def q(self) -> float:
        """Dynamic pressure 0.5 rho V^2 [Pa]."""
        return 0.5 * float(self.atm.rho) * self.V**2

    @cached_property
    def reynolds_per_m(self) -> float:
        """Unit Reynolds number rho V / mu [1/m]."""
        return float(self.atm.rho) * self.V / float(self.atm.mu)

    @cached_property
    def T0(self) -> float:
        """Isentropic total (stagnation) temperature [K]."""
        return float(self.atm.T) * (1.0 + 0.5 * (GAMMA - 1.0) * self.mach**2)

    @cached_property
    def p0(self) -> float:
        """Isentropic total (stagnation) pressure [Pa]; not the pitot (normal-shock) value."""
        factor = 1.0 + 0.5 * (GAMMA - 1.0) * self.mach**2
        return float(self.atm.p) * factor ** (GAMMA / (GAMMA - 1.0))
