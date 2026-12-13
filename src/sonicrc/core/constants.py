"""Physical constants (SI units unless the name says otherwise)."""

from typing import Final

# Perfect-gas properties of dry air.
GAMMA: Final[float] = 1.4  # ratio of specific heats [-]
R_AIR: Final[float] = 287.05287  # specific gas constant [J/(kg K)]
CP_AIR: Final[float] = GAMMA * R_AIR / (GAMMA - 1.0)  # [J/(kg K)], ~1004.7

G0: Final[float] = 9.80665  # standard gravity [m/s^2]

# Project-wide design limit.
MASS_LIMIT_KG: Final[float] = 25.0  # maximum take-off weight [kg]

# Sutherland viscosity law for air: mu = MU_REF (T/T_REF)^1.5 (T_REF + S)/(T + S).
MU_REF: Final[float] = 1.716e-5  # dynamic viscosity at T_REF [Pa s]
T_REF_SUTHERLAND: Final[float] = 273.15  # [K]
S_SUTHERLAND: Final[float] = 110.4  # Sutherland temperature [K]

# International Standard Atmosphere (ISA 1976) sea-level reference state.
T0: Final[float] = 288.15  # [K]
P0: Final[float] = 101325.0  # [Pa]
RHO0: Final[float] = P0 / (R_AIR * T0)  # [kg/m^3], ~1.225
