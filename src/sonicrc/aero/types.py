"""Shared aerodynamic result types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DragBreakdown:
    """Drag by component in newtons at dynamic pressure ``q`` [Pa]."""

    components: dict[str, float]  # component name -> drag [N]
    q: float  # dynamic pressure [Pa]

    @property
    def total_N(self) -> float:
        """Sum of all component drags [N]."""
        return float(sum(self.components.values()))

    @property
    def d_over_q(self) -> float:
        """Drag area D/q [m^2]; requires q > 0."""
        if self.q <= 0.0:
            raise ValueError("d_over_q requires q > 0")
        return self.total_N / self.q

    def to_cd(self, ref_area: float) -> float:
        """Drag coefficient C_D [-] referenced to ``ref_area`` [m^2]; requires q > 0."""
        if ref_area <= 0.0:
            raise ValueError("ref_area must be positive")
        return self.d_over_q / ref_area
