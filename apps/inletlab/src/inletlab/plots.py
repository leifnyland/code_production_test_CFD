"""Matplotlib figures for the CLI: recovery/MFR vs Mach, geometry + shock, installed thrust.

matplotlib is an optional dependency and is imported lazily. Figures use the Agg canvas directly
(no pyplot, no global backend state) and are written straight to PNG.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from inletlab import shocks
from inletlab.export import profile
from inletlab.geometry import AxiSpike, InletGeometry, Pitot, Ramp2D
from inletlab.variable import Schedule


def _figure(nrows: int = 1, width: float = 7.0, height: float = 4.5) -> tuple[Any, list[Any]]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.subplots(nrows, 1, sharex=nrows > 1, squeeze=False)
    return fig, [row[0] for row in grid]


def plot_map(
    machs: Sequence[float], recovery: Sequence[float], mfr: Sequence[float], path: str | Path,
    title: str = "",
) -> None:
    """Recovery (top) and mass-flow ratio (bottom) vs Mach, PNG at ``path``."""
    fig, (ax1, ax2) = _figure(2, 7.0, 6.0)
    ax1.plot(machs, recovery, "o-", color="#1f77b4")
    ax1.set_ylabel("total-pressure recovery [-]")
    ax1.set_ylim(0.0, 1.02)
    ax1.grid(alpha=0.3)
    ax1.set_title(title)
    ax2.plot(machs, mfr, "s-", color="#d62728")
    ax2.axhline(1.0, color="k", lw=0.8, ls="--")
    ax2.set_ylabel("mass-flow ratio A0/A_c [-]")
    ax2.set_xlabel("flight Mach [-]")
    ax2.grid(alpha=0.3)
    fig.savefig(str(path), dpi=150)


def plot_geometry(inlet: InletGeometry, mach: float, path: str | Path) -> None:
    """Spike/centrebody and cowl profile with the external shock at ``mach`` drawn to the lip."""
    fig, [ax] = _figure(1, 7.0, 4.0)
    prof = profile(inlet)
    if prof.centrebody:
        cx, cr = zip(*prof.centrebody, strict=True)
        ax.plot(cx, cr, "k-", lw=2, label="spike / centrebody")
        ax.plot(cx, [-r for r in cr], "k-", lw=2)
    lx, lr = zip(*prof.cowl, strict=True)
    ax.plot(lx, lr, "k-", lw=2, label="cowl")
    ax.plot(lx, [-r for r in lr], "k-", lw=2)
    r_lip = inlet.cowl_lip_r if isinstance(inlet, AxiSpike) else (
        inlet.lip_radius if isinstance(inlet, Pitot) else 0.0)
    if isinstance(inlet, AxiSpike):
        ext = shocks.analyze(inlet, mach)
        beta = ext.shocks[0].beta if ext.shocks and ext.shocks[0].kind == "conical" else math.nan
        if math.isfinite(beta):
            # cone shock ray from the tip at angle beta, drawn to the cowl-lip plane and beyond
            length = -inlet.tip_x / math.cos(beta) * 1.2
            ax.plot([inlet.tip_x, inlet.tip_x + length * math.cos(beta)],
                    [0.0, length * math.sin(beta)], "r--", lw=1.2,
                    label=f"cone shock (M {mach:.2f}, beta {math.degrees(beta):.1f} deg)")
        ax.plot([0.0], [r_lip], "o", color="#d62728", label="cowl lip")
    elif isinstance(inlet, Pitot):
        ax.plot([0.0, 0.0], [-r_lip, r_lip], "r--", lw=1.2,
                label=f"normal shock at lip (M {mach:.2f})")
    elif isinstance(inlet, Ramp2D):
        raise ValueError("geometry plot supports axisymmetric inlets only")
    ax.axvline(0.0, color="0.6", lw=0.8)
    ax.set_xlabel("x aft from cowl lip [m]")
    ax.set_ylabel("r [m]")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.savefig(str(path), dpi=150)


def plot_thrust(schedule: Schedule, path: str | Path) -> None:
    """Installed thrust vs Mach, fixed (base) vs variable (scheduled), PNG at ``path``."""
    fig, (ax1, ax2) = _figure(2, 7.0, 6.0)
    machs = [p.mach for p in schedule.points]
    ax1.plot(machs, [p.fixed_N for p in schedule.points], "o--", color="0.4", label="fixed")
    ax1.plot(machs, [p.variable_N for p in schedule.points], "s-", color="#2ca02c",
             label="variable (scheduled)")
    ax1.set_ylabel("installed thrust [N]")
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(alpha=0.3)
    ax2.bar(machs, [p.gain_N for p in schedule.points], width=0.06, color="#2ca02c")
    ax2.set_ylabel("gain variable - fixed [N]")
    ax2.set_xlabel("flight Mach [-]")
    ax2.grid(alpha=0.3)
    fig.savefig(str(path), dpi=150)
