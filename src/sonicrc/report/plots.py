"""Optional matplotlib plots (imported lazily; everything degrades to no-op without it)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from sonicrc.geometry.aircraft import Aircraft
from sonicrc.mission.performance import AeroCache, thrust_drag_curve


def matplotlib_available() -> bool:
    """True if matplotlib can be imported."""
    return importlib.util.find_spec("matplotlib") is not None


def plot_thrust_drag(
    aircraft: Aircraft, altitude_m: float, cache: AeroCache, path: str | Path
) -> Path:
    """Thrust and drag bands [N] versus Mach, saved to ``path`` (png)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    machs = np.arange(0.4, 1.31, 0.05)
    c = thrust_drag_curve(aircraft, altitude_m, machs, cache=cache)
    fig, ax = plt.subplots(figsize=(7, 4))
    drags = np.array(list(c.drag.values()))
    ax.fill_between(machs, drags.min(axis=0), drags.max(axis=0), alpha=0.3, label="drag band")
    ax.fill_between(
        machs, c.thrust["pessimistic"], c.thrust["cycle"], alpha=0.3, label="thrust band"
    )
    ax.set_xlabel("Mach")
    ax.set_ylabel("force [N]")
    ax.set_title(f"{aircraft.name}: thrust vs drag, h={altitude_m:.0f} m")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)


def plot_area_curve(x: np.ndarray, s: np.ndarray, mach: float, path: str | Path) -> Path:
    """Mach-plane cut area S(x) [m^2] versus plane offset [m], saved to ``path`` (png)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, s)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("cut area [m^2]")
    ax.set_title(f"Mach-plane area distribution, M={mach:.2f}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)
