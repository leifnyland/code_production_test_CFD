"""Optional matplotlib plots (imported lazily; everything degrades to no-op without it)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from sonicrc.cfd.axisym import AxisymResult
from sonicrc.core.constants import GAMMA
from sonicrc.geometry.aircraft import Aircraft
from sonicrc.geometry.wing import Wing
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


def _planform_outline(w: Wing) -> tuple[np.ndarray, np.ndarray]:
    """Planform outline: (x [m], span coordinate [m] from the root), LE then TE back to root."""
    h = np.linspace(0.0, w.semi_span, 40)
    y = h if w.vertical else w.y_root + h
    xs = np.concatenate([w.x_le(y), w.x_te(y)[::-1]])
    hs = np.concatenate([h, h[::-1]])
    return xs, hs


def plot_layout(
    aircraft: Aircraft,
    path: str | Path,
    cg_x: float | None = None,
    np_x: float | None = None,
) -> Path:
    """Top and side layout views [m], x aft from nose; CG/NP vertical lines [m]; saved as png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    body = aircraft.body
    x = np.linspace(0.0, body.length, 400)
    r = np.asarray(body.radius(x), dtype=float)
    fig, (top, side) = plt.subplots(2, 1, figsize=(9, 8))
    top.fill_between(x, -r, r, color="0.85", edgecolor="0.3", label="body")
    side.fill_between(x, -r, r, color="0.85", edgecolor="0.3", label="body")
    for i, w in enumerate(aircraft.wings):
        color = f"C{i + 1}"
        xs, hs = _planform_outline(w)
        if w.vertical:
            # top view: fin is edge-on, drawn as its x-extent on the centreline
            top.plot(xs, np.zeros_like(xs), color=color, lw=2, label=w.name)
            side.fill(xs, w.z + hs, color=color, alpha=0.6, label=w.name)
        else:
            top.fill(xs, w.y_root + hs, color=color, alpha=0.6, label=w.name)
            top.fill(xs, -(w.y_root + hs), color=color, alpha=0.6)
            # side view: horizontal surface is edge-on, drawn as its x-extent at height z
            side.plot(xs, np.full_like(xs, w.z), color=color, lw=2, label=w.name)
    for ax in (top, side):
        if cg_x is not None:
            ax.axvline(cg_x, color="k", ls="--", label=f"CG x={cg_x:.3f} m")
        if np_x is not None:
            ax.axvline(np_x, color="r", ls=":", label=f"NP x={np_x:.3f} m")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    top.set_title(f"{aircraft.name}: top view")
    top.set_ylabel("y [m]")
    side.set_title(f"{aircraft.name}: side view")
    side.set_xlabel("x aft from nose [m]")
    side.set_ylabel("z [m]")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)


def plot_drag_breakdown(components: dict[str, float], path: str | Path, title: str = "") -> Path:
    """Horizontal drag-component bars [N], largest on top, total [N] in title; saved as png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = sorted(components.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    total = float(sum(vals))
    fig, ax = plt.subplots(figsize=(7, max(3.0, 0.5 * len(items) + 1.5)))
    ax.barh(names, vals, color="C0")
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.2f} N", va="center")
    ax.set_xlabel("drag [N]")
    head = title or "Drag breakdown"
    ax.set_title(f"{head}: total {total:.2f} N")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)


def plot_area_compare(
    curves: dict[str, tuple[np.ndarray, np.ndarray]], path: str | Path, mach: float
) -> Path:
    """Several labelled S(x) cut-area curves [m^2] vs x [m] on one axis; saved as png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for label, (x, s) in curves.items():
        ax.plot(x, s, label=label)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("cut area S(x) [m^2]")
    ax.set_title(f"Mach-plane area distribution, M={mach:.2f}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)


def plot_cfd_field(result: AxisymResult, path: str | Path) -> Path:
    """Mach-number field of an axisymmetric Euler solution over (x, r) [m]; saved as png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = result.grid
    rho = result.u[0]
    vx = result.u[1] / rho
    vr = result.u[2] / rho
    p = (GAMMA - 1.0) * (result.u[3] - 0.5 * rho * (vx * vx + vr * vr))
    mach = np.sqrt(vx * vx + vr * vr) / np.sqrt(GAMMA * p / rho)
    fig, ax = plt.subplots(figsize=(9, 4))
    mesh = ax.pcolormesh(g.x, g.r, mach, shading="flat", cmap="viridis")
    ax.fill_between(g.x[:, 0], 0.0, g.r[:, 0], color="0.3", label="body surface")
    fig.colorbar(mesh, ax=ax, label="Mach number [-]")
    ax.set_xlabel("x aft from nose [m]")
    ax.set_ylabel("r [m]")
    ax.set_title(f"Axisymmetric Euler Mach field, M_inf={result.mach:.2f}")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)
