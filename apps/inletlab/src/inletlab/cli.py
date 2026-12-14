"""Command line: ``inletlab analyze|map|schedule|export|couple CONFIG [...]``.

analyze   per-Mach recovery/MFR/mode and a thrust-loss breakdown (markdown)
map       Mach sweep table, optional PNG (recovery/MFR and geometry + shock)
schedule  optimised variable-geometry schedule and fixed-vs-variable table, optional PNG
export    spike/cowl profile CSV and revolved ASCII STL
Mach 0 is solved at M 0.05 (shock relations need M > 0); the static ram term is then 0.05 V.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sonicrc.core.atmosphere import FlightCondition
from sonicrc.propulsion.data import resolve_engine

from inletlab import export
from inletlab.config import Config, load_config
from inletlab.geometry import AxiSpike
from inletlab.matching import demand
from inletlab.shocks import shock_on_lip_mach
from inletlab.variable import M_STATIC, MACH_GRID, evaluate, optimise_schedule


@dataclass(frozen=True)
class Breakdown:
    """Thrust-loss budget at one Mach [N]; the closed-door baseline plus the door effect."""

    mach: float
    recovery: float
    mfr: float
    mode: str
    mass_flow: float
    geo_mfr: float  # external (geometric) capture ratio before engine matching
    uninstalled: float  # net thrust at recovery 1 (ram term at the solved Mach)
    recovery_loss: float
    additive: float
    spillage: float
    cowl: float
    door_effect: float
    installed: float

    @property
    def residual(self) -> float:
        """uninstalled - recovery loss - spillage - cowl + door effect - installed (~0)."""
        return (self.uninstalled - self.recovery_loss - self.spillage - self.cowl
                + self.door_effect - self.installed)


def breakdown(cfg: Config, mach: float, altitude: float | None = None) -> Breakdown:
    """Evaluate the configured inlet at ``mach`` (doors open when M <= door_max_mach)."""
    spec = resolve_engine(cfg.engine)[0]
    alt = cfg.altitude_m if altitude is None else altitude
    cond = FlightCondition(max(mach, M_STATIC), alt)
    closed = evaluate(cfg.inlet, spec, cond, throat_ratio=cfg.throat_ratio,
                      diffuser_area_ratio=cfg.diffuser_area_ratio).installed
    opened = evaluate(cfg.inlet, spec, cond, throat_ratio=cfg.throat_ratio,
                      diffuser_area_ratio=cfg.diffuser_area_ratio,
                      door_area=cfg.door_area, door_max_mach=cfg.door_max_mach)
    op = opened.installed.point
    uninst = demand(spec, cond, 1.0).thrust_N
    d = closed.drag
    return Breakdown(
        mach=mach, recovery=op.recovery, mfr=op.mfr, mode=op.mode, mass_flow=op.mass_flow,
        geo_mfr=opened.external.mfr,
        uninstalled=uninst,
        recovery_loss=uninst - closed.net_thrust_N,
        additive=d.additive_N,
        spillage=d.spillage_N,
        cowl=d.cowl_friction_N + d.cowl_pressure_N,
        door_effect=opened.installed.installed_N - closed.installed_N,
        installed=opened.installed.installed_N,
    )


def md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """GitHub-style markdown table."""
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---:" if i else "---" for i in range(len(headers))) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _label(mach: float) -> str:
    return f"{mach:.2f}" if mach > 0.0 else f"0.00 (solved at {M_STATIC:.2f})"


def _analyze_text(cfg: Config, machs: Sequence[float], alt: float) -> str:
    out = [f"## analyze: {cfg.name} ({cfg.engine}, alt {alt:.0f} m)"]
    for m in machs:
        b = breakdown(cfg, m, alt)
        out.append(f"\n### M {_label(m)}\n")
        out.append(md_table(
            ["quantity", "value"],
            [["recovery [-]", f"{b.recovery:.3f}"], ["MFR, matched [-]", f"{b.mfr:.3f}"],
             ["MFR, geometric (external) [-]", f"{b.geo_mfr:.3f}"], ["mode", b.mode],
             ["air flow [kg/s]", f"{b.mass_flow:.3f}"]],
        ))
        out.append("\n**THRUST LOSS BREAKDOWN** (N, closed-door baseline + door effect)\n")
        out.append(md_table(
            ["term", "N"],
            [["Uninstalled net thrust (recovery 1)", f"{b.uninstalled + 0.0:.1f}"],
             ["Loss from recovery", f"{-b.recovery_loss + 0.0:+.1f}"],
             ["Additive drag (pre-entry, info)", f"{b.additive + 0.0:.1f}"],
             ["Spillage drag (additive - lip suction)", f"{-b.spillage + 0.0:+.1f}"],
             ["Cowl drag (airframe carries it)", f"{-b.cowl + 0.0:+.1f}"],
             ["Door effect (doors open vs closed)", f"{b.door_effect + 0.0:+.1f}"],
             ["**Installed thrust**", f"**{b.installed:.1f}**"]],
        ))
        out.append(f"\nresidual check: {b.residual:+.2e} N")
    return "\n".join(out)


def cmd_analyze(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    machs = [args.mach] if args.mach is not None else list(MACH_GRID)
    alt = args.alt if args.alt is not None else cfg.altitude_m
    print(_analyze_text(cfg, machs, alt))
    return 0


def cmd_map(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    machs = list(MACH_GRID)
    rows = [breakdown(cfg, m) for m in machs]
    print(f"## map: {cfg.name} ({cfg.engine}, alt {cfg.altitude_m:.0f} m)\n")
    print(md_table(
        ["M", "recovery", "MFR", "mode", "air flow [kg/s]", "installed [N]"],
        [[f"{b.mach:.2f}", f"{b.recovery:.3f}", f"{b.mfr:.3f}", b.mode,
          f"{b.mass_flow:.3f}", f"{b.installed:.1f}"] for b in rows],
    ))
    if args.png:
        from inletlab import plots

        png = Path(args.png)
        plots.plot_map([b.mach for b in rows], [b.recovery for b in rows],
                       [b.mfr for b in rows], png, title=cfg.name)
        geo = png.with_name(png.stem + "_geometry.png")
        plots.plot_geometry(cfg.inlet, _design_mach(cfg), geo)
        print(f"\nwrote {png} and {geo}")
    return 0


def _design_mach(cfg: Config) -> float:
    """Shock-on-lip Mach for a spike (for the geometry figure), else 1.3."""
    inlet = cfg.inlet
    if isinstance(inlet, AxiSpike):
        m = shock_on_lip_mach(inlet)
        if math.isfinite(m):
            return m
    return 1.3


def cmd_schedule(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    sched = optimise_schedule(
        cfg.variable, cfg.engine, cfg.altitude_m,
        throat_ratio=cfg.throat_ratio, diffuser_area_ratio=cfg.diffuser_area_ratio,
    )
    print(f"## schedule: {cfg.name} ({cfg.engine}, alt {cfg.altitude_m:.0f} m)\n")
    print("```")
    print(sched.table())
    print("```\n")
    print(md_table(["actuator", "stroke"],
                   [[k, f"{v:.4g}"] for k, v in sched.stroke.items()]))
    if args.png:
        from inletlab import plots

        plots.plot_thrust(sched, args.png)
        print(f"\nwrote {args.png}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    if not args.csv and not args.stl:
        print("export: give --csv and/or --stl", file=sys.stderr)
        return 2
    cfg = load_config(args.config)
    if args.csv:
        n = export.write_csv(cfg.inlet, args.csv)
        print(f"wrote {args.csv} ({n} rows)")
    if args.stl:
        n = export.write_stl(cfg.inlet, args.stl, name=cfg.name.replace(" ", "_"))
        print(f"wrote {args.stl} ({n} facets)")
    return 0


def cmd_couple(args: argparse.Namespace) -> int:
    """Write the installed-thrust table (Mach x altitude) for sonicrc's thrust_table."""
    import numpy as np
    from sonicrc.propulsion.table import ThrustTable, dump_thrust_table

    cfg = load_config(args.config)
    spec = resolve_engine(cfg.engine)[0]
    alts = [float(a) for a in args.alts.split(",")] if args.alts else [cfg.altitude_m]
    machs = list(MACH_GRID)
    shape = (len(alts), len(machs))
    thrust, rec, ff = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    for i, alt in enumerate(alts):
        for j, m in enumerate(machs):
            cond = FlightCondition(max(m, M_STATIC), alt)
            inst = evaluate(cfg.inlet, spec, cond, throat_ratio=cfg.throat_ratio,
                            diffuser_area_ratio=cfg.diffuser_area_ratio, door_area=cfg.door_area,
                            door_max_mach=cfg.door_max_mach, cowl_drag_in_airframe=True).installed
            thrust[i, j], rec[i, j] = inst.installed_N, inst.point.recovery
            ff[i, j] = inst.point.engine.fuel_flow
    table = ThrustTable(np.array(machs), np.array(alts), thrust, rec, ff, cfg.name,
                        cowl_drag_in_airframe=True, spillage_in_thrust=True)
    Path(args.out).write_text(dump_thrust_table(table), encoding="utf-8")
    print(f"wrote {args.out} ({len(alts)} alts x {len(machs)} Mach)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="inletlab", description="Supersonic inlet design tool.")
    sub = ap.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="per-Mach recovery, MFR, mode and thrust-loss breakdown")
    a.add_argument("config")
    a.add_argument("--mach", type=float, help="single Mach (default: the standard grid)")
    a.add_argument("--alt", type=float, help="altitude [m] (default: config)")
    a.set_defaults(func=cmd_analyze)

    m = sub.add_parser("map", help="Mach sweep table, optional PNG")
    m.add_argument("config")
    m.add_argument("--png", help="write recovery/MFR PNG here (+ *_geometry.png)")
    m.set_defaults(func=cmd_map)

    s = sub.add_parser("schedule", help="optimised variable-geometry schedule")
    s.add_argument("config")
    s.add_argument("--png", help="write fixed-vs-variable thrust PNG here")
    s.set_defaults(func=cmd_schedule)

    e = sub.add_parser("export", help="profile CSV and revolved ASCII STL")
    e.add_argument("config")
    e.add_argument("--csv", help="profile CSV path")
    e.add_argument("--stl", help="ASCII STL path")
    e.set_defaults(func=cmd_export)

    c = sub.add_parser("couple", help="write installed-thrust table for sonicrc")
    c.add_argument("config")
    c.add_argument("--out", required=True, help="output thrust TOML")
    c.add_argument("--alts", help="comma-separated altitudes [m] (default: config altitude)")
    c.set_defaults(func=cmd_couple)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: parse ``argv`` (default sys.argv) and run the subcommand; returns exit code."""
    args = build_parser().parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
