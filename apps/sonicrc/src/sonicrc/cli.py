"""Command-line entry point: ``sonicrc analyze|area-rule|optimize|engines|mission|export|cfd``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from sonicrc import __version__
from sonicrc.core.atmosphere import FlightCondition
from sonicrc.geometry.aircraft import Aircraft, dump_aircraft, load_aircraft, triangulate
from sonicrc.mass.model import MassModel
from sonicrc.mission.performance import build_aero_cache, thrust_drag_curve, thrust_N
from sonicrc.propulsion.data import ENGINES

EXPORT_FORMATS = ("vsp", "su2", "tri", "stl", "jsbsim")


def _load(path: str, thrust_table: str | None = None) -> Aircraft:
    """Load the aircraft; ``thrust_table`` (TOML path) overrides/attaches the installed table."""
    ac = load_aircraft(path)
    if thrust_table:
        from sonicrc.propulsion.table import load_thrust_table

        ac = replace(ac, thrust_table=load_thrust_table(thrust_table))
    return ac


def cmd_analyze(args: argparse.Namespace) -> int:
    """Headline, drag breakdown, CG/SM, mass and inlet sizing; optional report and plots."""
    from sonicrc.report.markdown import analyze_aircraft, render_markdown

    ac = _load(args.config, args.thrust_table)
    res = analyze_aircraft(ac, args.mach, args.alt)
    text = render_markdown(res)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
        print(f"report written to {args.report}")
    from sonicrc.report import plots

    if args.plots_dir:
        if plots.matplotlib_available():
            out = Path(args.plots_dir)
            out.mkdir(parents=True, exist_ok=True)
            print(
                f"plot: {plots.plot_thrust_drag(ac, args.alt, res.cache, out / 'thrust_drag.png')}"
            )
        else:
            print("matplotlib not installed; skipping plots", file=sys.stderr)
    return 0


def cmd_area_rule(args: argparse.Namespace) -> int:
    """Harris wave drag at ``--mach`` and the mean Mach-plane area curve as CSV."""
    from sonicrc.aero.wave_drag import equivalent_sears_haack, harris_wave_drag

    ac = _load(args.config)
    w = harris_wave_drag(ac, args.mach)
    q = FlightCondition(args.mach, args.alt).q
    floor = equivalent_sears_haack(ac)
    print(
        f"Wave drag M{args.mach:.2f} h={args.alt:.0f} m: {w.d_over_q * q:.1f} N "
        f"(D/q {w.d_over_q:.4f} m^2); Sears-Haack floor {floor.d_over_q * q:.1f} N"
    )
    s_mean = w.S_theta.mean(axis=0)
    if args.csv:
        arr = np.column_stack([w.x, s_mean])
        np.savetxt(args.csv, arr, delimiter=",", header="x_m,S_m2", comments="")
        print(f"area curve written to {args.csv}")
    if args.png:
        from sonicrc.report import plots

        if plots.matplotlib_available():
            plots.plot_area_curve(w.x, s_mean, args.mach, args.png)
            print(f"plot: {args.png}")
        else:
            print("matplotlib not installed; skipping png", file=sys.stderr)
    return 0


def _mach_set(args: argparse.Namespace) -> tuple[list[float], list[float]]:
    """(machs, weights) from ``--machs``/``--weights``; default is the multi-point set."""
    from sonicrc.optimize.area_rule import DEFAULT_MACHS

    if not args.machs:
        return list(DEFAULT_MACHS), list(DEFAULT_MACHS.values())
    machs = [float(v) for v in args.machs.split(",")]
    weights = [float(v) for v in args.weights.split(",")] if args.weights else [1.0] * len(machs)
    if len(weights) != len(machs):
        raise SystemExit("--weights must have one value per --machs entry")
    return machs, weights


def cmd_optimize(args: argparse.Namespace) -> int:
    """Area-rule body optimisation (and optional wing apex sweep); writes the new TOML."""
    from sonicrc.optimize.area_rule import optimize_body
    from sonicrc.optimize.sweep import best_wing_position, wing_position_sweep

    ac = _load(args.config)
    if args.sweep:
        xs = [float(v) for v in args.sweep.split(",")]
        pts = wing_position_sweep(ac, xs, args.mach, args.alt)
        for p in pts:
            print(f"wing apex {p.x_apex:.3f} m: wave drag {p.drag_n:.1f} N")
        best = best_wing_position(pts)
        print(f"best apex {best.x_apex:.3f} m")
        ac = best.aircraft
    machs, weights = _mach_set(args)
    res = optimize_body(ac, args.mach, args.alt, machs=machs, weights=weights)
    print(
        f"Wave drag M{res.mach:.2f}: before {res.drag_before_n:.1f} N, start "
        f"{res.drag_start_n:.1f} N, after {res.drag_after_n:.1f} N "
        f"(Sears-Haack floor {res.sears_haack_n:.1f} N); success={res.success}"
    )
    for m in res.dq_after:
        print(f"  M{m:.2f}: D/q {res.dq_before[m]:.5f} -> {res.dq_after[m]:.5f} m^2")
    Path(args.out).write_text(dump_aircraft(res.aircraft), encoding="utf-8")
    print(f"optimised config written to {args.out}")
    return 0


def cmd_design(args: argparse.Namespace) -> int:
    """Design loop: wing move, body optimisation, CG balance; writes TOML, HTML and markdown."""
    from sonicrc.design.loop import design_point
    from sonicrc.design.report import (
        render_design_html,
        render_design_markdown,
        summary_lines,
        write_plots,
    )

    ac = _load(args.config, args.thrust_table)
    movable = tuple(args.movable.split(","))
    machs, weights = _mach_set(args)
    res = design_point(
        ac,
        wing_apex=args.apex,
        target_sm_mac=args.sm,
        movable=movable,
        mach=args.mach,
        alt=args.alt,
        optimise=not args.no_optimise,
        machs=machs,
        weights=weights,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "design.toml").write_text(dump_aircraft(res.aircraft), encoding="utf-8")
    files = write_plots(res, out / "plots")
    (out / "report.md").write_text(render_design_markdown(res, files) + "\n", encoding="utf-8")
    (out / "report.html").write_text(render_design_html(res, files), encoding="utf-8")
    print("\n".join(summary_lines(res)))
    if ac.thrust_table is not None:
        from sonicrc.mission.performance import max_level_mach_bands

        bands = max_level_mach_bands(
            replace(res.aircraft, thrust_table=ac.thrust_table), args.alt
        )
        for (mod, band), m in bands.items():
            if mod == "installed":
                print(f"max level Mach [installed/{band}]: {'none' if m is None else f'{m:.2f}'}")
    print(f"design written to {out} (design.toml, report.html, report.md)")
    return 0


def _floats(text: str | None) -> list[float] | None:
    return None if not text else [float(v) for v in text.split(",")]


def cmd_frontier(args: argparse.Namespace) -> int:
    """Minimum-drag airframe per engine/altitude and the thrust or drag change needed for M1."""
    from sonicrc.design.frontier import format_frontier, thrust_frontier

    engines = args.engines.split(",") if args.engines else None
    alts = [float(a) for a in args.alts.split(",")]
    rows = thrust_frontier(
        engines, alts, mach=args.mach, optimise=not args.fast,
        v_to_ms=args.v_to, cl_max=args.cl_max,
    )  # fmt: skip
    print(format_frontier(rows))
    return 0


def cmd_trade(args: argparse.Namespace) -> int:
    """Feasibility trade over engines, altitudes, wing areas and body radii; ranked table."""
    from sonicrc.design.trade import format_rows, rows_to_csv, trade_map

    ac = _load(args.config)
    rows = trade_map(
        ac,
        [e.strip() for e in args.engines.split(",")],
        _floats(args.alts) or [0.0],
        _floats(args.areas),
        _floats(args.rmax),
        optimise_top=args.optimise_top,
    )
    print(format_rows(rows))
    if args.out:
        Path(args.out).write_text(rows_to_csv(rows), encoding="utf-8")
        print(f"trade table written to {args.out}")
    return 0


def cmd_engines(_args: argparse.Namespace) -> int:
    """List the turbojet database with static and M1 SL thrust bands."""
    from sonicrc.propulsion.engine import net_thrust

    print(
        f"{'engine':<14}{'mass kg':>8}{'dia mm':>8}{'T0 N':>8}{'T@M1 pess':>11}{'T@M1 cycle':>12}"
    )
    cond0, cond1 = FlightCondition(0.0, 0.0), FlightCondition(1.0, 0.0)
    for e in ENGINES.values():
        t0 = net_thrust(e, cond0, "pessimistic").thrust_N
        tp = net_thrust(e, cond1, "pessimistic").thrust_N
        tc = net_thrust(e, cond1, "cycle", 1.0).thrust_N
        print(
            f"{e.name:<14}{e.mass_kg:8.1f}{e.diameter_m * 1000:8.0f}{t0:8.0f}{tp:11.0f}{tc:12.0f}"
        )
    return 0


def cmd_mission(args: argparse.Namespace) -> int:
    """Thrust-vs-drag table with the 2 x 2 band, max level Mach and thrust deficit."""
    from sonicrc.mission.performance import max_level_mach_bands, thrust_deficit

    ac = _load(args.config, args.thrust_table)
    cache = build_aero_cache(ac)
    machs = np.arange(0.6, 1.301, 0.1)
    c = thrust_drag_curve(ac, args.alt, machs, cache=cache)
    print(f"Thrust and drag [N], h={args.alt:.0f} m, weight {c.weight_N:.0f} N")
    print(
        f"{'Mach':>5}{'T pess':>8}{'T cycle':>9}{'D fair/pess':>12}{'D raw/pess':>11}"
        f"{'D fair/cyc':>11}{'D raw/cyc':>10}"
    )
    for i, m in enumerate(machs):
        print(
            f"{m:5.2f}{c.thrust['pessimistic'][i]:8.0f}{c.thrust['cycle'][i]:9.0f}"
            f"{c.drag[('pessimistic', 'fairing')][i]:12.0f}"
            f"{c.drag[('pessimistic', 'raw')][i]:11.0f}"
            f"{c.drag[('cycle', 'fairing')][i]:11.0f}{c.drag[('cycle', 'raw')][i]:10.0f}"
        )
    if ac.thrust_table is not None:
        print(f"{'':>5}{'T installed':>12}  (table {ac.thrust_table.name})")
        for x in machs:
            print(f"{x:5.2f}{thrust_N(ac, args.alt, float(x), 'installed'):12.0f}")
    for (mod, band), m in max_level_mach_bands(ac, args.alt, cache=cache).items():
        print(f"max level Mach [{mod}/{band}]: {'none' if m is None else f'{m:.2f}'}")
    d = thrust_deficit(ac, args.alt, cache=cache)
    print(f"thrust deficit at M1.0/1.05: best {d.best_N:.0f} N, worst {d.worst_N:.0f} N")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    """Export geometry/models for OpenVSP, SU2, Cart3D (.tri), STL or JSBSim."""
    ac = _load(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fmt = args.format
    if fmt == "vsp":
        from sonicrc.interop.openvsp import write_openvsp_script

        write_openvsp_script(str(out / f"{ac.name}_vsp.py"), ac)
    elif fmt == "su2":
        from sonicrc.cfd.grid import generate_grid
        from sonicrc.interop.su2 import su2_config_text, su2_mesh_text

        grid = generate_grid(ac.body, args.ni, args.nj)
        (out / "mesh.su2").write_text(su2_mesh_text(grid), encoding="utf-8")
        cfg = su2_config_text(
            mach=args.mach, aoa_deg=0.0, ref_area=ac.ref_area, ref_length=ac.ref_length
        )
        (out / "config.cfg").write_text(cfg, encoding="utf-8")
    elif fmt in ("tri", "stl"):
        v, t = triangulate(ac, n_u=24, n_v=40)
        if fmt == "tri":
            from sonicrc.interop.cart3d import write_tri

            write_tri(str(out / f"{ac.name}.tri"), v, t)
        else:
            from sonicrc.interop.stl import write_stl

            write_stl(str(out / f"{ac.name}.stl"), v, t)
    elif fmt == "jsbsim":
        from sonicrc.interop.jsbsim import jsbsim_xml
        from sonicrc.propulsion.data import resolve_engine
        from sonicrc.propulsion.engine import ThrustModel

        machs = np.arange(0.2, 1.301, 0.05)
        cache = build_aero_cache(ac)
        c = thrust_drag_curve(ac, 0.0, machs, cache=cache)
        q = np.array([FlightCondition(float(m), 0.0).q for m in machs])
        # Drag is cycle/fairing (optimistic) CD on ref area; the thrust model follows --thrust.
        cd = c.drag[("cycle", "fairing")] / (q * ac.ref_area)
        model: ThrustModel = "cycle" if args.thrust == "cycle" else "pessimistic"
        mass = MassModel.from_aircraft(ac, engine_x=0.8 * ac.body.length)
        eng_spec, eng_count = resolve_engine(ac.engine_name)
        xml = jsbsim_xml(
            ac,
            mass,
            machs=machs,
            cd=cd,
            ref_area=ac.ref_area,
            engine=eng_spec,
            thrust_model=model,
            engine_count=eng_count,
        )
        (out / f"{ac.name}.xml").write_text(xml, encoding="utf-8")
    else:  # pragma: no cover - argparse restricts choices
        raise ValueError(fmt)
    print(f"exported {fmt} to {out}")
    return 0


def cmd_cfd(args: argparse.Namespace) -> int:
    """Axisymmetric Euler forebody pressure drag of the body at a supersonic Mach."""
    from sonicrc.cfd.axisym import solve_axisym
    from sonicrc.cfd.grid import generate_grid

    ac = _load(args.config)
    grid = generate_grid(ac.body, args.ni, args.nj)
    res = solve_axisym(grid, args.mach, max_iter=args.max_iter)
    q = FlightCondition(args.mach, args.alt).q
    print(
        f"Axisym Euler M{args.mach:.2f}: forebody D/q {res.drag_over_q:.5f} m^2 "
        f"= {res.drag_over_q * q:.1f} N at h={args.alt:.0f} m ({res.iterations} iterations, "
        f"{res.residual_drop_orders:.1f} orders). No base/wake, no wings."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for all sub-commands."""
    p = argparse.ArgumentParser(prog="sonicrc", description="Mach-1 RC jet design toolkit")
    p.add_argument("--version", action="version", version=f"sonicrc {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, fn: object, help_: str, config: bool = True) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_)
        if config:
            sp.add_argument("config", help="aircraft TOML")
        sp.set_defaults(func=fn)
        return sp

    a = add("analyze", cmd_analyze, "headline, drag breakdown, CG/SM, mass, inlet")
    a.add_argument("--mach", type=float, default=1.0, help="Mach for breakdown (default 1.0)")
    a.add_argument("--alt", type=float, default=0.0, help="altitude [m] (default 0)")
    a.add_argument("--report", help="write markdown report to this path")
    a.add_argument("--plots-dir", help="write png plots here (needs matplotlib)")
    a.add_argument("--thrust-table", help="installed-thrust table TOML (adds 'installed' model)")

    r = add("area-rule", cmd_area_rule, "wave drag and area curve")
    r.add_argument("--mach", type=float, default=1.04)
    r.add_argument("--alt", type=float, default=0.0)
    r.add_argument("--csv", help="write area curve CSV")
    r.add_argument("--png", help="write area curve png (needs matplotlib)")

    o = add("optimize", cmd_optimize, "area-rule body optimisation")
    o.add_argument("--out", required=True, help="output TOML")
    o.add_argument("--mach", type=float, default=1.04)
    o.add_argument("--alt", type=float, default=0.0)
    o.add_argument(
        "--machs",
        help="comma-separated Mach set for the body optimisation "
        "(default 1.0,1.04,1.1,1.2 weighted 0.4,0.3,0.2,0.1)",
    )
    o.add_argument("--weights", help="comma-separated weights, one per --machs (default equal)")
    o.add_argument("--sweep", help="comma-separated wing apex x [m] to sweep first")

    d = add("design", cmd_design, "design loop: wing move, body optimisation, CG balance")
    d.add_argument("--out", required=True, help="output directory")
    d.add_argument("--apex", type=float, help="move the main wing apex to x [m]")
    d.add_argument("--sm", type=float, default=0.10, help="target static margin / MAC")
    d.add_argument("--movable", default="battery,avionics,fuel,ballast", help="item names")
    d.add_argument("--mach", type=float, default=1.04)
    d.add_argument("--alt", type=float, default=0.0)
    d.add_argument(
        "--machs",
        help="comma-separated Mach set for the body optimisation "
        "(default 1.0,1.04,1.1,1.2 weighted 0.4,0.3,0.2,0.1)",
    )
    d.add_argument("--weights", help="comma-separated weights, one per --machs (default equal)")
    d.add_argument("--no-optimise", action="store_true", help="skip the body optimisation")
    d.add_argument("--thrust-table", help="installed-thrust table TOML (adds 'installed' model)")

    t = add("trade", cmd_trade, "engine/altitude/size feasibility trade")
    t.add_argument("--engines", required=True, help="comma-separated, e.g. P350-PRO-S,2xP400-PRO")
    t.add_argument("--alts", default="0", help="comma-separated altitudes [m]")
    t.add_argument("--areas", help="comma-separated wing areas [m^2]")
    t.add_argument("--rmax", help="comma-separated max body radii [m]")
    t.add_argument("--optimise-top", type=int, default=0, help="body-optimise the top N rows")
    t.add_argument("--out", help="write CSV here")

    add("engines", cmd_engines, "list engine database", config=False)

    f = add("frontier", cmd_frontier, "minimum-drag airframe vs thrust at M1", config=False)
    f.add_argument("--engines", help="comma-separated (default: all in database)")
    f.add_argument("--alts", default="0,1500,3000,5000", help="altitudes [m]")
    f.add_argument("--mach", type=float, default=1.0)
    f.add_argument("--v-to", type=float, default=30.0, help="take-off/landing speed [m/s]")
    f.add_argument("--cl-max", type=float, default=0.8, help="usable CL_max at take-off")
    f.add_argument("--fast", action="store_true", help="skip per-candidate body optimisation")

    m = add("mission", cmd_mission, "thrust-vs-drag band, max Mach, deficit")
    m.add_argument("--alt", type=float, default=0.0)
    m.add_argument("--thrust-table", help="installed-thrust table TOML (adds 'installed' model)")

    e = add("export", cmd_export, "export geometry/models")
    e.add_argument("--format", required=True, choices=EXPORT_FORMATS)
    e.add_argument("--out", required=True, help="output directory")
    e.add_argument("--mach", type=float, default=2.0, help="su2 freestream Mach")
    e.add_argument("--ni", type=int, default=200)
    e.add_argument("--nj", type=int, default=80)
    e.add_argument("--thrust", default="pessimistic", choices=("pessimistic", "cycle"))

    c = add("cfd", cmd_cfd, "axisymmetric Euler on the body")
    c.add_argument("--mach", type=float, default=2.0)
    c.add_argument("--alt", type=float, default=0.0)
    c.add_argument("--ni", type=int, default=160)
    c.add_argument("--nj", type=int, default=60)
    c.add_argument("--max-iter", type=int, default=4000)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"sonicrc: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
