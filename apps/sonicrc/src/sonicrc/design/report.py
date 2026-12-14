"""Design-loop report: markdown summary and self-contained HTML (inline base64 PNGs)."""

from __future__ import annotations

import base64
import html
from pathlib import Path

from sonicrc.design.loop import DesignResult
from sonicrc.report import plots
from sonicrc.report.markdown import render_markdown

PLOT_CAPTIONS: dict[str, str] = {
    "layout.png": "Layout with CG and neutral point",
    "drag_breakdown.png": "Drag breakdown (cycle thrust / fairing drag)",
    "area_compare.png": "Mach-plane area distribution, baseline vs optimised",
    "thrust_drag.png": "Thrust and drag bands",
}


def write_plots(res: DesignResult, out_dir: Path) -> dict[str, Path]:
    """Write the report PNGs into ``out_dir``; empty dict if matplotlib is missing."""
    if not plots.matplotlib_available():
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    an, ac = res.analysis, res.aircraft
    made = {
        "layout.png": plots.plot_layout(ac, out_dir / "layout.png", res.x_cg, res.x_np),
        "drag_breakdown.png": plots.plot_drag_breakdown(
            an.components[("cycle", "fairing")],
            out_dir / "drag_breakdown.png",
            f"{ac.name} M{an.mach:.2f}",
        ),
        "thrust_drag.png": plots.plot_thrust_drag(
            ac, res.altitude_m, an.cache, out_dir / "thrust_drag.png"
        ),
    }
    if res.optimisation is not None:
        o = res.optimisation
        made["area_compare.png"] = plots.plot_area_compare(
            {"baseline": (o.x_area, o.s_before), "optimised": (o.x_area, o.s_after)},
            out_dir / "area_compare.png",
            o.mach,
        )
    return made


def summary_lines(res: DesignResult) -> list[str]:
    """Key design numbers as markdown bullet lines."""
    moves = ", ".join(f"{k} {v:+.3f} m" for k, v in res.moved_items.items()) or "none"
    lines = [
        f"- Wing apex x: {res.wing_apex:.3f} m",
        f"- Max level Mach band: {res.max_mach_lo:.2f} - {res.max_mach_hi:.2f}"
        f" (ISA h={res.altitude_m:.0f} m)",
        f"- Thrust deficit at M1.0: {res.deficit_m1_best_N:+.0f} (best) / "
        f"{res.deficit_m1_worst_N:+.0f} (worst) N",
        f"- Mass: {res.mass_kg:.2f} kg vs 25 kg ({'OK' if res.mass_ok else 'OVER'})",
        f"- Static margin at M{res.mach:.2f}: {100 * res.sm_mac:.1f} % MAC "
        f"(target {100 * res.target_sm_mac:.1f} %); CG {res.x_cg:.3f} m, NP {res.x_np:.3f} m",
        f"- Mass items moved: {moves}",
        f"- Ballast needed: {res.ballast_kg:.2f} kg at x={res.ballast_x:.2f} m",
    ]
    if res.optimisation is not None:
        lines.append(
            f"- Wave drag M{res.mach:.2f}: {res.wave_drag_before_n:.1f} N -> "
            f"{res.wave_drag_after_n:.1f} N after body optimisation"
        )
    return lines


def render_design_markdown(res: DesignResult, plot_files: dict[str, Path]) -> str:
    """Markdown design report: summary, plot links, full analysis."""
    lines = [f"# sonicrc design: {res.aircraft.name}", "", *summary_lines(res), ""]
    for name in plot_files:
        lines += [f"![{PLOT_CAPTIONS.get(name, name)}](plots/{name})", ""]
    lines.append(render_markdown(res.analysis))
    return "\n".join(lines)


def _md_table_to_html(block: list[str]) -> str:
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in block]
    rows = [r for r in rows if not all(set(c) <= {"-"} for c in r)]
    head, body = rows[0], rows[1:]
    th = "".join(f"<th>{html.escape(c)}</th>" for c in head)
    tr = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c.replace('**', ''))}</td>" for c in r) + "</tr>"
        for r in body
    )
    return f"<table><tr>{th}</tr>{tr}</table>"


def _markdown_to_html(text: str) -> str:
    out: list[str] = []
    table: list[str] = []

    def flush() -> None:
        if table:
            out.append(_md_table_to_html(table))
            table.clear()

    for ln in text.splitlines():
        if ln.startswith("|"):
            table.append(ln)
            continue
        flush()
        esc = html.escape(ln.replace("**", ""))
        if ln.startswith("## "):
            out.append(f"<h2>{html.escape(ln[3:])}</h2>")
        elif ln.startswith("# "):
            continue
        elif ln.startswith("![") or not ln.strip():
            continue
        else:
            out.append(f"<p>{esc}</p>")
    flush()
    return "\n".join(out)


def render_design_html(res: DesignResult, plot_files: dict[str, Path]) -> str:
    """Self-contained HTML report (images inlined as base64 PNG)."""
    summary = (
        "<ul>" + "".join(f"<li>{html.escape(s[2:])}</li>" for s in summary_lines(res)) + "</ul>"
    )
    imgs = "".join(
        f"<figure><img alt='{html.escape(PLOT_CAPTIONS.get(n, n))}' "
        f"src='data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}'>"
        f"<figcaption>{html.escape(PLOT_CAPTIONS.get(n, n))}</figcaption></figure>"
        for n, p in plot_files.items()
    )
    body = _markdown_to_html(render_markdown(res.analysis))
    title = html.escape(f"sonicrc design: {res.aircraft.name}")
    style = (
        "body{font-family:sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}"
        "table{border-collapse:collapse;margin:1rem 0}td,th{border:1px solid #999;"
        "padding:2px 8px;text-align:right}img{max-width:100%}"
    )
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
        f"<style>{style}</style></head><body><h1>{title}</h1>{summary}{imgs}{body}</body></html>"
    )
