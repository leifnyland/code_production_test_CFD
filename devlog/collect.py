"""Collect development telemetry for this repo: who (which model/agent) did what, when, at
what token cost, and how it maps onto commits and code growth.

Reads Claude Code session transcripts (metadata only: timestamps, model ids, token usage,
tool names; never message text) plus `git log`, and writes CSV/JSON/Markdown to
devlog/data/. Re-run any time; output is fully regenerated.

    python3 devlog/collect.py            # uses devlog/sessions.txt
    python3 devlog/collect.py --project-dir ~/.claude/projects/<dir>

Stdlib only so it runs outside the uv env.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "devlog" / "data"
DEFAULT_PROJECT_DIR = Path.home() / ".claude/projects/-Users-leifnyland-Desktop-Agents"

# USD per million tokens, Anthropic first-party API list prices (claude-api skill, cached
# 2026-11-03). Cache-write multipliers (5m 1.25x, 1h 2x input) and the Haiku cache-read
# price are standard multipliers, not quoted directly -> treat as estimates. Subscription
# usage is not billed this way; these are "API-equivalent" costs for comparison.
PRICES = {
    "claude-opus-5-5": {"in": 4.00, "out": 20.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00, "cache_read": 0.10},
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50, "cache_read": 0.01},
}
CW5M, CW1H = 1.25, 2.0


def cost(model: str, u: dict) -> float:
    p = PRICES.get(model)
    if not p:
        return 0.0
    return (
        u["input"] * p["in"]
        + u["cache_write_5m"] * p["in"] * CW5M
        + u["cache_write_1h"] * p["in"] * CW1H
        + u["cache_read"] * p["cache_read"]
        + u["output"] * p["out"]
    ) / 1e6


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def parse_transcript(path: Path, actor: str, task: str, role: str) -> list[dict]:
    """One row per API response (deduped by message id; last record wins)."""
    by_id: dict[str, dict] = {}
    for line in path.open():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") != "assistant":
            continue
        m = d.get("message", {})
        mid = m.get("id") or d.get("uuid")
        u = m.get("usage") or {}
        cc = u.get("cache_creation") or {}
        tools = [c.get("name") for c in m.get("content", []) if c.get("type") == "tool_use"]
        prev = by_id.get(mid)
        row = {
            "timestamp": d["timestamp"],
            "actor": actor,
            "task": task,
            "role": role,
            "model": m.get("model", ""),
            "input": u.get("input_tokens", 0),
            "cache_write_5m": cc.get("ephemeral_5m_input_tokens", 0),
            "cache_write_1h": cc.get(
                "ephemeral_1h_input_tokens", u.get("cache_creation_input_tokens", 0)
            ),
            "cache_read": u.get("cache_read_input_tokens", 0),
            "output": u.get("output_tokens", 0),
            "thinking": (u.get("output_tokens_details") or {}).get("thinking_tokens", 0),
            "tools": (prev["tools"].split("|") if prev and prev["tools"] else []) + tools,
        }
        row["tools"] = "|".join(t for t in row["tools"] if t)
        if prev:
            row["timestamp"] = prev["timestamp"]
        by_id[mid] = row
    rows = [r for r in by_id.values() if r["model"] and r["model"] != "<synthetic>"]
    for r in rows:
        r["cost_usd"] = round(cost(r["model"], r), 6)
    return rows


def user_turns(path: Path) -> list[str]:
    """Timestamps of genuine human prompts in the lead transcript (no content kept)."""
    out = []
    for line in path.open():
        d = json.loads(line)
        if d.get("type") != "user" or d.get("isSidechain"):
            continue
        c = d.get("message", {}).get("content")
        if isinstance(c, str) and not c.startswith("<") and d.get("userType") == "external":
            out.append(d["timestamp"])
    return out


def git_commits() -> list[dict]:
    fmt = "%H%x1f%aI%x1f%s"
    raw = subprocess.run(
        ["git", "log", "--reverse", f"--pretty=format:@@{fmt}", "--numstat"],
        cwd=REPO, capture_output=True, text=True, check=True,
    ).stdout
    commits = []
    for block in raw.split("@@")[1:]:
        lines = block.strip().split("\n")
        h, t, subj = lines[0].split("\x1f")
        ins = dele = files = 0
        py_lines = 0
        for ln in lines[1:]:
            parts = ln.split("\t")
            if len(parts) == 3 and parts[0].isdigit():
                files += 1
                ins += int(parts[0])
                dele += int(parts[1])
                if parts[2].endswith(".py"):
                    py_lines += int(parts[0]) - int(parts[1])
        m = re.match(r"(T\d+)", subj)
        commits.append({
            "hash": h[:7], "timestamp": t, "subject": subj, "task": m.group(1) if m else "",
            "files": files, "insertions": ins, "deletions": dele, "net_py_lines": py_lines,
        })
    return commits


def code_metrics() -> list[dict]:
    rows = []
    for p in sorted([*REPO.glob("apps/*/src/**/*.py"), *REPO.glob("apps/*/tests/*.py")]):
        text = p.read_text()
        lines = text.splitlines()
        rows.append({
            "path": str(p.relative_to(REPO)),
            "app": p.relative_to(REPO).parts[1],
            "kind": "test" if p.parts[-2] == "tests" else "src",
            "package": p.parent.name,
            "lines": len(lines),
            "code_lines": sum(1 for x in lines if x.strip() and not x.strip().startswith("#")),
            "functions": len(re.findall(r"^\s*def ", text, re.M)),
            "classes": len(re.findall(r"^class ", text, re.M)),
            "tests": len(re.findall(r"^def test_", text, re.M)),
        })
    return rows


def write_csv(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", type=Path, default=DEFAULT_PROJECT_DIR)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = [
        s.strip() for s in (REPO / "devlog/sessions.txt").read_text().splitlines()
        if s.strip() and not s.startswith("#")
    ]

    calls: list[dict] = []
    agents: list[dict] = []
    prompts: list[str] = []
    for sid in sessions:
        lead = args.project_dir / f"{sid}.jsonl"
        if lead.exists():
            calls += parse_transcript(lead, "lead", "orchestration", "lead")
            prompts += user_turns(lead)
        for meta_p in sorted((args.project_dir / sid / "subagents").glob("*.meta.json")):
            meta = json.loads(meta_p.read_text())
            aid = meta_p.name.removeprefix("agent-").removesuffix(".meta.json")
            desc = meta.get("description", "")
            m = re.match(r"(T\d+)", desc)
            task = m.group(1) if m else desc
            rows = parse_transcript(meta_p.with_name(f"agent-{aid}.jsonl"), aid, task, "worker")
            calls += rows
            if rows:
                t0 = min(ts(r["timestamp"]) for r in rows)
                t1 = max(ts(r["timestamp"]) for r in rows)
                agents.append({
                    "agent_id": aid, "session": sid, "task": task, "description": desc,
                    "requested_model": meta.get("model", ""),
                    "model": rows[0]["model"], "agent_type": meta.get("agentType", ""),
                    "spawn_depth": meta.get("spawnDepth", ""),
                    "start": t0.isoformat(), "end": t1.isoformat(),
                    "active_minutes": round((t1 - t0).total_seconds() / 60, 2),
                    "api_calls": len(rows),
                    "tool_calls": sum(len(r["tools"].split("|")) for r in rows if r["tools"]),
                    **{k: sum(r[k] for r in rows) for k in (
                        "input", "cache_write_5m", "cache_write_1h", "cache_read", "output",
                        "thinking")},
                    "cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
                })
    calls.sort(key=lambda r: r["timestamp"])
    agents.sort(key=lambda r: r["start"])
    write_csv("api_calls.csv", calls)
    write_csv("agents.csv", agents)

    commits = git_commits()
    write_csv("commits.csv", commits)
    metrics = code_metrics()
    write_csv("code_metrics.csv", metrics)

    # 10-minute token-burn buckets per model
    buckets: dict[tuple[str, str], dict] = defaultdict(lambda: defaultdict(float))
    for r in calls:
        t = ts(r["timestamp"])
        b = (t - timedelta(minutes=t.minute % 10, seconds=t.second,
                           microseconds=t.microsecond)).isoformat()
        acc = buckets[(b, r["model"])]
        for k in ("input", "cache_write_5m", "cache_write_1h", "cache_read", "output",
                  "cost_usd"):
            acc[k] += r[k]
        acc["calls"] += 1
    write_csv("burn_10min.csv", [
        {"bucket_start": b, "model": m, **{k: round(v, 4) for k, v in acc.items()}}
        for (b, m), acc in sorted(buckets.items())
    ])

    # Unified timeline
    events = [{"timestamp": p, "kind": "user_prompt", "who": "human", "detail": ""}
              for p in prompts]
    for a in agents:
        events.append({"timestamp": a["start"], "kind": "agent_start", "who": a["model"],
                       "detail": f"{a['task']} {a['description']}"})
        events.append({"timestamp": a["end"], "kind": "agent_end", "who": a["model"],
                       "detail": f"{a['task']} {a['output']} out-tok ${a['cost_usd']}"})
    for c in commits:
        events.append({"timestamp": ts(c["timestamp"]).astimezone(UTC).isoformat(),
                       "kind": "commit", "who": "lead",
                       "detail": f"{c['hash']} {c['subject']} (+{c['insertions']}/"
                                 f"-{c['deletions']})"})
    events.sort(key=lambda e: ts(e["timestamp"]))
    write_csv("timeline.csv", events)

    # Summary
    per_model: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    for r in calls:
        pm = per_model[r["model"]]
        for k in ("input", "cache_write_5m", "cache_write_1h", "cache_read", "output",
                  "thinking", "cost_usd"):
            pm[k] += r[k]
        pm["calls"] += 1
    for pm in per_model.values():
        pm["total_tokens"] = (pm["input"] + pm["cache_write_5m"] + pm["cache_write_1h"]
                              + pm["cache_read"] + pm["output"])
    total_cost = sum(pm["cost_usd"] for pm in per_model.values())
    total_tok = sum(pm["total_tokens"] for pm in per_model.values())
    src_lines = sum(m["code_lines"] for m in metrics if m["kind"] == "src")
    test_lines = sum(m["code_lines"] for m in metrics if m["kind"] == "test")
    t_first = ts(calls[0]["timestamp"]) if calls else None
    t_last = ts(calls[-1]["timestamp"]) if calls else None
    summary = {
        "generated": datetime.now(UTC).isoformat(),
        "sessions": sessions,
        "wall_clock_hours": round((t_last - t_first).total_seconds() / 3600, 2)
        if calls else 0,
        "human_prompts": len(prompts),
        "agents_spawned": len(agents),
        "commits": len(commits),
        "per_model": {m: {k: round(v, 4) for k, v in d.items()} for m, d in per_model.items()},
        "share_of_tokens": {m: round(d["total_tokens"] / total_tok, 4)
                            for m, d in per_model.items()} if total_tok else {},
        "share_of_cost": {m: round(d["cost_usd"] / total_cost, 4)
                          for m, d in per_model.items()} if total_cost else {},
        "api_equivalent_cost_usd": round(total_cost, 2),
        "src_code_lines": src_lines,
        "test_code_lines": test_lines,
        "tests": sum(m["tests"] for m in metrics),
        "usd_per_100_src_lines": round(100 * total_cost / src_lines, 3) if src_lines else None,
        "pricing_note": "API list prices; cache-write multipliers and Haiku cache-read are "
                        "estimates. Subscription plans are not billed per token.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    # Org chart (mermaid) of who reported to whom
    lines = ["```mermaid", "graph TD",
             '  H["Human (product owner)"] --> L["Lead: claude-opus-5-5<br/>plan, review, commit"]']
    for a in agents:
        lab = f"{a['task']}<br/>{a['model']}<br/>{a['output']:,} out-tok · ${a['cost_usd']:.2f}"
        lines.append(f'  L --> {a["agent_id"][:8]}["{lab}"]')
    lines.append("```")
    (OUT / "hierarchy.md").write_text("# Agent hierarchy (generated)\n\n" + "\n".join(lines)
                                      + "\n")
    print(json.dumps({k: summary[k] for k in (
        "wall_clock_hours", "agents_spawned", "commits", "api_equivalent_cost_usd",
        "share_of_cost", "src_code_lines", "tests")}, indent=1))


if __name__ == "__main__":
    main()
