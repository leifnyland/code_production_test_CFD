# devlog: how this codebase was built

This folder records the development of `sonicrc` as an experiment in agent-driven,
large-codebase generation: which models did the work, how many tokens they spent, who had
authority over what, and how all of that maps onto commits, code growth and elapsed time.

| File | What it is | How it's produced |
|---|---|---|
| `collect.py` | Telemetry collector (stdlib only) | hand-written |
| `sessions.txt` | Claude Code session ids that belong to this project | append new sessions |
| `events.md` | Narrative log of lead decisions, reviews, send-backs | hand-written by lead |
| `data/summary.json` | Totals: tokens & API-equivalent cost per model, shares, LOC, tests | generated |
| `data/agents.csv` | One row per sub-agent: task, model, start/end, tokens, cost | generated |
| `data/api_calls.csv` | One row per model API response (lead + workers) | generated |
| `data/burn_10min.csv` | Token/cost burn per model in 10-minute buckets | generated |
| `data/commits.csv` | Git commits with task id, files, +/- lines, net Python lines | generated |
| `data/code_metrics.csv` | Per-file lines, code lines, functions, classes, tests | generated |
| `data/timeline.csv` | Merged timeline: human prompts, agent start/end, commits | generated |
| `data/hierarchy.md` | Mermaid org chart, lead → workers with model/tokens/cost | generated |

Regenerate: `uv run python devlog/collect.py` (run by the lead after each merged wave).

## Power structure

```
Human (product owner)
 │  sets goals, constraints (≤60% weekly token budget, cheap models first), domain notes
 ▼
Lead agent — claude-opus-5-5  (the only agent that talks to the human)
 │  • writes CLAUDE.md (invariants) and docs/PLAN.md (task specs + acceptance tests)
 │  • picks the model per task, launches workers, reviews their reports
 │  • sends work back when physics or numerics are wrong
 │  • sole committer/pusher; runs the gate (ruff + mypy + pytest) before every commit
 ▼
Workers — claude-haiku-5-5 (well-specified leaf modules) / claude-sonnet-5-5 (numerics)
    • one PLAN task each, own files only, no commits, ≤150-word report
    • cannot change CLAUDE.md, PLAN.md, other tasks' files, or permissions
```

Model routing rule: Haiku for tasks whose correctness is pinned by closed-form tests
(atmosphere, gas-dynamics tables, friction formulas, mass/CG, file exporters); Sonnet for
numerical methods where the agent must diagnose failures (CFD solvers, wave-drag integral,
optimiser, transonic build-up, mission integration); Opus only for planning, interface
design, review and adjudication.

Enforcement lives outside prompts: `.githooks/pre-commit` → `scripts/check.sh`, CI in
`.github/workflows/ci.yml`. Parallel workers share one working tree, so while others have
work in progress the lead commits with `--no-verify` after running the same gate on the
staged files only (noted in those commit messages).

## Data dictionary (token columns)

`input` uncached input · `cache_write_5m` / `cache_write_1h` prompt-cache writes ·
`cache_read` cache hits · `output` generated tokens (includes `thinking`) ·
`cost_usd` API-equivalent cost at list prices (see `PRICES` in `collect.py`; cache-write
multipliers and Haiku cache-read price are estimates). The account runs on a subscription,
so these dollar figures are for comparing models, not a bill.

Known gaps: weekly-plan quota % is not exposed in transcripts, so the 60% weekly cap is
tracked by the human (`/usage`); the lead's own tokens include the review and this
logging work.
