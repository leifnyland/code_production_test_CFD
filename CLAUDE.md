# Agentic swarm programming testbed

This repo collects data on building software with a swarm of LLM agents. Each application
lives in its own folder under `apps/` with its own `CLAUDE.md`, `pyproject.toml`, `src/`,
`tests/` and `docs/PLAN.md`. `devlog/` holds the cross-app telemetry.

## Layout
- `apps/sonicrc/`  supersonic RC jet conceptual-design toolkit
- `apps/inletlab/` supersonic/transonic inlet design tool (fixed and variable geometry)
- `devlog/`        telemetry collector + data (`uv run python devlog/collect.py`), lead event log
- `scripts/check.sh [app...]` the gate (ruff, mypy, fast pytest) per app; pre-commit runs it on all

## Workspace
- One uv workspace (root `pyproject.toml`), one `uv.lock`, one `.venv`: `uv sync --all-packages`.
- Run app commands from the app folder: `cd apps/<app> && uv run pytest`.
- Apps may depend on each other via `{ workspace = true }` (inletlab reuses sonicrc physics);
  never copy code between apps — import it.

## Swarm rules (all apps)
- Lead (most capable model) plans, writes specs in the app's `docs/PLAN.md`, reviews, commits.
- Workers (cheap models first) implement one task each, touch only their files, never commit,
  report in <120 words. Read the app's `CLAUDE.md` before starting.
- Every physics function is tested against an analytic or published value (cite it).
- After each wave, the lead logs decisions in `devlog/events.md` and reruns `devlog/collect.py`.
