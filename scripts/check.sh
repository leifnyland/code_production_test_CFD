#!/usr/bin/env bash
# Gate run by the pre-commit hook and CI: lint, types, fast tests.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run ruff check src tests
uv run mypy
uv run pytest -m "not slow" -q
