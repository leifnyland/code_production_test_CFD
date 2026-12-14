#!/usr/bin/env bash
# Gate run by the pre-commit hook and CI: lint, types, fast tests for every app.
# Usage: scripts/check.sh [app ...]   (default: all apps under apps/)
set -euo pipefail
cd "$(dirname "$0")/.."
apps=("$@"); [ ${#apps[@]} -eq 0 ] && apps=(apps/*/)
for app in "${apps[@]}"; do
  app="${app%/}"; [[ "$app" == apps/* ]] || app="apps/$app"
  echo "== $app"
  (cd "$app" && uv run ruff check src tests && uv run mypy && uv run pytest -m "not slow" -q)
done
