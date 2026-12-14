# Agentic swarm programming testbed

Experiments in building large codebases with a lead LLM agent directing cheaper worker agents.
The applications are the test subjects; `devlog/` is the data.

| App | What it is |
|---|---|
| [`apps/sonicrc`](apps/sonicrc/README.md) | Conceptual design of a <25 kg RC jet for Mach 1 level flight |
| [`apps/inletlab`](apps/inletlab/README.md) | Inlet design: pitot, spike and ramp inlets, variable geometry, engine matching |

```bash
uv sync --all-packages      # one environment for every app
scripts/check.sh            # lint + types + fast tests for all apps
uv run python devlog/collect.py   # refresh telemetry (models, tokens, cost, commits over time)
```

See [`devlog/README.md`](devlog/README.md) for the power structure and data dictionary.
