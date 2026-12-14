# sonicrc — agent guide

Conceptual-design toolkit for a <25 kg RC jet that must fly Mach 1 in level flight.
Hardest problem: transonic drag (wave + friction) vs. net thrust of off-the-shelf turbojets.

## Commands (always via uv)
- Install/sync: `uv sync`
- Tests (fast): `uv run pytest -m "not slow"`   | all: `uv run pytest`
- Lint: `uv run ruff check src tests` | format: `uv run ruff format <your files>`
- Types: `uv run mypy`
- Pre-commit gate (runs all three): `../../scripts/check.sh sonicrc` (run from repo root: `scripts/check.sh sonicrc`)

## Layout
- `src/sonicrc/core/` constants, units, ISA atmosphere, gas dynamics relations
- `src/sonicrc/geometry/` body/wing/fin/aircraft definitions, TOML config loader, area distributions
- `src/sonicrc/aero/` wave drag, skin friction, transonic drag rise, lift, stability, drag build-up
- `src/sonicrc/propulsion/` turbojet database + thrust lapse, inlet, nozzle, reheat
- `src/sonicrc/mass/` mass items, CG, inertia, fuel burn CG travel
- `src/sonicrc/mission/` thrust-vs-drag, level-flight Mach, acceleration, sizing trades
- `src/sonicrc/optimize/` area-rule body optimiser, parameter sweeps
- `src/sonicrc/cfd/` quasi-1D Euler duct solver, axisymmetric Euler solver
- `src/sonicrc/interop/` OpenVSP script, SU2, Cart3D .tri, STL, JSBSim exporters
- `src/sonicrc/report/` markdown/plot reports; `src/sonicrc/cli.py` entry point
- `configs/*.toml` aircraft definitions; `docs/PLAN.md` task specs and status

## Invariants (non-negotiable)
- **SI units internally** (m, kg, s, N, Pa, K, rad). Convert only at I/O boundaries; name
  non-SI args explicitly (`diameter_mm`). Angles in degrees only in TOML configs.
- **Drag is reported in newtons** (or as drag area `D/q` in m²). Any C_D must carry its
  reference area. Never compare C_D values with different reference areas.
- x-axis points aft from the nose tip (x=0), y to starboard, z up.
- Pure functions + frozen dataclasses; no global mutable state; numpy arrays in/out.
- Every physics function needs a test against an analytic result or published value
  (cite source in the test docstring). No test = not done.
- Public functions have type hints and a one-line docstring stating units.
- Don't add dependencies beyond numpy/scipy (matplotlib optional, import lazily).

## Gotchas
- Wave drag via area rule needs flow-through (inlet→nozzle) stream-tube area subtracted,
  otherwise flat inlet/exit faces create spurious steps and huge drag.
- Mach 1 dynamic pressure at sea level ≈ 70.9 kPa; Mach-plane slicing at M=1 is normal slicing.
- Net thrust = mdot·(Ve − V0) (+ pressure term); ram drag dominates near Mach 1.
- Thin wings vanish if slicing resolution is coarser than wing thickness — integrate thin
  surfaces analytically (thickness strips), not by volume sampling.

## Agent rules
- Touch only the files your task names. Do not edit shared `__init__.py` unless told.
- Do not commit; the lead reviews and commits. Do not run `ruff format` on the whole repo.
- Finish with: files changed, test count passing, open issues — under 120 words.
