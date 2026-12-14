# inletlab — agent guide

Inlet design tool for the sonicrc Mach-1 RC jet (P350-class turbojet, 0.65 kg/s, M 0–1.3).
Answers: which inlet type and size, how much recovery / spillage / additive drag, how the inlet
matches the engine across the envelope, and what a variable-geometry schedule buys.

## Commands (from this folder, via uv)
- Tests: `uv run pytest -m "not slow"` | Lint: `uv run ruff check src tests` | Types: `uv run mypy`
- Gate: from repo root `scripts/check.sh inletlab`

## Reuse — import from sonicrc, never copy
- `sonicrc.core.atmosphere` (isa, FlightCondition), `sonicrc.core.gasdynamics` (normal_shock,
  oblique_shock_beta, oblique_shock_max_deflection, prandtl_meyer_*, taylor_maccoll, isentropic)
- `sonicrc.cfd.quasi1d.solve_duct` (terminal-shock position), `sonicrc.cfd.axisym` (2D check)
- `sonicrc.propulsion.data.resolve_engine`, `sonicrc.propulsion.engine.net_thrust(..., inlet_recovery=)`
- `sonicrc.propulsion.inlet` (existing simple pitot model — inletlab supersedes it)

## Layout
- `src/inletlab/geometry.py` inlet types (Pitot, AxiSpike, Ramp2D) as frozen dataclasses
- `shocks.py` external shock system, recovery, mass-flow ratio, shock-on-lip
- `diffuser.py`, `matching.py`, `drag.py` internal flow, engine matching, spillage/additive/cowl drag
- `variable.py` variable geometry (spike/cowl translation, ramp angle, blow-in doors), schedules
- `cli.py`, `plots.py`, `export.py`, `configs/*.toml`

## Invariants
- SI internally; angles in radians in code, degrees only in TOML. Geometry x aft from the
  inlet highlight (cowl lip) unless stated; axisymmetric r ≥ 0.
- Recovery = p0_engine_face / p0_freestream; MFR = A0 / A_capture (capture = cowl-lip area).
- Every physics function tested against an analytic or published value (cite: NACA 1135,
  Seddon & Goldsmith "Intake Aerodynamics", Mattingly "Elements of Propulsion", MIL-E-5008B).
- Frozen dataclasses, pure functions, numpy in/out, type hints, one-line docstring with units.
- Dependencies: numpy, scipy, sonicrc only (matplotlib optional, lazy import).

## Agent rules
- Touch only your task's files; don't edit sonicrc (report needed changes to the lead).
- Do not commit. Finish with files changed, tests passing, open issues — under 120 words.
