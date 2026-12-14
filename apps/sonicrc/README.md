# sonicrc

Conceptual design toolkit for a supersonic (Mach 1, level flight) RC jet under 25 kg.
Built as a test of agent-driven large-codebase generation; see `CLAUDE.md` and `docs/PLAN.md`.

All results are conceptual-level: thrust and wave drag carry explicit uncertainty bands
(thrust: pessimistic floor / optimistic cycle model; wave drag: Korn/Lock fairing / raw Harris
normal slice). Nothing here is validated against flight or wind-tunnel data.

## Install

```
uv sync                     # numpy + scipy only
uv sync --extra plot        # optional: matplotlib for png plots
uv run pytest -m "not slow" # fast tests; `uv run pytest` for all
```

## Usage

```
uv run sonicrc analyze configs/baseline.toml [--mach 1.0] [--alt 0] [--report out.md] [--plots-dir DIR]
uv run sonicrc area-rule configs/baseline.toml --mach 1.04 --csv area.csv [--png area.png]
uv run sonicrc optimize configs/baseline.toml --out new.toml [--sweep 1.3,1.4,1.5]
uv run sonicrc mission configs/baseline.toml
uv run sonicrc engines
uv run sonicrc export configs/baseline.toml --format vsp|su2|tri|stl|jsbsim --out DIR
uv run sonicrc cfd configs/baseline.toml --mach 2.0
```

`analyze` (about 4 s on the baseline) leads with the headline (max level Mach band and thrust
deficit at M1.0), then the drag breakdown for the four (thrust model, drag band) pairs,
CG / neutral point / static margin, mass against the 25 kg limit, and inlet sizing.
Exporters (OpenVSP, SU2, JSBSim) are compiled/parsed in tests but not checked against the real tools.

## Module map (`src/sonicrc/`)

| Module | Purpose |
|---|---|
| `core/` | constants, units, ISA atmosphere, gas dynamics relations |
| `geometry/` | body/wing/fin/aircraft, TOML loader, Mach-plane area distributions |
| `aero/` | Harris wave drag, skin friction, transonic drag rise, lift, stability, drag build-up |
| `propulsion/` | turbojet database, pessimistic/cycle thrust, pitot inlet |
| `mass/` | mass items, CG, inertia, fuel-burn CG travel |
| `mission/` | thrust vs drag bands, max level Mach, acceleration, sizing trades |
| `optimize/` | area-rule body optimiser, wing position sweep |
| `cfd/` | quasi-1D duct solver, axisymmetric Euler solver |
| `interop/` | OpenVSP, SU2, Cart3D `.tri`, STL, JSBSim exporters |
| `report/`, `cli.py` | markdown/plot reports, command line |

## Validation

Reference value checked by each module's tests (see the test docstrings for sources).

| Module | Test | Reference |
|---|---|---|
| `core/atmosphere` | `test_atmosphere.py` | US Std Atm 1976: SL 288.15 K, 101325 Pa, 1.225 kg/m^3; q(M1, SL) = 70.9 kPa |
| `core/gasdynamics` | `test_gasdynamics.py` | NACA 1135: M2 A/A* = 1.6875, normal shock p02/p01 = 0.7209, oblique beta = 39.31 deg, PM nu = 26.38 deg, 10 deg cone Cp = 0.105 |
| `geometry` | `test_geometry.py` | Sears-Haack volume 3 pi^2/16 r^2 L; delta MAC 2c/3; cylinder/cone areas |
| `aero/wave_drag` | `test_wave_drag.py` | Sears-Haack D/q = 128 V^2/(pi L^4) within 1% (slender-body) and 3% (Harris); baseline n_x 401 to 801 within 2% |
| `aero/friction` | `test_friction.py` | Raymer Cf(Re 1e7) ~ 0.0030; Blasius 1.328/sqrt(Re); body FF(f=16) = 1.0547 |
| `aero/lift` | `test_lift.py` | Raymer rectangular AR4: 3.883 /rad; DATCOM delta AR2 ~ 2.3 /rad; Jones pi AR/2 |
| `aero/transonic` | `test_transonic.py` | Korn M_DD: 0.72 (straight, by hand), ~0.887 (30 deg, Mason) |
| `aero/stability` | `test_stability.py` | delta centroid at 2/3 root chord; AC 25% to 50% MAC across Mach |
| `aero/buildup` | `test_buildup.py` | induced drag = K CL^2 q S; spillage = T11 additive drag x (1 - credit) |
| `propulsion/engine` | `test_engine.py` | static thrust 0.65 x 556 = 361.4 N; pessimistic M1 SL 140.2 N |
| `propulsion/inlet` | `test_inlet.py` | NACA 1135 pitot recovery 0.9298 at M1.5; matched inlet spillage 0 |
| `mass` | `test_mass.py` | two-mass CG and parallel-axis inertia analytic; baseline 22.0 kg |
| `mission` | `test_mission.py` | constant-excess acceleration t = m dV/(T-D) analytic |
| `optimize` | `test_optimize.py` | body-only optimum within 10% of Sears-Haack |
| `cfd/quasi1d` | `test_quasi1d.py` | isentropic A/A* Mach within 2%; shock within 2 cells; mass flow within 0.1% |
| `cfd/axisym` | `test_axisym.py` | cone M2 Cp vs Taylor-Maccoll within 5% (10 and 15 deg); drag = Cp pi R^2 within 5% |
| `interop` | `test_interop.py` | exported scripts compile; mesh volumes and element counts exact (tools not installed) |
