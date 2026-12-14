# Build plan

Each task is one agent session. Specs give the contract; agents choose internals.
Status: `[ ]` todo, `[~]` in progress, `[x]` merged. Model: H = Haiku, S = Sonnet.

Baseline aircraft (from design notes, see `configs/baseline.toml`): 2.4 m body, 150 mm max
diameter, pure delta wing ~0.29 m² (60° LE sweep, 4.5% t/c), single fin, top/nose pitot
inlet 2713 mm², nozzle exit 2820 mm², JetCat-class P350 turbojet. Target: level Mach 1.0
at sea level with MTOW ≤ 25 kg. Previous OpenVSP study: wave drag ≈143 N at M1.04,
skin friction ≈230 N, Sears-Haack floor ≈39 N.

---------------------------------------------------------------------------------------
## Wave 1 (no internal deps)

### T1 [x] core: constants, units, atmosphere (H)
Files: `core/constants.py`, `core/units.py`, `core/atmosphere.py`, `tests/test_atmosphere.py`
- constants: GAMMA=1.4, R_AIR=287.05287, G0=9.80665, CP_AIR, MASS_LIMIT_KG=25.0,
  SUTHERLAND constants, P0/T0/RHO0 (ISA SL).
- units: mm↔m, deg↔rad, kg/min, knots, ft (simple functions).
- `isa(h_m: float|ndarray) -> Atmosphere` frozen dataclass (T, p, rho, a, mu, nu), ISA 1976
  0–20 km (troposphere + isothermal layer). Vectorised.
- `FlightCondition(mach, altitude_m)` frozen dataclass with cached properties: atm, V, q,
  reynolds_per_m, T0 (total), p0 (total).
- Tests vs ISA table: SL (288.15 K, 101325 Pa, 1.225), 5 km, 11 km, 15 km;
  q at M1 SL = 70.9 kPa ±0.1%.

### T2 [x] core: gas dynamics (H)
Files: `core/gasdynamics.py`, `tests/test_gasdynamics.py`
- isentropic ratios T/T0, p/p0, rho/rho0, A/A* and inverse `mach_from_area_ratio(ar, supersonic)`.
- normal shock: M2, p2/p1, T2/T1, rho2/rho1, p02/p01.
- oblique shock: `oblique_shock_beta(M1, theta, weak=True)`, max deflection, post-shock M.
- Prandtl-Meyer nu(M) and inverse.
- Taylor-Maccoll cone: `taylor_maccoll(M1, cone_half_angle)` -> shock angle, surface Mach,
  surface Cp (scipy solve_ivp + root find).
- `pitot_recovery(M)` = 1 for M≤1 else normal-shock p02/p01.
- Tests vs NACA 1135 values (e.g. M=2 normal shock M2=0.5774, p02/p01=0.7209;
  M=2 θ=10° weak β=39.31°; nu(2)=26.38°; 10° cone at M=2: shock ≈31.2°, Cp_surface≈0.105).

### T3 [x] propulsion: engine database + thrust model (H)
Files: `propulsion/engine.py`, `propulsion/data.py`, `tests/test_engine.py`
- `EngineSpec` frozen dataclass: name, mass_flow_kg_s, exhaust_velocity_m_s, diameter_m,
  tailpipe_diameter_m, mass_kg, price_eur, fuel_flow_kg_s, source note.
- Data (static SL): P350-PRO-S (0.65 kg/s, 556 m/s, 136 mm dia, tailpipe 66 mm, 2.89 kg,
  €7,349, fuel ≈0.0135 kg/s est.); P400-PRO (0.67, 589, 147 mm, tailpipe 70 mm, 3.6 kg est.,
  €12,181, fuel ≈0.015 est.); SW220-class (≈0.40 kg/s, 520 m/s est., 115 mm, 2.0 kg est.).
  Mark estimated numbers in `source`.
- `net_thrust(spec, cond: FlightCondition, model="pessimistic"|"ram", inlet_recovery=1.0)
  -> EngineState(thrust_N, gross_N, ram_drag_N, mass_flow, exhaust_velocity, fuel_flow)`.
  * pessimistic: Ve fixed at static; mdot scaled by density ratio only.
  * ram: corrected mass flow constant (mdot ∝ δt2/√θt2 with δt2 including inlet recovery);
    Ve from expansion of fixed nozzle-total/inlet-total pressure ratio and fixed
    T05/T02 rise derived from static data; convergent nozzle (choked → pressure thrust).
- Tests: static thrust = mdot·Ve (P350 ≈361 N); pessimistic P350 @ M1 SL ≈140 N (±10%);
  ram ≥ pessimistic; thrust decreases with altitude.

### T5 [x] geometry: components, config loader, wetted area, volumes (S)
Files: `geometry/body.py`, `geometry/wing.py`, `geometry/aircraft.py`, `geometry/airfoil.py`,
`configs/baseline.toml`, `tests/test_geometry.py`
- `Body`: length, radius control points (x/L, r) → PCHIP `radius(x)`; optional
  `sears_haack(length, volume|r_max)` and `von_karman(length, r_base)` constructors;
  `area(x)`, `volume()`, `wetted_area()`, `max_radius()`, `fineness()`.
- `Airfoil` thickness laws: `biconvex`, `diamond`, `naca4_sym` (t(x/c) normalised);
  `max_thickness_location`.
- `Wing` (also used for fin, with `vertical=True`): x_apex, y_root (0 for centreline),
  z, root_chord, tip_chord, semi_span, le_sweep_deg, t_c_root, t_c_tip, airfoil.
  Methods: `chord(y)`, `x_le(y)`, `thickness(x, y)` (0 outside planform),
  `planform_area()` (both halves if not vertical), `exposed_area(body)`, `mac()`,
  `x_mac_le()`, `wetted_area(body)` (≈2.02·exposed·(1+0.2 t/c)…document), `volume()`.
- `FlowThrough`: inlet_x, inlet_area, exit_x, exit_area; `area(x)` linear between,
  0 outside.
- `Aircraft`: body, wings: list[Wing] (named: "wing", "fin", optional "canard"),
  flow_through, engine_name, mass_items (list of (name, mass_kg, x, y, z)), ref_area,
  ref_length. `load_aircraft(path) -> Aircraft` from TOML (angles in deg, lengths in m).
- `triangulate(aircraft, n_u, n_v) -> (vertices (N,3), triangles (M,3))` closed watertight
  meshes per component (for STL/Cart3D export).
- baseline.toml values: body L=2.4, r_max=0.075, nose ogive to x≈0.6, constant to ~1.7,
  taper to r=0.036 at tail; wing apex x=1.55, root chord 0.70, tip chord 0.02,
  semi_span 0.41, sweep 60°, t/c 0.045 biconvex; fin apex x=1.95, root 0.40, tip 0.08,
  semi_span 0.25, sweep 55°, t/c 0.05; flow-through inlet x=0.0 area 2.713e-3,
  exit x=2.4 area 2.820e-3; ref_area 0.292; engine P350-PRO-S; mass items summing ≈22 kg
  (engine 2.89 @x=1.9, fuel 5.0 @1.2, structure 8.0 @1.3, avionics/servos 2.0 @0.8,
  battery 1.0 @0.7, landing skid 0.8 @1.4, fuel system 0.8 @1.6, inlet duct 0.8 @1.0,
  misc 0.7 @1.2).
- Tests: Sears-Haack volume/area exact; delta wing area = c·b/2 analytic; biconvex
  max t at 0.5c; wetted area of cylinder; TOML round-trip; mesh is closed (each edge
  shared by exactly two triangles) and its volume ≈ analytic within 1%.

---------------------------------------------------------------------------------------
## Wave 2 (needs T1, T2, T5)

### T6 [x] aero: area distributions + supersonic wave drag (S)
Files: `geometry/area.py`, `aero/wave_drag.py`, `tests/test_wave_drag.py`
- `mach_plane_area(aircraft, x0: ndarray, mach, theta) -> ndarray` external area cut by the
  Mach plane x = x0 + β(y cosθ + z sinθ), projected normal to x. Body via fine polar
  quadrature of radius; wings via analytic thickness strips along span (thin-surface
  assumption, see CLAUDE.md gotcha); minus FlowThrough area. M=1 → normal slices.
- `wave_drag_area(x, S) -> D/q [m²]` slender-body (von Kármán) via Eminton–Lord Fourier
  series, supports S(0)=0 and non-zero S(L) (base).
- `harris_wave_drag(aircraft, mach, n_theta=16, n_x=201) -> WaveDragResult(d_over_q,
  per_theta, x, S_theta)`; drag N = d_over_q·q.
- `sears_haack_area(length, volume, x)` and `sears_haack_drag(length, volume)` floor
  (D/q = 128V²/(πL⁴)) and `equivalent_sears_haack(aircraft)` comparison.
- Tests: Sears-Haack body → numeric D/q matches 128V²/(πL⁴) within 1%; von Kármán ogive
  analytic D/q = π r_b⁴·... (cite); wing-only area at M=1 equals ∫ t dy strip integral;
  baseline config wave drag at M=1.04 in plausible 50–400 N range (report the number).

### T4 [x] aero: skin friction + parasite build-up (H)
Files: `aero/friction.py`, `tests/test_friction.py`
- `cf_turbulent(Re, M)` Raymer 0.455/(log10 Re)^2.58/(1+0.144M²)^0.65; `cf_laminar` Blasius
  with compressibility; `cf_mixed(Re, M, x_transition_frac)`.
- Form factors (Raymer 12.30, 12.31): `ff_body(fineness)`, `ff_wing(t_c, x_tmax, M, sweep)`.
- `parasite_drag(aircraft, cond, interference=…) -> DragBreakdown` with per-component
  N and D/q; includes base drag (base area minus jet area, Cp_base fn of M), excrescence
  % (default 5%), skid/pitot misc items. `DragBreakdown` dataclass lives in `aero/types.py`
  (create it: components dict[str, float] N, q, total_N, d_over_q, to_cd(ref_area)).
- Tests: Cf at Re=1e7 M=0 ≈ 0.00296; FF body f=16 ≈1.05; baseline at M=0.95 SL
  plausible 120–350 N.

### T8 [x] mass: mass model, CG, inertia (H)
Files: `mass/model.py`, `tests/test_mass.py`
- `MassModel` from aircraft.mass_items + engine mass; total mass, CG (x,y,z), inertia about
  CG (point masses + optional distributed body/wing structure), `with_fuel_fraction(f)`
  for fuel burn CG travel, `check_limit()` vs 25 kg.
- `cg_shift_to_target(model, target_x, movable: list[str])` returns required moves.
- Tests: two-mass analytic CG; inertia parallel-axis; fuel burn monotone CG travel.

### T11 [x] cfd: quasi-1D Euler duct solver + inlet model (S)
Files: `cfd/quasi1d.py`, `propulsion/inlet.py`, `tests/test_quasi1d.py`, `tests/test_inlet.py`
- Finite-volume quasi-1D Euler (HLLC or Roe, MUSCL+minmod, explicit RK2 local
  time-stepping to steady state), given A(x), inflow total conditions, back pressure.
- Inlet: `pitot_inlet(cond, capture_area, engine_mass_flow) -> InletResult(recovery,
  mass_flow_ratio, spillage_drag_N, capture_streamtube_area)` with normal-shock recovery
  and simple spillage drag (additive drag estimate, cite method); `ideal_capture_area`.
- Tests: subsonic converging-diverging nozzle matches isentropic A/A*; normal shock in
  diverging section matches analytic shock position within 2 cells; mass conservation
  < 0.1%. Inlet: M1.0 recovery=1, M1.5 = 0.9298; 58 mm inlet spills at P350 flow M1.

### T12 [x] cfd: axisymmetric Euler solver for bodies of revolution (S)
Files: `cfd/axisym.py`, `cfd/grid.py`, `tests/test_axisym.py` (mark slow)
- Structured body-fitted grid generator (algebraic, clustering to wall) for a Body from
  T5 (or radius function), far field ~ 1–1.5 L out.
- 2D axisymmetric finite-volume Euler (HLLC/Roe, MUSCL, local time stepping, slip wall,
  supersonic/characteristic far field, supersonic outflow), Mach 1.05–3.
- Outputs surface Cp(x), pressure drag (forebody D/q), residual history.
- Tests: 10° and 15° half-angle cone at M=2 surface Cp within 5% of Taylor–Maccoll (T2);
  residual drop ≥ 3 orders; runtime < 60 s on coarse grid.

---------------------------------------------------------------------------------------
## Wave 3

### T7 [x] aero: transonic drag rise, lift, stability (S)
Files: `aero/transonic.py`, `aero/lift.py`, `aero/stability.py`, `aero/buildup.py`, tests.
- Drag-divergence via Korn equation (sweep-corrected) + Raymer transonic fairing: Mcr,
  M_DD, peak at ~M1.05 tied to `harris_wave_drag` at M≥1.05; smooth cubic-spline drag rise
  0.8 ≤ M ≤ 1.2; `wave_drag_vs_mach(aircraft, machs)`.
- Lift: DATCOM subsonic CLα (Helmbold/Polhamus), supersonic linear theory for delta
  (subsonic/supersonic LE), vortex lift (Polhamus) optional; induced drag K(M).
- Stability: aerodynamic centre vs Mach (≈25% MAC subsonic → ≈40–50% supersonic for
  delta, linear-theory based), neutral point incl. body (Munk) contribution, static margin
  with MassModel (T8).
- `drag_polar(aircraft, cond, CL)` and `total_drag(aircraft, cond, weight_N)` →
  DragBreakdown combining friction (T4), wave (T6/transonic), induced, inlet spillage (T11).
- Tests: Korn matches published example; CLα of delta AR=2 vs DATCOM; static margin sign.

### T9 [x] mission: performance + sizing (S)
Files: `mission/performance.py`, `mission/sizing.py`, `tests/test_mission.py`
- `thrust_drag_curve(aircraft, altitude, machs)`; `max_level_mach(aircraft, alt)` (root
  of T−D with model choice); specific excess power; `accelerate(aircraft, M_start,
  M_end, alt)` time/fuel/distance via ODE; dash endurance at M1 from fuel.
- `sizing_trade(base_aircraft, vary={"body_r_max":[...], "wing_area":[...], "engine":[...]})`
  → table rows (mass, CG margin, drag@M1, thrust@M1, margin N, ok flag) under 25 kg.
- Tests: synthetic constant-T/D cases analytic; monotonicity.

### T10 [x] optimize: area-rule body shaping (S)
Files: `optimize/area_rule.py`, `optimize/sweep.py`, `tests/test_optimize.py`
- Optimise body radius control points (selected range, e.g. aft third) to minimise
  harris wave drag at given Mach, subject to: r(x) ≥ envelope (engine dia + wall,
  tailpipe radius), fixed length, internal volume ≥ V_min, smoothness. SLSQP.
- `wing_position_sweep(aircraft, x_apex_values, mach)`.
- Output an updated Aircraft and before/after area curves.
- Tests: optimiser on body-only problem converges toward Sears-Haack drag (within 10%);
  constraints honoured.

### T13 [x] interop: exporters (H)
Files: `interop/openvsp.py`, `interop/su2.py`, `interop/cart3d.py`, `interop/stl.py`,
`interop/jsbsim.py`, tests.
- OpenVSP: generate a Python script using the `openvsp` API, **model in mm**, fuselage from
  radius stations, wing/fin, Line sub-surfaces for inflow/outflow at U=1.02 (Less) and
  U=5.98 (Greater), reference area set, wave-drag settings (M≈1.04, ≥100 slices) as
  comments/calls. Must not require openvsp installed to generate.
- SU2: config file for Euler/RANS (Mach, AoA, ref area/length, markers) + 2D axisymmetric
  mesh writer (.su2 native format) from `cfd/grid.py` grid.
- Cart3D `.tri` (ASCII) and STL (binary+ASCII) from `triangulate`.
- JSBSim: aircraft XML skeleton with mass/inertia (T8), engine thrust table vs Mach,
  drag table CD(Mach) from build-up.
- Tests: files parse (xml.etree, re-read tri/stl counts), su2 mesh element counts.

---------------------------------------------------------------------------------------
## Wave 4

### T14 [x] CLI + report + end-to-end (S)
Files: `cli.py`, `report/markdown.py`, `report/plots.py`, `tests/test_cli.py`,
`tests/test_end_to_end.py`, README.md
- `sonicrc analyze CONFIG [--mach M] [--alt H]` → drag breakdown, thrust, margin, CG/SM.
- `sonicrc area-rule CONFIG --mach 1.04` → wave drag + area curve CSV (+png if matplotlib).
- `sonicrc optimize CONFIG --out new.toml`; `sonicrc engines`; `sonicrc mission CONFIG`;
  `sonicrc export CONFIG --format vsp|su2|tri|stl|jsbsim --out DIR`; `sonicrc cfd ...`.
- Markdown report with tables. End-to-end test runs analyze on baseline.

---------------------------------------------------------------------------------------
## Decisions / review log
- T3: "ram" thrust model replaced by calibrated single-spool "cycle" model (fixed RPM, fixed
  T04). P350 @ M1 SL: pessimistic 140 N (floor), cycle 387 N (optimistic: nozzle area from
  continuity, no EGT/overspeed limit). Real value lies between — fixed-area nozzle
  matching is an open item.
- T8: baseline 22.0 kg, CG x=1.28 m (full) → 1.31 m (empty); ~0.6 m ahead of delta AC.
- T4: parasite @ SL M0.95 = 297 N (body 139, wing 100, fin 22, excr 13, base 23). Base Cp const −0.29 (TODO Mach fit); skid/pitot via misc_drag_area.
- T12: axisym Euler, cone M2 Cp err <0.2% vs Taylor–Maccoll, ~2 s. Forebody-only grid (no base/wake).
- T11: 58.8 mm inlet @ M1 SL, 0.65 kg/s: MFR 0.575, additive drag 66 N (no cowl-suction credit → pessimistic; T7 should apply lip-suction factor). Ideal capture dia 45–48 mm (pessimistic flow) / ~54 mm at cycle-model flow.
- Baseline config: nose changed to open pitot lip (r0=0.030) — pointed nose + nose inlet was inconsistent.
- T13: exporters compile/parse but OpenVSP API names, SU2 axisym options, JSBSim layout are
  unverified against the real tools (not installed) — verify before relying on them.
- T6: Harris wave drag converged (<0.2% n_x 401→801 at M1.04). Baseline SL: 488 N @M1.0, 325 N @M1.04, 337 N @M1.2; SH floor 85 N @M1.04. Area curve: flat plateau 0.6–1.7 m, wing hump over tapering body, cliff 2.2–2.4 m.
- T7: baseline total drag SL 22 kg: 373 N @M0.95, 495 N @M1.0, 693 N @M1.05 (peak). Wave
  term at M1.0 from Korn/Lock fairing = 158 N vs raw Harris normal-slice 488 N — treat as
  lower/upper bounds; report both. Thrust 140 (pess.)–387 (cycle) N → large deficit.
  CG 1.28 m vs NP 1.83–1.95 m: SM +116–143% MAC (very nose-heavy, untrimmable for a
  tailless delta) — matches design-note CG problem. Raymer base-drag fit coefficients
  recalled from memory: verify.
- T9: baseline max level Mach SL: 0.75 (pessimistic thrust) to 0.95 (cycle thrust, fairing
  drag). Thrust deficit at M1–1.05: 295 N best case, 726 N worst. 18-config sizing trade:
  none feasible. Structure-mass scaling in trade is assumed (wing 0.25 / body 0.5 fractions).
- T10 v1: baseline config infeasible (body tapers from 1.7 m but engine case at 1.65–2.0 needs
  r≥0.073). Envelope-clipped baseline 552 N @M1.04; SLSQP best 346 N (wing apex 1.35) —
  local optima. v2: reformulate as convex QP in S(x) (drag quadratic in Fourier coeffs).
- T14: `sonicrc analyze` 4 s; headline max level Mach 0.75–0.95, deficit at M1.0 108–726 N. Plot code untested (no matplotlib).
- T10 v2: convex QP (60 nodes, linearised Mach-plane Jacobian, 2 re-linearisations). Optimised wave drag @M1.04 SL: apex 1.35→296 N, 1.45→365, 1.55→385, 1.65→323; floors 113–131 N. Remaining gap to floor is the exposed-wing hump over the engine envelope — body can't neck where the engine is.

## Wave 5 — make it a design tool (2026-12-13, after v1)
- [x] T15 propulsion realism (Sonnet): fixed-area convergent nozzle in "cycle" model; multi-engine names ("2xP350-PRO-S").
- [x] T16 OpenVSP reconciliation (Sonnet): explain our 325 N / SH 85 N vs design-notes 143 N / 39 N at M1.04; docs/VALIDATION.md.
- [x] T17 design loop + trade map (Sonnet, after T15): `sonicrc design`, `sonicrc trade`, HTML report.
- [x] T18 plots (Haiku): planform/side view with CG/NP, drag breakdown, area compare, CFD field.

## Wave 6 (2026-12-13)
- [x] S1 multi-Mach area-rule optimisation: M1.0 wave 1099 → 302 N on the apex-1.35 design.
- [x] C1 inlet coupling: `inletlab couple` → `--thrust-table` installed thrust; baseline max Mach 0.79–0.80.
- [x] F1 frontier (`sonicrc frontier`): min-drag airframe per engine/alt. P350, V_to 30 m/s: best 5000 m,
  D/T 1.66. V_to 41 m/s (baseline wing): D/T 1.90 SL / 1.59 1500 m / 1.35 3000 m / ~1.09 5000 m.
  Friction dominates; closing needs reheat +35–90 % or large laminar fraction. P400/SW220 worse
  (heavier/larger) — to be re-checked against real P400 dimensions.
