# inletlab plan

Design point: P350-PRO-S (0.65 kg/s static, Ø136 mm), SL to 3 km, M 0–1.3, cruise target M1.0–1.05.
Inlet question for this aircraft: near M1 shock losses are small (normal-shock recovery 0.98 at
M1.3), so the design drivers are capture sizing vs spillage/additive drag, lip drag, engine
matching across the envelope (take-off needs more area than M1), and buzz/unstart margins.

## Wave I-1 (parallel)
- [x] I1 geometry + external compression (Sonnet) — geometry.py, shocks.py, tests/test_shocks.py.
  Pitot, AxiSpike (cone half-angle, spike tip x, cowl lip r, centrebody r), Ramp2D (ramp angles,
  width, cowl x/h). Per Mach: oblique/conical shock train + terminal normal shock, total recovery,
  shock-on-lip Mach, geometric MFR (shock vs cowl lip; Taylor–Maccoll ray for cones), sub-
  supersonic Mach (<1) handled as pitot. Tests: normal-shock recovery M1.3 = 0.9794; single 2D
  ramp shock-on-lip ⇒ MFR = 1; Oswatitsch optimum for 2-shock system; cone surface Mach vs
  NACA 1135; MIL-E-5008B reference recovery helper.
- [x] I2 diffuser, matching, drag (Sonnet) — diffuser.py, matching.py, drag.py, tests.
  Subsonic diffuser A(x) (throat → engine face), friction/expansion loss model; terminal-shock
  position from back pressure via sonicrc quasi-1D; modes critical/supercritical/subcritical;
  subcritical (buzz) stability limit; engine corrected-flow demand vs supply → operating point;
  additive (pre-entry) drag via momentum, cowl-lip suction/drag, spillage drag; installed thrust
  = net_thrust(recovery) − additive − cowl. Tests: additive = 0 at MFR 1; subsonic pitot
  additive drag analytic; quasi-1D shock position vs area-ratio solution.

## Wave I-2
- [x] I3 variable geometry (Sonnet, after I1+I2) — variable.py: parameterised variable inlet
  (spike/cowl translation, ramp angle, blow-in door area), schedule optimiser over Mach grid
  maximising installed thrust subject to buzz/unstart margins; actuator stroke; fixed vs
  variable gain table.
- [x] I4 CLI, plots, exports, configs (Haiku, after I3) — `inletlab analyze|map|schedule|export`,
  recovery/MFR maps, shock diagram, schedule plot, profile CSV + revolved STL, baseline config.

## Decisions / review log
- I1: send-back — sonicrc taylor_maccoll used the 2D wedge detachment limit for cones; fixed
  (cone_max_half_angle, 40.7° at M2 matches NACA 1135; TM 400→9 ms).
- I2: P350 pitot sized for M1 (54.7 mm): installed 194 N at M1.0 vs 227 uninstalled.
- I3: blow-in doors (7 cm², M≤0.6) +74/+51/+32 N at M0/0.3/0.6; spike translation no gain
  (throat-limited); fixed 12° spike +2–5 N at M1.1–1.3. Recommendation: fixed spike/pitot + doors.
- I4: static loss explained: M1-sized throat chokes at 0.57 kg/s (< 0.65 demand) → recovery 0.876.
  OPEN: additive/spillage at MFR>1 with lip suction 0 (−55 N static) likely double-counts the
  sharp-lip loss already in recovery; needs a lip-suction model (Seddon & Goldsmith ch. 4).
