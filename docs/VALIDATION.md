# T16: Reconciliation with the OpenVSP study (M1.04, sea level, q = 76.7 kPa)

Config: `configs/design_notes.toml` (150 mm x 2.4 m body, 0.25 m^2 delta wing at 60 deg LE sweep and
4.5% t/c, no fin, inlet/exit 2713/2820 mm^2, Sref 0.292 m^2). The body profile (pitot nose, 0.6-1.7 m
cylinder, tail taper) is our baseline's; the notes do not give the profile. Wing x-position is unknown.

## Wave drag and Sears-Haack floor (N)

| Step | Wave | SH floor | Note |
|---|---|---|---|
| baseline.toml | 325 | 85 (volume) / 42 (max-area) | |
| Fin removed | 327 | | fin contributes about 0 |
| Wing swapped to 0.25 m^2 delta (= design_notes) | 283 | 80 / 43 | -44 N |
| Roll angle 0 only instead of averaging | 214 | | averaging adds +70 N |
| Wing removed (body minus stream tube) | 133 | 70 / 42 | notes: 143 |
| Flow-through not subtracted (body only) | 4431 | 108 | invalid, steps at the faces |
| Wing x_apex 0.6 / 1.0 / 1.3 / 1.54 m | 275 / 253 / 378 / 283 | | placement matters +-60 N |
| Notes (OpenVSP) | 143 | 39 | |

Sref (0.25 vs 0.292) does not change newtons, only C_D; q is the same at M1.04 sea level (using M1
q = 70.9 kPa would be -8%).

## Why the numbers differ

1. **Sears-Haack floor: definition, not geometry.** OpenVSP's 39 N is reproduced (42 N) by
   `4.5 pi Smax^2 / L^2 * q` with Smax = max net body area (pi*0.075^2 minus inlet = 0.0150 m^2). Our floor
   is the same-length, same-volume Sears-Haack (`128 V^2/(pi L^4)`, V = 0.029 m^3), which is the true
   lower bound and is about 2x larger. The "0.020 m^3 effective volume" is not a body-size difference. The
   two floors are not comparable; do not read 85 vs 39 as a model discrepancy.
2. **Wave drag: the wing.** Body minus stream tube gives 133 N, matching the notes' 143 N. Our model puts
   +150 N on the wing and wing-body interference. The wing alone (L = 0.66 m, V = 0.0047 m^3) has a
   slender-body floor of ~370 N at M=1 on its own, so a wing contribution near zero is not plausible from
   area-rule physics. Most likely the OpenVSP wave-drag set excluded the wing, or its slicing handled the
   thin wing differently. This could not be confirmed from the notes.
3. **Friction: form factors.** Pure Cf*Swet*q (body + wing, turbulent) is 234 N vs the notes' 230 N. Our
   290-310 N adds Raymer form factors (body 1.05, wing ~1.17), 5% excrescence and, in the total, 28 N of base
   drag. The notes' friction contains none of these.
4. Not factors: roll averaging (OpenVSP also rotates; unknown count), Sref, q, fin (about 0 N).

## Conclusion and what to trust

Our method is not the cause of the SH-floor gap (definition) or the friction gap (form factors, excrescence,
base). The wave-drag gap is the wing term (~150 N): geometry/settings in the OpenVSP run, not a numerical
error here (the 133 N body-only number agrees). Trust our ~283-325 N wave and ~300 N parasite total for
thrust-margin decisions; they are conservative, and the notes' 143 N likely omits the wing. Before relying on
either, re-run OpenVSP with the wing in the wave-drag set and compare against 283 N. Residual uncertainty:
body profile and wing position are assumed (+-60 N from wing position alone). No bug found in `src/`.
