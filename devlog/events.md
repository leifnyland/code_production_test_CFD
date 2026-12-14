# Lead decision log

Times are local (UTC−5), 2026-12-13. "→" marks a send-back to a worker.

| Time | Event | Who | Why it mattered |
|---|---|---|---|
| 16:45 | Repo scaffold, uv/py3.12, ruff+mypy+pytest gate, pre-commit hook, CI | lead | guardrails before any generated code |
| 16:48 | CLAUDE.md invariants + docs/PLAN.md (14 tasks, 4 waves, acceptance tests) | lead | specs are where the expensive model's tokens go |
| 16:50 | Wave 1 launched: T1, T2 (Haiku), T5 geometry contract (Sonnet) | lead | T5 is the shared interface → stronger model |
| 16:51 | T1 done; T3 engine launched (needs FlightCondition) | Haiku | dependency-ordered launch |
| 16:53 | T2 done; lead swapped local GAMMA for shared constant | lead | one-line fix cheaper than a send-back |
| 16:54 | **→ T3 rejected**: "ram" model 610 N at M1 SL (4× pessimistic, unphysical). Spec'd a calibrated single-spool cycle model | lead→Haiku | physics review caught a model error tests didn't |
| 16:54 | T5 done; Wave 2 launched: T4, T8 (Haiku); T6, T11, T12 (Sonnet) | lead | 5 workers in parallel on disjoint files |
| 16:56 | T3 v2: cycle model 387 N at M1 (≈1.07× static). Lead accepted: matches textbook turbojet ram behaviour; lead's own 150–280 N band was wrong. Replaced strict-xfail with bounded test | lead | worker refused to tune constants to hit a wrong target — good behaviour |
| 16:56 | Wave 1 + T8 committed | lead | |
| 16:57 | T4 committed (297 N parasite @ M0.95) | Haiku | |
| 16:58 | T12 committed (cone Cp <0.2% vs Taylor–Maccoll) | Sonnet | |
| 17:00 | T11 committed (ideal inlet 45–48 mm, matches design notes' ~50 mm) | Sonnet | |
| 17:00 | T13 exporters launched (Haiku) | lead | |
| 17:01 | T6 first pass: 379 N wave drag. Lead found baseline config error (pointed nose + nose inlet) and fixed it | lead | config error, not code error |
| 17:02 | **→ T6 sent back**: wave drag not grid-converged (0.00479/0.00455/0.00520 for n_x 201/401/801) | lead→Sonnet | convergence check by lead, not in worker's tests |
| 17:03 | T13 committed; exporter formats flagged unverified (no OpenVSP/SU2/JSBSim installed) | Haiku | |
| 17:03 | T6 v2: root cause = untilted stream-tube subtraction; converged to 0.1%. Committed with full gate | Sonnet | |
| 17:04 | Wave 3: T7 build-up, T10 optimiser (Sonnet) | lead | |
| 17:09 | T7 committed. Baseline 495–693 N near M1; CG 0.55 m ahead of NP | Sonnet | reproduces the design notes' CG problem independently |
| 17:13 | T9 committed. Max level Mach 0.75–0.95; none of 18 trade configs reach M1 | Sonnet | headline: thrust deficit 295–726 N |
| 17:15 | Human asked for devlog/ telemetry; lead wrote collect.py | lead | |
| 17:20 | **→ T10 sent back**: SLSQP stalls in local optima; lead re-posed body shaping as a convex QP (drag quadratic in Fourier coefficients of S(x), constraints linear) | lead→Sonnet | method choice by the expensive model, implementation by the cheaper one |
| 17:22 | T14 CLI/report/e2e launched in parallel (Sonnet) and committed: `sonicrc analyze` 4 s | Sonnet | |
| 17:45 | T10 v2 committed: optimised wave drag 296 N @ apex 1.35 (v1 346 N, infeasible baseline 325 N) | Sonnet | |
| 17:50 | Full gate + all slow tests green; PLAN complete (T1–T14) | lead | |
| 18:10 | Human: install matplotlib, generate plots; first plots render | lead | |
| 18:20 | Wave 5 launched: T15 engine (Sonnet), T16 OpenVSP reconcile (Sonnet), T18 plots (Haiku) | lead | |
| 18:30 | T16: notes' 143 N = body-only Harris (ours 133 N); wing adds ~150 N; 39 N floor = max-area SH formula | Sonnet | external cross-check without OpenVSP installed |
| 18:35 | T15: fixed-area nozzle → P350 M1 cycle thrust 387 → 227 N; multi-engine resolver | Sonnet | removed the optimistic-bound caveat |
| 18:40 | Human doubts twin engines; lead orders honest packaging in T17 | human→lead→Sonnet | |
| 18:50 | T17: twin P350 = 2.2× frontal area, 32.5 kg, worse margin → single engine only | Sonnet | human's intuition confirmed quantitatively |
| 18:55 | Repo restructured: apps/sonicrc, apps/inletlab; root = swarm testbed (uv workspace) | lead | human request |
| 19:00 | inletlab I1+I2 (Sonnet) in parallel; S1 multi-Mach optimiser (Sonnet) | lead | |
| 19:15 | **→ I1 sent back**: cone detachment used wedge limit (bug in sonicrc T2 code, missed since T2) | lead→Sonnet | cross-app reuse exposed a latent bug |
| 19:25 | I3 variable geometry: blow-in doors are the only worthwhile actuator | Sonnet | |
| 19:35 | S1: multi-point body M1.0 wave 1099 → 302 N | Sonnet | |
| 19:45 | I4 CLI; static-loss audit → open lip-suction double-count issue | Haiku | |
| 20:05 | C1 lip-suction + coupling committed (static installed 255–325 N) | Sonnet | |
| 20:20 | F1 frontier: friction dominates; P350 needs D/T≈1.1–1.9 closure; altitude helps; lead wired `sonicrc frontier` CLI | Sonnet/lead | key design finding |
