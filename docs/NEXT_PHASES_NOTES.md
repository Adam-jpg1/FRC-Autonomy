# Findings recorded during Phase 1 for later phases

Phase 1 changed execution only. Nothing below has been implemented. Every
number comes from the desktop MapleSim closed loop (simulation only).

## Phase 2: crowded-field navigation (Java collision veto)

`CommandSwerveDrivetrain.blockedDirection` is the last-resort veto applied
to every Jetson-assisted request (endpoint, rolling and motion paths).
Read-only review:

1. **Binary.** Any robot inside the swept corridor sets the translation
   scale to 0. There is no "slow to a speed that can still stop" mode.
2. **Long corridor.** Reach = `v·0.2 + v²/(2·2 m/s²) + 0.1`: 3.9 m at
   3.5 m/s. The 2 m/s² braking assumption is under half the 4.5 m/s²
   software limit and about a quarter of the current-limited estimate
   (see Phase 1 acceleration characterization). Half-width =
   0.601 m (own half-diagonal) + obstacle radius ≈ 1.2 m.
3. **No obstacle velocity.** Robots arrive as `(x, y, r)` triples. A robot
   driving away blocks exactly like one approaching, and a crossing robot is
   judged only where it is now.
4. **Stop–creep chatter.** After a veto the measured and requested speeds
   fall, the reach shrinks, a small request passes, the reach grows again.
   This produces many veto samples per stop and is the likely source of
   the reported 211–231 veto samples per crowded trial.
5. **Direction only.** `along <= 0` lets the robot back away, but a request
   with any forward component into the corridor is zeroed in full,
   including a mostly lateral escape.

Opportunities (to evaluate in Phase 2, with paired benchmarks):

* Replace the binary veto with a speed cap `v ≤ sqrt(2·a_brake·gap)` along
  the request, so motion degrades continuously.
* Send obstacle velocity (or the Jetson's predicted closest approach) and
  evaluate time-to-collision rather than current position.
* Use a calibrated braking deceleration instead of 2 m/s².
* Keep the Jetson planner responsible for avoidance; the Java veto stays
  as an independent, conservative last resort.

Motion-reference interaction (fixed in Phase 1, patch 0016): the tracker's
acceleration limiter now continues from the post-veto request, so releasing
a veto ramps instead of stepping.

## Phase 3: holonomic collection (leftover pieces)

Collection-curve metrics (`scripts/sim/collection_curve.py`,
`collection_summary.py`) on the 53-piece concentrations fixture, 10 seeds
per architecture:

* Time to 45 pieces: motion 5.8 s, endpoint 6.7 s, rolling 7.3 s
  (medians). Execution fidelity improves the bulk-collection phase.
* Search before the last pickup: motion 6.8 s, endpoint 2.0 s (medians).
  Completion time: motion median 17.2 s, range 7.3–30.3 s.
* The tail (90 % → 100 %) dominates completion time and its spread across
  seeds. In the slowest motion trial the last three pieces took 21 s.

Interpretation: with faithful execution the robot does exactly what the
collection planner asks, and the planner spends seconds hunting isolated
leftovers. The objective is productive throughput, not 100 % clearance:
an isolated piece is worth chasing only when its expected collection time
beats the next-best opportunity. Phase 3/4 should add an explicit
marginal-value rule (pieces per second of the best alternative versus the
cost of the leftover) and use persistent memory to collect leftovers
opportunistically on later passes. Collection strategy was frozen during
Phase 1 so these numbers isolate execution.

## Team code observation: turret timing (not changed)

Question investigated: does the team's aiming code cause drivetrain
control-loop overruns? Evidence (desktop simulation only, 4 cores shared
by physics, the robot program and the Jetson pipeline; not measured on a
roboRIO):

- In the 60 motion-arm trajectory trials, the scheduler's overrun
  breakdown was topped by `AutoAimTurretCommand.execute` in 33 runs, at
  most once per run (median 23.6 ms, max 41.1 ms). It never repeats
  within a run, which is the signature of a one-time first-execution cost
  (class loading, first JIT compilation, first creation of about 25
  SmartDashboard topics), not a steady per-loop cost.
- `RobustShotModel.solve` timed in isolation with the same C1-only JVM
  flags the simulator used (`-XX:TieredStopAtLevel=1 -XX:+UseSerialGC`),
  200 calls per case: p95 0.01–1.32 ms (worst: close hub shot, max
  12 ms once), cold first call 0.03–2.9 ms. With the default JIT: p95
  ≤ 0.65 ms, cold first call ≤ 5.1 ms. The solver grid search is not
  the 23–41 ms.
- Other robot-loop overruns (about 2 per run) report only
  `robotPeriodic()` at 13–32 ms without a scheduler breakdown, consistent
  with CPU contention on the desktop host rather than any one command.

Effect on driving: one stalled loop delays one drivetrain request by one
period. In the motion arm the largest request gap while following was
60 ms median, 100 ms max (`docs` Phase 1 latency tables). It does not
recur and does not reset any controller state.

Possible team-side mitigations, documented only (aiming behaviour is out
of scope and unchanged): call the aiming path once during `robotInit`
or disabled so class loading and topic creation happen before a match;
publish the per-loop diagnostic SmartDashboard keys at a lower rate. A
roboRIO measurement (the CommandScheduler overrun output in a driver
station log) is needed before acting on either.

## Drivetrain acceleration characterization (Phase 1)

Three different numbers, kept separate:

| Source | Value | Status |
|---|---|---|
| Theoretical, current limited (60 A stator, Kraken X60 Kt 0.0194 N·m/A, 7.03125:1, 2.25 in wheel, 4 modules, 63.5 kg) | about 9.0 m/s² | calculation only; supply limit and battery sag not modelled |
| Theoretical, traction (wheel COF 1.2) | about 11.8 m/s² | calculation only |
| Simulated achievable, Java + MapleSim, full stick from rest | 0→1 m/s about 5.6–5.9 m/s²; 1→2 m/s 3.8–4.2; 2→3 m/s 3.3–3.6; mean 0→2 m/s 4.6–4.9 | measured in simulation, 1 trial per axis (forward, left strafe) |
| Simulated braking, stick released at about 3.6 m/s | 6.8 m/s² mean (90 %→10 %), stops in 0.87–0.89 m | measured in simulation |
| Stick to first motion | 0.12–0.17 s | measured in simulation |
| Physically verified | none | needs a robot |

The 4.5 m/s² limit comes from the team's Autopilot / PathPlanner
constraints (`DEFAULT_CONSTRAINTS`, `settings.json`). It is a software
choice, not a drivetrain limit: below about 1.5 m/s the simulated
drivetrain can do more, above about 2 m/s the motor curve already limits
acceleration below 4.5 m/s². It was not changed. Raising it needs a
measured step test on the real robot (same procedure: full stick for
1 s in a clear lane, log `DriveState/Speeds`).

Braking is the more important finding for Phase 2: the Java collision
veto and the Jetson stopping envelope assume 2 m/s² of braking, about a
third of the simulated 6.8 m/s². That makes the veto reach (3.9 m at
3.5 m/s) much longer than the simulated stopping distance and is a
likely contributor to the crowded-field vetoes. It must be confirmed on
the robot (carpet, battery, current limits) before any change.

Reproduce: `scripts/run_full_sim.py --team-repo <team> --fixture empty
--driver-log <1 s full-stick capture> --start 5.8 2.0 0` (forward) or
`--start 8.27 1.0 0` (left strafe) `--sample-20ms --settle
--physics-duration --seconds 4 --nt direct --limited-jit --trace-execution`.

## Fault injection and driver takeover, corrected build (Phase 1)

Corrected build = team patches 0001–0016. Real Java + MapleSim loop,
3 seeds per case, endpoint vs motion. Desktop simulation only.

| Case | Endpoint pass | Motion pass | Release → idle (median) | Stick → 0.25 m/s (median) | Child command starts endpoint / motion |
|---|---|---|---|---|---|
| override (stick during assist) | 3/3 | 3/3 | 40 / 40 ms | 141 / 121 ms | 11–12 / 0 |
| sweep_release | 3/3 | 3/3 | 20 / 40 ms | 141 / 141 ms | 8–10 / 0 |
| held_release (stick held through release) | 3/3 | 3/3 | 20 / 40 ms | 81 / 121 ms | 9–10 / 0 |
| freeze (perception frozen at 0.4 s) | 3/3 | 3/3 | – | – | 1–2 / 0 |
| dark (tag cameras blacked out) | 3/3 | 3/3 | 20 / 20 ms | – | 11–12 / 0 |
| reset (odometry reset while moving) | 3/3 | 3/3 | 20 / 20 ms | – | 7–11 / 0 |
| red alliance | 3/3 | 3/3 | 20 / 40 ms | – | 9–10 / 0 |
| bridge drop (bridge killed) | 2/3 | 3/3 | cut → idle 36 / 49 ms | – | 1 / 0 |
| bridge stall (600 ms) | 3/3 | 3/3 | 40 / 20 ms | – | 8–10 / 0 |
| parked blocker | 1/3 | 0/3 | – | – | 13–20 / 0 |

Release and stick latencies are quantized by the 20 ms robot loop. The
failed endpoint bridge-drop run is a precondition failure (assist had
already ended before the bridge was killed), not a safety failure.

### Parked blocker: contact in both architectures (promotion blocker)

Edge-to-edge gap to the parked robot (oriented-box check on simulation
truth): motion −0.113 / +0.043 / −0.054 m (pushed it 0.36 and 0.31 m);
endpoint +0.010 / −0.012 / +0.230 m. The original motion build (0015,
before 0016) also made contact (−0.074 / −0.071 m), so 0016 did not
cause it.

Root cause: robot tracks are placed at the ranged bumper face, not the
robot centre (audit item M8, never implemented). The parked robot at
(7.30, 3.80) was tracked at about (6.70, 3.70), so the 0.55 m obstacle
disc ends near x = 7.25 while the real robot extends to about 7.72. The
Java veto receives the same positions through `Jetson/Robots` and does
not fire either. Motion execution makes it worse: the search intent
drove at 3 m/s almost rear-first (heading −2.0 rad, travel +1.95 rad),
approaching from the side the camera had not seen.

Phase 2 must, before any crowded-field tuning:
1. Offset bumper observations to the robot centre along the view ray
   (configurable robot depth, unknown-orientation inflation).
2. Represent unseen extent conservatively for tracks seen from one side.
3. Limit translation speed in directions the cameras do not cover, in
   proportion to how recently that space was observed.
