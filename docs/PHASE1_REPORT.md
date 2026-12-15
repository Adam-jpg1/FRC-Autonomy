# Phase 1 report: execution architecture and responsiveness

Branch `phase1-execution-dev`, started from the verified checkpoint
`phase-1-execution` (e910728, tagged locally `phase1-checkpoint`).
Team-side changes are patches 0001–0016 in `team_patches/`, applied to
`ronin7447/2026-rebuilt` c2ba38a. Nothing was pushed to the team
repository, nothing was deployed and no hardware was used.

**Every result here is desktop simulation**: the team's real Java robot
code in WPILib simulation with MapleSim physics (4 ms physics step,
20 ms robot loop), the real Jetson Python pipeline, NT4 over localhost,
on a 4-core Linux host with a C1-only JVM (`--limited-jit`). Detections
come from the synthetic camera, not YOLO. Nothing here is a roboRIO,
Jetson, camera or drivetrain measurement.

## 1. Answer first

| Question | Answer |
|---|---|
| Does the robot accurately execute the motion the Jetson intends? | With the endpoint interface (A/B): no. With the bounded motion reference (C/D): yes, within 5–8 cm position p50 on every controlled fixture. |
| How much information was lost between Python and Java? | The endpoint interface carries a goal pose and a speed cap. Python's velocity, lateral component, angular velocity, timing and terminal speed were discarded; Java re-derived a path with PathPlanner/short alignment, ending at zero speed. |
| Was the endpoint interface a genuine bottleneck? | Yes for tracking: 3–6× larger position error, 28° vs 3° heading error while translating and rotating. Not for throughput on open-field collection, where the difference is within noise (section 6). |
| What caused command reconstruction? | `Follow` restarted `Autopilot.goTo` for any goal change above 1 cm or 1°, rebuilding a PathPlanner command (54–185 child starts per 3–5 s fixture). Rolling endpoints (B) roughly halved it but did not change tracking. |
| How much latency was removed? | Publication→request p95 was already about 20 ms (one robot loop) and stays so. The removed latency is the reconstruction stall: the largest request gap p99 fell from 579 ms (endpoint) to 60 ms (motion) on fixtures, and from about 40 ms to 22 ms p99 in live collection. |
| How much throughput was recovered? | None demonstrated. Motion is within noise on adjacent, wide and dense; slower by 0.1–0.2 s on line and left25 (significant); 7 pieces worse in the crowd. The 53-piece field is collected completely by both. |
| Does the drivetrain support independent translation and heading? | Yes with motion references: strafe, diagonal, rotate-while-translating and S-curves track with heading p50 ≤ 3° and cross-track p50 ≤ 4.6 cm. |
| Largest remaining limitation | Obstacle representation, not execution: robots are placed at the observed bumper face, not their centre, so both the planner and the Java veto underestimate their extent. Motion execution, which drives freely in any direction, exposes it (parked-blocker contact). |
| Verified in simulation | Everything in this report. |
| Needs hardware | Every latency, acceleration and takeover number; camera ranging; Java loop timing on a roboRIO; Jetson CPU/GPU budget. |
| Is Phase 1 ready for promotion? | **No.** The motion architecture is the right execution interface, but the parked-blocker and crowd results show it must not be enabled before the obstacle-extent defect is fixed. |
| Proceed to Phase 2? | Yes, with obstacle extent and blind-direction speed limits as the first items. Keep `ENABLE_MOTION_REFERENCE=false` until Phase 2 closes them. |

## 2. Architecture

Before (A, endpoint; B is the same with rolling, in-place goal updates):

```
camera → detector → world model → planner → follower (vx, vy, ω intent)
                                                │  intent discarded
                                                ▼
                         Jetson/Goal (Pose2d) + SpeedLimit + Heartbeat
                                                │  NT4 ≈ 10 ms
                                                ▼
 JetsonDrive.Follow ── goal changed >1 cm/1°? ──► rebuild Autopilot.goTo
        │                                         ├─ >0.75 m: PathPlanner pathfind (endVel 0)
        │                                         └─ ≤0.75 m: ShortRangeAutoAlign
        ▼
 collision veto (binary) → CTRE FieldCentric → modules → MapleSim
```

After (C/D, opt-in, `ENABLE_MOTION_REFERENCE=false` by default):

```
planner → follower (vx, vy, ω) ─► Jetson/MotionReference double[13]
          [ver, seq, frame, vx, vy, ω, x, y, θ, horizon ≤0.2 s,
           max_speed, max_accel, flags]   same NT stamp as Heartbeat
                                                │
 JetsonDrive (single owner, no child command)   ▼
   validate: version, seq == heartbeat, frame, horizon, limits,
             flags ∈ {0,1}, speed ≤ envelope, age ∈ [−20 ms, horizon]
   track p_ref + v·age: feedforward + bounded P correction (0.5 m/s)
   local limits 3.5 m/s, 4.5 m/s², 540°/s, 720°/s²
   collision veto scale → tracker continues from the vetoed request
        ▼
 CTRE FieldCentric → modules → MapleSim
```

Java keeps final authority: expiry, heartbeat, local acceleration and
speed limits, the collision veto and driver takeover all stay on the
robot. See `docs/RECEIVER_CONTRACT.md` for the packet contract.

## 3. What was changed in Phase 1

Jetson repository:
- `goal_output.motion_reference_packet`, publication in `app.py` and
  `nt_io.py` (motion topic published before the heartbeat), config in
  `JetsonOutputConfig` (off by default).
- Time-parameterized trajectory fixtures, closed-loop trajectory bench,
  scoring against r(t) and paired summaries (`scripts/sim/trajectory_*`).
- Live benchmark summaries, collection curves and all-pairs comparisons
  (`live_summary.py`, `collection_curve.py`, `collection_summary.py`).
- Inspector: fixture reference path attached to snapshots; motion
  execution labels in the execution panel.

Team patches:
- 0015: opt-in bounded holonomic motion reference (`MotionReference`,
  `JetsonDrive.executeMotion`), unit tests.
- 0016: strict flag validation, 20 ms clock-skew tolerance (a further
  future stamp still stops), tracker continues from the post-veto
  request. Three new tests failed before the fix and pass after it.
  One 0015 assertion (−10 ms stamp must stop) was moved to −50 ms
  because a 10 ms skew no longer stops by design.

## 4. Controlled trajectory tracking (original benchmark, 180/180 qualified)

Six time-parameterized fixtures from (8, 4, 0), 10 paired repetitions
per arm, randomized order. Error is measured against the reference
r(t) on the physics tick clock using simulation truth.

| Fixture | Endpoint pos p50 / p95 (m) | Motion pos p50 / p95 (m) | Δ p50 motion − endpoint [95 % CI] | Child command starts endpoint / motion |
|---|---|---|---|---|
| strafe_fast | 0.332 / 1.346 | 0.065 / 0.134 | −0.274 [−0.435, −0.170] | 54 / 0 |
| diagonal_fast | 0.307 / 1.207 | 0.053 / 0.132 | −0.254 [−0.316, −0.195] | 56.5 / 0 |
| rotate_translate (180° while translating) | 0.484 / 1.326 | 0.079 / 0.150 | −0.401 [−0.649, −0.368] | 56 / 0 |
| slalom (continuous lateral correction) | 0.141 / 0.568 | 0.054 / 0.162 | −0.089 [−0.111, −0.072] | 89 / 0 |
| corridor (adjacent passes, U-turn) | 0.247 / 0.710 | 0.081 / 0.203 | −0.164 [−0.270, −0.119] | 185 / 0 |
| stop_resume | 0.100 / 0.299 | 0.031 / 0.120 | −0.070 [−0.073, −0.062] | 65 / 0 |

Heading error p50 while rotating 180° and translating: 28.3° endpoint,
2.95° motion (p95 94° vs 8°). Cross-track p50 for motion ≤ 0.046 m in
all fixtures. Rolling (B) was not significantly different from endpoint
on any fixture. Targets met by motion: heading p50 < 5°, lateral
(cross-track) p50 < 5 cm.

The 18 controlled endpoint fixtures from the checkpoint
(`scripts/sim/motion_fixture.py`: forward, reverse, left, right,
diagonal, yaw90, yaw180, rolling, heading, position, moving, curve,
invalid, resume, reverse_step, lateral, adjacent, hold_heading) remain
available and were not re-measured for the motion arm. The six
time-parameterized fixtures above cover their motion content with
continuous references. Reference invalidation during execution is
covered by the Java unit tests (expiry, future stamp, bad flags) and by
the freeze and bridge-drop fault cases.

## 5. Latency

| Measure (trajectory fixtures) | Endpoint | Motion |
|---|---|---|
| Publication → Java drivetrain request p50 / p95 | 10.8 / 20.3 ms | 10.9 / 19.9 ms |
| Java poll → request p95 | – | 0.9 ms |
| Request gap p99 / max | 579 ms / 1.52 s | 60 ms / 100 ms |

Live collection, motion vs endpoint: publication → request p95 about
20 ms in both; request gap p99 22 ms vs 40 ms. Through the UDP bridge,
publication → request p95 23 ms (bridge forwarding adds about 4 ms).
Targets met: publication → request p95 < 40 ms; acceptance → request
p95 < 20 ms (0.9 ms).

The remaining 60–100 ms motion gaps are Java robot-loop overruns,
present in all arms. They are not the motion code: see section 9.

## 6. Collection throughput

### Original build (15 patches), 10 paired seeds per case

| Case | Endpoint pieces | Motion pieces | Δ pieces [95 % CI] | Δ t90 (s) |
|---|---|---|---|---|
| adjacent | 24 | 24 | 0 [−0.5, 0] | −0.16 [−1.45, +1.02] |
| dense | 37 | 37.5 | 0 [−2.5, +5.5] | – |
| wide | 14.5 | 17 | +1.5 [0, +4] | – |
| line | 6 | 6 | 0 | +0.10 [+0.07, +0.21] |
| left25 | 15 | 15 | 0 [−1, 0] | +0.21 [0.00, +0.38] |
| 53-piece field | 53 | 53 | 0 | t100 +3.24 [−4.92, +12.72], n=7 |

Line and left25 are slower with motion by 0.1–0.2 s. Cause (left25
seed 78, traced): the planner requested 2.5 m/s from rest; Java
executed it within 0.1 m/s, limited by 4.5 m/s². Endpoint execution
deviated from the plan and happened to sweep an extra piece. This is
the planner's intent being executed faithfully, not an execution
defect.

53-piece field (10 seeds): median completion endpoint 13.2 s, rolling
14.6 s, motion 17.2 s, with a very wide motion spread (7.3–30.3 s).
Motion reached 45 pieces first (5.8 s vs 6.7 s) and was stationary
0.6 % vs 2.0 % of the time, but spent a median 6.8 s searching for the
last pieces vs 2.0 s for endpoint. The fastest motion run (7.3 s, seed
311) beats the historical 11 s; the median does not. The tail is a
collection-strategy problem, recorded for Phase 3, and was not tuned.

### Corrected build (16 patches), kept separate

| Case | Seeds | Endpoint pieces | Motion pieces | Δ pieces [95 % CI] | Δ pieces/s |
|---|---|---|---|---|---|
| dense | 71–75 | 37 | 38 | +1 [−2, +6] | +2.47 [−0.44, +4.36] |
| left25 | 71–75 | 15 | 15 | 0 [−1, 0] | −1.07 [−2.64, −0.96] |
| line | 71–75 | 6 | 6 | 0 | −0.13 [−1.77, −0.06] |
| wide | 71–75 | 17 | 16 | −1 [−3, +6] | +0.06 [−0.38, +1.67] |
| crowd | 31–35 | 15 | 8 | −7 [−16, −2] | +0.43 [−1.93, +2.18] |
| 53-piece field | 311–313 | 53 | 53 | 0 [−1, 0] | −0.37 [−1.15, +1.03] |

The corrected build did not change the open-field picture. The crowd
deficit remains (section 8).

## 7. Driver takeover and fault injection (corrected build)

3 seeds per case, endpoint vs motion, all qualified except where noted.

| Case | Endpoint pass | Motion pass | Release → idle | Stick → 0.25 m/s |
|---|---|---|---|---|
| override | 3/3 | 3/3 | 40 / 40 ms | 141 / 121 ms |
| sweep_release | 3/3 | 3/3 | 20 / 40 ms | 141 / 141 ms |
| held_release | 3/3 | 3/3 | 20 / 40 ms | 81 / 121 ms |
| freeze (perception frozen) | 3/3 | 3/3 | – | – |
| dark (tag cameras off) | 3/3 | 3/3 | 20 / 20 ms | – |
| reset (odometry reset moving) | 3/3 | 3/3 | 20 / 20 ms | – |
| red alliance | 3/3 | 3/3 | 20 / 40 ms | – |
| bridge drop | 2/3 | 3/3 | cut → idle 36 / 49 ms | – |
| bridge stall 600 ms | 3/3 | 3/3 | 40 / 20 ms | – |
| parked blocker | 1/3 | 0/3 | – | – |

Times are endpoint / motion medians and are quantized by the 20 ms
loop. Driver takeover does not wait for any trajectory. The failed
endpoint bridge-drop run is a precondition failure (assist had already
ended). The parked blocker is a real safety failure, section 8.

## 8. Parked blocker and crowd: obstacle extent (promotion blocker)

Edge gap to a parked robot (oriented boxes, simulation truth): motion
−0.113 / +0.043 / −0.054 m, pushing it 0.31–0.36 m; endpoint +0.010 /
−0.012 / +0.230 m. The pre-0016 build also made contact. The parked
robot at (7.30, 3.80) was tracked at about (6.70, 3.70): tracks sit at
the observed bumper face, not the robot centre (audit item M8, never
implemented). Its 0.55 m disc ends about half a robot short of the far
side, so neither the Python planner nor the Java veto (which receives
the same `Jetson/Robots`) sees a conflict when approaching from there.
Motion execution reaches that side because it drives freely in any
direction, here at 3 m/s almost rear-first, outside the front camera's
view.

The crowd shows the same pattern: contact in both arms, deeper with
motion (−0.05 to −0.13 m vs −0.01 to −0.07 m). The fix belongs to
Phase 2 (dynamic obstacle representation) and is the first item there:
centre offset along the view ray, conservative unseen extent and speed
limits in uncovered directions. Details in `docs/NEXT_PHASES_NOTES.md`.

## 9. Drivetrain feasibility and loop timing

- Acceleration: 4.5 m/s² is a software choice in the team's Autopilot
  and PathPlanner settings. Simulated achievable: 5.6–5.9 m/s² below
  1 m/s, 3.3–3.6 m/s² at 2–3 m/s, braking 6.8 m/s². Theoretical
  current-limited about 9 m/s². Not changed; needs a real step test.
- The Java veto and Jetson stopping envelope assume 2 m/s² braking,
  about a third of simulated braking. Recorded for Phase 2.
- Loop overruns: about two per run in every arm. One per run (33 of 60
  motion runs) is a first-execution stall in the team's
  `AutoAimTurretCommand.execute` (median 23.6 ms, max 41 ms). The shot
  solver itself is ≤ 1.3 ms p95 in isolation under the same JVM flags.
  Aiming code was not changed; see the notes for mitigations.

## 10. Other scenarios

- Wall (pieces 0.16 m from the wall): endpoint 1 piece, motion 0. The
  robot centre path runs at y ≈ 0.72; reaching the pieces needs a
  wall-facing intake approach. Collection geometry, Phase 3.
- Corner (single piece at 0.16, 0.16): 0/15 in all arms. Phase 3.

## 11. Regression (corrected build)

| Suite | Result |
|---|---|
| Python 3.10 full suite | 859 passed, 2 skipped (the two ntcore suites, run below) |
| Python 3.12 real ntcore | 3/3 |
| Bridge smoke (`scripts/check.sh`) | passed |
| Focused execution, motion reference and trajectory fixture tests | 46/46 |
| Offline decisions (`test_decisions.py --scenario all`) | 27/27 |
| Offline demo in Chromium (`tests/test_offline_demo.py`) | 3/3 |
| Inspector physics check (corrected-build trials) | passed |
| Inspector clock check (motion and endpoint replays) | passed |
| Java pristine c2ba38a | 123/126 (FieldTargetsTest, RobustShotModelTest, ShotEvaluatorFixtureParityTest fail) |
| Java with patches 0001–0016 | 147/150, same three failures |
| Patch reapplication 0001–0016 on c2ba38a | clean; tree identical to the tested build (3a915f2) |

The inspector physics check requires a Java PathPlanner path in its
first assertion, which only the endpoint architecture produces; it was
run with an endpoint trial in that slot and a motion trial elsewhere.
A motion-specific inspector assertion is still to be added.

## 12. Reproduction

```bash
# Python regression (3.10 suite, 3.12 ntcore, bridge smoke)
PYTHON=<py3.10> scripts/check.sh <py3.12-with-pyntcore>
python test_decisions.py --scenario all

# Team integration
git -C <2026-rebuilt> worktree add --detach ../patched c2ba38a
git -C ../patched am <FRC-Autonomy>/team_patches/*.patch
(cd ../patched && ./gradlew test)   # 3 known failures

# Trajectory tracking, all three architectures
python scripts/sim/trajectory_bench.py --team-repo ../patched --out out/tbench --reps 10
python scripts/sim/trajectory_summary.py out/tbench/results.jsonl

# Live collection and faults
python scripts/sim/execution_bench.py --team ../patched --out out/live \
  --live line left25 wide dense adjacent --arms endpoint rolling motion --seeds 71 72 73 74 75 76 77 78 79 80
python scripts/sim/live_summary.py out/live/results.jsonl --markdown
python scripts/sim/collection_summary.py out/live/results.jsonl
python scripts/sim/execution_bench.py --team ../patched --out out/faults \
  --live override sweep_release held_release freeze dark reset red parked --arms endpoint motion --seeds 1 2 3
python scripts/sim/execution_bench.py --team ../patched --out out/bridge --nt bridge \
  --live drop stall --arms endpoint motion --seeds 1 2 3
```

Every trial folder contains `replay.html` (white inspector: Drive,
Field and Orbit views, 1× playback); `--video` also records
`replay.webm`. Comparisons:
`python scripts/sim/replay.py A/trial.json --out A/replay.html --compare B --physics-compare`.

## 13. Remaining limitations

- No hardware evidence of any kind.
- Motion references are faster to track but not yet safe to enable:
  obstacle extent (section 8) must be fixed first.
- Collection throughput was not improved; leftover search dominates the
  53-piece tail (Phase 3).
- Human-driver benchmark: the recorded-input path (`--driver-log`) was
  exercised end to end in this phase by the acceleration step trials
  (team teleop, real physics, identical start and fixture handling).
  The live `--gamepad` path needs an Xbox-compatible SDL controller
  visible inside Ubuntu; on Windows + WSL that means USB passthrough
  with usbipd-win, then `pip install pygame`. It could not be tested
  here (no device). The procedure is in `docs/EXECUTION_PHASE1.md`,
  "Human benchmark for WSL". No human trials were run and no claim
  about human drivers is made.
- Synthetic detections only; YOLO accuracy and Jetson timing unmeasured.
- Recordings and logs are kept outside the repository by policy.
