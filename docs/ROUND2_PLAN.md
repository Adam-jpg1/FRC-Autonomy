# Round 2 plan: team integration and full physics simulation

Jetson repo: branch `team-integration`, created from `audit-fixes`
(`e213890` = `d358385` + the audit plan). Team repo: cloned at
`../2026-rebuilt`, with `main` at `c2ba38a`; the branch `jetson-sim` will be
created after approval. Nothing is pushed in either repo.

As you chose, Round 2 comes first and the first audit round comes later.
None of the audit fixes exist yet (`audit-fixes` holds only the plan). Where
Round 2 replaces an audit item, that is noted below. Items that do not
overlap stay queued:

- H1 (confidence decay)
- H2 (fuel pile)
- C8 (detector recovery)
- H7 (airborne fuel and fuel inside robots)
- M6 (short pose gaps)
- M9 (search rotation default)
- L1–L4
- H4 (AprilTag solving)
- M1–M4 and M8 (performance)
- the remaining docs

## What I verified before planning (no code written)

| item | finding |
|---|---|
| Team build at `c2ba38a`, unmodified | Compiles, but **`./gradlew build` FAILS with 3 of 126 tests failing**, before any change of mine (see the last section). |
| maple-sim vendordep URL | The JSON advertises `0.4.0-beta-obstacles-fix`. **That artifact does not exist** in either Maven repo it lists (404 for the pom and the jar). The newest published version is `0.4.0-beta`. |
| maple-sim `0.4.0-beta` contents (jar listed with javap) | Has `Arena2026Rebuilt` (constructors `()` and `(boolean)`), `RebuiltFuelOnField`, `RebuiltFuelOnFly`, `RebuiltHub`, `RebuiltOutpost`, `IntakeSimulation.OverTheBumperIntake(name, drive, width, extension, side, capacity)`, `SwerveDriveSimulation`, `SelfControlledSwerveDriveSimulation`, `SimulatedMotorController` and `getGamePiecesPosesByType`. |
| maple-sim CTRE integration | No CTRE class in the library. The `MapleSimSwerveDrivetrain` from maple-sim's docs is a file you copy into your project. I will copy it from the docs page for `0.4.0-beta` and check every CTRE call against Phoenix 6 `26.1.2`. |
| maple-sim opponent robots | No opponent class in `0.4.0-beta`. Scripted drivers will be built on `SelfControlledSwerveDriveSimulation`, as section 4.2.3 allows. |
| PhotonLib `v2026.3.2` | Has `VisionSystemSim`, `PhotonCameraSim`, `SimCameraProperties`, `VisionTargetSim` and `VideoSimUtil`. |
| Team navgrid | `deploy/pathplanner/navgrid.json`: 0.3 m nodes, a 56 × 27 grid, 605 blocked cells, field 16.54 × 8.07 m. |
| pyntcore 2026.2.2 | Wheel available for CPython 3.13 x86_64, so the direct laptop path works here. Python 3.11, 3.12 and 3.13 exist in the container; **there is no Python 3.10** (see the cross-cutting section). |
| CI | The Jetson repo has no CI. See open question 9. |

## Part A: Jetson-side compatibility

Every behaviour change starts with a failing test. Pure-math modules stay
importable with only numpy.

**A0 (needed for K1, K4, K5 and K10): the NT bridge, taken from audit C2,
cut down to what Round 2 needs.** pyntcore has no Python 3.10 wheel, so the
Jetson's perception process cannot read the team's topics without it.

- New `nt_bridge/` (Python 3.12, pins `pyntcore==2026.2.2`, installable
  with `uv`).
- Localhost UDP; JSON with a 4-byte big-endian length prefix and version
  `v: 1`. The format is documented in `docs/IPC.md`.
- `BridgeNT(NTBackend)` goes in `nt_io.py`. `NetworkTablesIO` (direct
  pyntcore) stays for laptops. Both share one topic map from config.
- Clock offset: `offset_us = ntcore._now() - monotonic*1e6`. Of 10 back-to-
  back readings it uses the one with the smallest gap, re-measures every
  few seconds, and alarms on more than 1 ms of drift.
- Replaces audit C2's `Vision/*` topics with `Jetson/*` (no root `Vision`
  table).
- Tests: codec round trip, a UDP loopback, the offset conversion with a fake
  `_now`, and an unreachable bridge giving an invalid pose and no goal.

**K1: the pose from `DriveState/Pose`.**
- Files: `nt_io.py`, `nt_bridge/`, `config.py` (`nt.topics.*`).
- Decode: `struct.unpack('<ddd', raw)`. In the bridge I will use wpimath's
  struct support only if `robotpy-wpimath` installs alongside pyntcore;
  otherwise the raw decode.
- The old `Odometry/*` reader stays behind `nt.legacy_odometry_topics`
  (default False). This replaces audit H6's `Odometry/state`.
- Test: decode a known 24-byte payload, and reject a wrong length. The
  sim-run check comes in phase 6.

**K2: localization `external` mode (the default).**
- Files: `localization.py` and `config.py` (`localization.mode =
  "external" | "fused" | "tags_only"`; the current behaviour becomes
  `fused`).
- In `external` mode the estimator publishes the team pose as-is. Tag fixes
  and shove recovery are bypassed, and validity comes from freshness and
  continuity only.
- This makes audit C4/C7 fixes bench-only (`fused` mode). They stay queued.
- Test: tag fixes never change the published pose in `external` mode.

**K3: default cameras.**
- One colour B0385 object camera (`use_for_objects=True`,
  `use_for_apriltags=False`, mount MUST INPUT). No Jetson tag cameras, and
  the B0332s are never opened.
- `run.py --check` WARNs on `use_for_apriltags=True` while the mode is
  `external`.
- The `rover_mono` and bench profiles stay as they are. This replaces
  audit C1's default camera list.
- Test: a config test.

**K4: timestamps from the NT value time.**
- Each sample takes ntcore's local `time`, converted with the bridge offset
  (bridge path) or ntcore's own `_now` (direct path).
- Freshness means new pose values arrived within
  `localization.external_pose_timeout_s`. This is a software threshold; I
  propose 0.1 s (12+ samples at 250 Hz, and 2 bridge cycles). Please
  confirm.
- `DriveState/Timestamp` is published as a diagnostic only.
- Tests: synthetic timestamps; a stale stream makes the pose invalid within
  the timeout.

**K5: subscription options.**
- `PubSubOptions(periodic=0.01, sendAll=True, pollStorage=64)`, drained
  with `readQueue()` into the pose history.
- The received pose rate is published as a diagnostic.
- Test: with a fake subscriber queue, 3 queued samples become 3 history
  entries. The real rate is reported in phase 6 (in simulation).

**K6: discontinuities.**
- Files: `localization.py` and `config.py`:
  - `max_robot_speed_mps = 6.2` (given in the task);
  - `pose_jump_tolerance_m`: 0.5 m (Phase 2 review; was proposed 0.25 m);
  - `pose_heading_jump_limit_rad`: proposed 0.35 (20°).

  The last two are software thresholds; please confirm them.
- On a reset: clear the pose history, then **move** every field-frame
  track by the old-to-new pose delta, for a re-seed and a new origin alike
  (Phase 2 review), so a false trigger is cheap. Tracks are cleared only
  when the delta cannot be computed. Every per-step correction (the step's
  departure from what the reported speeds predict) is logged, bounded, for
  retuning the thresholds in the sim.
- This replaces audit C6 in `external` mode.
- Tests:
  - an auto-start `resetPose` jump;
  - a `seedFieldCentric` heading jump;
  - a 0.15 m Kalman vision step that must **not** reset.
- Unsure: CTRE's Kalman can step more than 0.5 m after a long blind
  period. The sim run will measure the real step sizes before I finalize
  the tolerance.

**K7: robot speeds.** `DriveState/Speeds` is a ChassisSpeeds struct
(`<ddd` vx, vy, omega, robot-relative), rotated by the pose heading. It
feeds the Jetson's own-motion model (the follower and crossing timing).
- Test: rotation at 0°, 90° and 180°.

**K8: navgrid as static obstacles.**
- Files: `field_geometry.py`, `planner.py`, `config.py`
  (`navigation.navgrid_path`, which falls back to `field_geometry`).
- Blocked navgrid cells become static obstacles. The Jetson planner's cell
  size can differ, so a fine cell is blocked when any navgrid cell it
  overlaps is blocked (conservative).
- Unsure: whether PathPlanner 2026.1.2 inflates navgrid obstacles by the
  robot's size at runtime, or expects the grid to include it. I will read
  its pathfinding source for that version before choosing whether the
  Jetson adds its own inflation on top.
- Test: a blocked navgrid cell is blocked in the Jetson planner, and a free
  one is free (excluding inflation).

**K9: values from the team code.**
- Team 7447; field `welded`; robot 0.84 × 0.86 m; top speed 4.94 m/s;
  full stick 4.94 m/s and 6.283 rad/s; pathfinding 3.5 m/s and 4.5 m/s².
- Each value cites its source file (`TunerConstants.java`,
  `settings.json`, `Autopilot.java`) and loses its MUST INPUT marker.
- Test: `--check` shows them as PASS.

**K10: Option A outputs.**
- `Jetson/Goal` (Pose2d struct, `struct:Pose2d` type with its schema),
  `Jetson/GoalValid`, `Jetson/GoalReason`, `Jetson/Heartbeat` and
  `Jetson/Robots` (`[x0, y0, r0, …]`). All names come from config.
- To verify: pyntcore 2026.2.2's raw/struct publisher API, and how it
  publishes a struct schema without wpimath. I will read that version's
  docs before writing it.
- Tests: payload encoding, and the heartbeat advancing each cycle.

**K11: drive-through goals.**
- The goal is placed `drive_through_m` (0.5 m) past the pocket along the
  approach direction, clamped to the field and out of blocked navgrid
  cells.
- It is re-published only when it moves more than
  `goal_update_threshold_m` (0.5 m) or becomes invalid.
- Tests for both behaviours.

**K12: the virtual controller.**
- Stays disabled by default, documented as incompatible with the team's
  teleop.
- When enabled, it rotates field commands by 180° on red, and refuses
  translation below 0.741 m/s with a logged reason.
- Tests: the red rotation, and the deadband refusal.

## Part B: physics simulation

### Team repo, branch `jetson-sim`

B1–B6 and B8 are simulation-only code. B7 is the one opt-in change.

- **B1. maple-sim drivetrain.**
  - Vendordep: because of the missing artifact, the plan is a **local copy
    of `maple-sim.json` pinned to `0.4.0-beta`**. Needs your OK (open
    question 6).
  - A copy of maple-sim's CTRE adapter goes in `frc.robot.sim`, used
    instead of `startSimThread()` only when in simulation.
  - Mass 63.5 kg, MOI 6.883, bumper 0.84 × 0.86 m, wheel COF 1.2, Kraken
    X60, drive ratio 7.03125, 2.25 in wheels.
  - Steer ratio and module positions come from `TunerConstants`.
- **B2. Arena and fuel.** `Arena2026Rebuilt` with
  `placeGamePiecesOnField()`.
  - Intake: `OverTheBumperIntake` on the front. Its width (default = the
    bumper width), extension and capacity are **MUST INPUT**.
  - The intake runs while `IntakeSubsystem` is extended. I will find the
    team's real extension state when reading the subsystem.
  - Collected fuel is counted.
- **B3. Other robots.** 2 partners and 3 opponents as
  `SelfControlledSwerveDriveSimulation` bodies with alliance-coloured
  bumpers, running seeded scripts: waypoint loop, fuel chaser and defender.
- **B4. Vision sim.**
  - `VisionSystemSim` with `k2026RebuiltWelded`, and two `PhotonCameraSim`s
    named `APRILTAG_LEFT` / `APRILTAG_RIGHT`, using `ROBOT_TO_CAM1` /
    `ROBOT_TO_CAM2`.
  - Updated from the **physics ground-truth pose**.
  - 1280×800, 70° HFOV, 20 FPS, with latency mean and jitter in a sim
    config.
  - The team's `VisionSubsystem` is unchanged.
- **B5. `Sim/` ground truth.** `Sim/TruePose` (Pose2d struct), `Sim/Fuel`
  (flat `[x, y, z, …]`), `Sim/Robots` (`[x, y, heading, isRed, …]`),
  `Sim/Score` and `Sim/FuelCollected`.
- **B6. Sim harness.** `DriverStationSim` for enable/mode/alliance, driven
  by `Sim/Command/*` NT topics from the scenario runner, plus
  `Sim/HoldJetsonDrive`.
- **B7. Option A binding.**
  - Behind `Constants.Jetson.ENABLE_JETSON_DRIVE = false`. A trigger
    (placeholder button MUST INPUT, or `Sim/HoldJetsonDrive` in sim) runs
    `autopilot.goTo(goal)`.
  - It restarts on a goal change, and cancels on release, an invalid goal,
    or a heartbeat stalled for 200 ms.
  - Optional dynamic obstacles behind
    `Constants.Jetson.ENABLE_JETSON_OBSTACLES = false`.
- **B8. AdvantageScope layout** at `sim/advantagescope-layout.json`.

**Proof that competition behaviour is unchanged.** With the sim off and
both constants false:
- every change outside `frc.robot.sim` is either guarded or a constant
  check;
- I will diff the compiled `RobotContainer` against `c2ba38a`'s behaviour
  by reviewing the source and running the team's tests (same pass/fail set
  as `c2ba38a`);
- a unit test asserts the trigger binding is absent when the constant is
  false.

### Jetson repo

- **B9. `frc_perception/sim_camera.py`** (`camera.backend = "sim"`).
  - Detections are generated from `Sim/*` at a simulated capture time,
    through the configured colour-camera intrinsics and mount.
  - It models: FOV and image bounds, detection probability that falls with
    distance, occlusion by a depth test on projected boxes, box noise,
    misses, false positives and latency.
  - Hopper and airborne fuel are detected at the wrong floor position, and
    bumper classes follow alliance.
  - Ground truth stays inside this module only. A test fails if any other
    module imports or reads `Sim/`.
- **B10. Both NT paths.** Direct pyntcore and the bridge. The scenario
  runner can select either, and its smoke scenario uses the bridge (see
  open question 9 about CI).
- **B11. `docs/SIM_FUTURE.md`** plus a `camera.backend = "rendered"`
  placeholder that raises "not implemented".

### Scenario runner (`scripts/run_full_sim.py`)

- Builds and starts `./gradlew simulateJava` headless. The HALSim GUI
  extension is disabled for the run through the environment, not by editing
  `build.gradle`, if possible.
- Waits for NT, starts the bridge and perception against `127.0.0.1` with
  the sim camera, and drives the scenario through `Sim/Command/*`.
- Scenarios:
  - empty-field collection;
  - crowded neutral zone;
  - a defender;
  - auto reset, then Jetson drive;
  - red alliance;
  - latency and dropout stress.
- Metrics go to `sim_output/<scenario>/<seed>/metrics.json` plus a summary,
  as listed in section 4.4.
- `--compare A B` runs the same seeds against two Jetson commits, with
  paired differences.
- Every report says "in simulation".

## Phases (stop after each)

| phase | content | checks |
|---|---|---|
| 2 | A0 (bridge core), K1–K9 | Jetson pytest + `test_decisions.py` |
| 3 | K10–K12 | same |
| 4 | B1–B2: the robot drives in sim with the real teleop | team build (see the last section) |
| 5 | B3–B6 | same, plus the sim starts headless |
| 6 | B7 + B9: first closed loop, holding Jetson drive collects fuel | both |
| 7 | runner, metrics, compare, B8 layout | both |
| 8 | patch series, `docs/TEAM_INTEGRATION_PROPOSAL.md`, final report | both |

## Cross-cutting

- **Python 3.10 in `frc_perception/`.** No 3.10 interpreter is installed.
  I will try `uv python install 3.10` to compile-check. If it is not
  reachable, I will use an AST check for 3.11+ syntax and say so.
- **Pure-math import test** (numpy only, with `cv2`, `torch`, `ntcore` and
  `pupil_apriltags` blocked).
- Commits: one per item, ID first, author Adam Allam, no tool attribution,
  never pushed.
- Team-repo commits go on `jetson-sim` only. The patch series is exported
  with `git format-patch c2ba38a..jetson-sim`.

## Open questions

Section 7 of your task:

1. Which device runs PhotonVision? If it is the Jetson, I will measure its
   CPU use next to perception, in simulation, and on the real device only
   when you run it there.
2. Colour camera mount (position, tilt) and lens?
3. Controller button for Jetson drive? (Placeholder until the team
   decides.)
4. Intake width, extension and capacity, and where it sits on the robot?
5. Should `Jetson/Robots` feed PathPlanner's dynamic obstacles by default?
   (The plan defaults it to off.)

Raised by what I found:

6. **maple-sim version.** The published vendordep points at a missing
   artifact. OK to pin a local copy of the vendordep to `0.4.0-beta`, the
   newest published version?
7. **Team build baseline.** `c2ba38a` already fails 3 tests:
   - `FieldTargetsTest.hubAimPointsUseActualHubCenters`: expected 4.02844,
     got 4.572;
   - `RobustShotModelTest.closeRangeHubShotUsesDirectSweepAbovePolynomialDomain`;
   - `ShotEvaluatorFixtureParityTest.javaMatchesVersionedCalculatorFixtures`.

   All are shooter/field-target tests, and I will not touch them. Proposed
   acceptance in place of "`./gradlew build` passes": `./gradlew build -x
   test` passes, and `./gradlew test` fails **exactly** these 3 and nothing
   else. OK?
8. The thresholds proposed above: K4 pose timeout 0.1 s, K6 jump tolerance
   0.25 m and heading limit 20° (to be re-checked against the step sizes
   measured in simulation).
9. **CI.** The Jetson repo has no CI. Should I add a GitHub Actions
   workflow (pytest plus a bridge-path sim smoke test without the Java sim)?
   Or should "once per CI run" mean the runner's local check command?
10. The audit's open questions that Round 2 does not answer: the colour
    camera availability (B0385 today?), and M7/H8 (undefined in the
    audit).
