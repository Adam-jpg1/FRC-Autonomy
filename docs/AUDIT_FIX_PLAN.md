# Audit fix plan

Branch `audit-fixes`, created from `d358385` (the tip of
`claude/autonomy-planner-mono-viz`), as you chose. It is not pushed.
Baseline at `d358385`: **560 pytest tests, 27 decision scenarios**, all
passing. The audit's own baseline, `fe26bf4`, also re-checked: 336 / 26
passing.

Decisions you already made: build on the feature branch, and **write no
Java**. For C3, the robot side is a contract document only. "H8" is not
defined in the audit, so it is not planned.

## Reproductions, run before any change

| finding | at `fe26bf4` | at `d358385` (start of this branch) |
|---|---|---|
| C4 tag fix vs latest odometry | fused x 0.400 m behind | **still 0.400 m behind** (history is used only when the caller passes `measurement_time`; the audit's call form passes only `estimate.timestamp`) |
| C6 odometry reset | (2.91, 1.00), valid | invalid via the backward-clock path; no reason text; a forward-timestamp `resetPose()` jump is **not** detected |
| C7 wheel slip lockout | never valid again | re-anchors in 0.12 s (shove recovery) |
| C8 detector lockout | (to be reproduced as a test) | (to be reproduced as a test) |
| H1 exponential decay | dropped at 0.43 s unseen | **still dropped at 0.43 s** |
| H2 fuel pile | 1 observation | **still 1 observation** |

Every finding still gets a test under `tests/regression/` that reproduces
the audit's scenario. Where the feature branch already fixes it, the test
must fail at `fe26bf4` and pass here; I will run each one against the
`fe26bf4` worktree to show that, rather than claiming it.

## Existing tests that encode behaviour the audit changes (need your OK)

Rule 2 says to stop and explain, rather than edit these.

1. **H2: `tests/test_world_model.py::test_merging_is_transitive_across_a_chain`.**
   It asserts that three same-camera sightings 0.3 m apart merge into one.
   That is exactly the bug H2 describes (same-camera transitive chaining).
   Proposal: change it to two cameras with one-to-one matching, so it
   asserts the new rule: a chain does not merge transitively, and the same
   camera never merges.
2. **H2: `test_merged_position_is_pulled_toward_the_more_confident_sighting`.**
   It uses the default camera for both sightings, so after H2 they no longer
   merge. Proposal: give the second sighting `camera="cam1"`; the property
   it tests is unchanged.
3. **M9: decision scenario `pose_invalid_never_translates`** (it expects
   `omega_nonzero: True` with defaults) **and
   `tests/test_command_semantics.py::test_search_rotation_keeps_its_slew_limit_while_translation_is_inhibited`**
   (it relies on the default allowing rotation). With the M9 default of
   False, both fail. Proposal: set
   `allow_search_rotation_when_pose_invalid=True` explicitly in both. They
   test the rotation-allowed path, which still exists. Then add a scenario
   showing that the default is fully neutral.
4. **H1: `test_confidence_decays_as_a_track_gets_stale`** asserts a
   decayed confidence of 0.4–0.6 at half the timeout with linear decay. I
   expect it to keep passing; I will report it if it does not.

## Per finding

Each "test" names the new regression test that must fail first.

### Phase 2: pure logic

**C6: odometry discontinuity.**
- Files: `localization.py` (`update_odometry`, a reset helper shared with
  `_on_clock_reset`), and `config.py` (new
  `localization.max_robot_speed_mps` and
  `localization.odometry_jump_tolerance_m`).
- Test: `tests/regression/test_c6_odometry_reset.py` covers three cases:
  1. the audit repro with a backward clock, where the reason must mention
     the odometry reset;
  2. a forward-timestamp `resetPose()` jump;
  3. ordinary fast driving, which must not trigger a reset.
- Unsure: `max_robot_speed_mps` is a physical value. It will default to
  `None` = MUST INPUT, and the jump check then uses only the tolerance and
  warns in `--check`. Please confirm, or give me the speed cap.

**C7: re-anchor.** Already handled by shove recovery (`RecoveryStatus`,
`recovery_*` settings).
- Plan: add the audit repro, plus the "single outlier fix still rejected"
  test.
- The audit names `reanchor_min_fixes` (5), `reanchor_min_span_s` (0.5),
  `reanchor_agreement_m` (0.2) and `reanchor_agreement_rad` (5°). The branch
  already has equivalents named `recovery_*`. I will document the mapping in
  config rather than add a second mechanism. Say if you want the audit's
  names as aliases.

**C8: detector recovery.**
- Files: `inference_scheduler.py`, `detector.py`, `config.py`
  (`detector.recovery_probe_interval_s` = 1.0,
  `detector.reload_after_failures` = 20), and `app.py` (NT key
  `detector_recovery_attempts`).
- Test: `test_c8_detector_recovery.py`, with a fake model that fails 5
  times and then succeeds, run for 300 cycles. Also a reload test after 20
  failures.

**H1: linear confidence decay.**
- Files: `world_model.py`. Store `confidence_at_last_seen`, decay only when
  reading, and remove the write-back at line 533.
- Test: `test_h1_confidence_decay.py`, the audit repro: the track is
  reported until about 1.67 s.

**H2: no same-camera merging; density count.**
- Files: `world_model.py` (`merge_observations`: different cameras only,
  one-to-one greedy gated matching), `navigation.py` (pocket count from a
  density grid; `navigation.pocket_cell_m` = 0.25 in config), and
  `planning_navigator.py` if it reads pocket counts.
- Tests: `test_h2_fuel_pile.py` (10 balls, one camera → 10 observations),
  plus a pocket-count test with imperfect association.

**H3: teammates.** Already done on this branch. Every robot is ranged and
tracked, and `obstacle_robots()` / `collision_robots()` include teammates.
- Plan: add `WorldModel.all_robots()` as the documented name (an alias of
  `robots()`), add the `robots_field_x/y` NT keys, and add the regression
  test (a teammate is an obstacle in navigation).
- `opponents_field_*` keeps its meaning.

**L1–L4.**
- L1 (duplicate `_cameras_seen_healthy`) is already gone on this branch;
  the test is a source check.
- L2: `local_time_of_change` uses `is None` (`localization.py:262`).
- L3: separate detection-frame and AprilTag-frame latency keys in the NT
  diagnostics.
- L4: `_search` respects the search-rotation settings. The branch replaced
  `rotate_while_searching` with two settings; the test covers both.

**M6: short pose gaps.**
- Files: `app.py` (`_update_world`), `config.py`
  (`world_model.world_clear_after_invalid_s` = 0.5).
- Test: a 0.3 s gap keeps tracks and creates no new ones; a 0.8 s gap
  clears them.

**M9: search rotation off when the pose is invalid.** Change the default
to False in `config.py`. The test updates are listed above (they need your
OK).

### Phase 3: time

The branch already has `timing.py` with `PoseHistory` (interpolation along
the shortest arc, bounded window, extrapolation limit) and `ClockAligner`.
The audit asks for `frc_perception/pose_history.py`; I will make that a thin
module that re-exports `timing.PoseHistory`, and add the out-of-order insert
handling and the 50 ms extrapolation cap if they are missing.

- **C4:** `add_tag_estimate` defaults `measurement_time` to
  `estimate.timestamp`, and the rejection reason becomes
  `no_odometry_at_capture_time`. Test: the audit repro (< 0.02 m).
- **C5:** already projects with `estimator.pose_at(observation.timestamp)`.
  Plan: add the regression test (a stationary object seen during a turn),
  and drop the observation when there is no sample.
- **H6:** `nt_io.py` reads `Odometry/state` (`[x, y, theta, vx, vy, omega,
  gyro_yaw]`) with `readQueue()`, using each value's local `time`.
  - The old four-topic read stays behind
    `localization.legacy_odometry_topics = False`, with a deprecation
    warning.
  - `SimulatedNT` publishes `Odometry/state` samples.
  - Test: a burst of 3 queued samples gives 3 history entries, and x, y,
    theta and t are never mixed across samples.

### Phase 4: hardware truth

**C1: mono cameras.** The branch has `CameraConfig.is_mono`, a
`rover_mono` profile, and a `model_schema` of `legacy3` / `fuel_robot`.
- Add `CameraConfig.color: bool` and `CameraConfig.model: str`.
- Add `detector.robot_class_mode = "color" | "single"`. "single" means the
  classes are `fuel` and `robot`; I map it onto the existing `fuel_robot`
  schema and keep `model_schema` as a deprecated alias.
- `validate_config` FAILs when a mono camera with `use_for_objects=True`
  meets a detector whose classes include `bumper_red` / `bumper_blue`.
- Default camera list: two mono B0332 tag cameras plus one colour B0385
  object camera, with MUST INPUT mounts.
- Update the README, `DEPLOY_JETSON.md`, `camera.py` docstrings and
  `training/data.yaml` docs.
- Unsure: the `rover_mono` profile (one mono camera for both tags and
  objects) stays as a separate profile.

**H5: layout and constants.** The downloader on this branch already pins
the WPILib commit and requires `--variant`.
- I will verify its URLs against section 1 (tag `v2026.2.1`).
- Add `localization.apriltag.field_variant` to config and to
  `run.py --check`.
- Set `tag_size_m = 0.1651` and `fuel_diameter_m = 0.150`, citing manual
  sections 5.10 and 5.11.
- Make the width cross-check mandatory for fuel.
- No network access is used in tests; the URL check is a unit test on the
  constant strings.

**H7: airborne fuel and fuel in robots.**
- Files: `geometry.py` / `app.py` (new `RangeRejection` reasons
  `WIDTH_DISAGREES`, `INSIDE_ROBOT_BOX`, `UNCONFIRMED_GROUND_POSITION`) and
  `config.py`.
- One test per reason.

### Phase 5: NT bridge (Jetson side only)

**C2:**
- New `nt_bridge/` (Python 3.12, its own `pyproject.toml` pinning
  `pyntcore==2026.2.2`).
- `docs/IPC.md` defines the message format: **JSON** (stdlib on both
  sides; msgpack would add a dependency to the 3.10 process), with a 4-byte
  big-endian length prefix, version field `v: 1`, and one message per UDP
  datagram.
- `BridgeNT(NTBackend)` goes in `nt_io.py`.
- Clock offset: the minimum-gap reading out of 10, refreshed every few
  seconds, with an alarm on more than 1 ms of drift.
- Publishes `Vision/pose`, `Vision/goal`, `Vision/goal_reason`,
  `Vision/obstacles`, `Vision/heartbeat`, `Vision/perception_alive`, and
  the unchanged `Perception/*` table.
- `run.py --check` FAILs on `jetson_orin_nano_super` when neither ntcore
  nor the bridge is reachable.
- `VirtualController` is kept, off by default and marked deprecated.
- systemd units go in `deploy/`.
- Tests: the codec round trip, a localhost UDP loopback, the offset
  conversion with a fake `_now`, and an unreachable bridge giving an invalid
  pose and no goal.
- ntcore-dependent bridge code is tested with a fake ntcore. Cannot verify
  without hardware: the real roboRIO connection, and the offset accuracy.
- Name clash: `tools/live_bridge.py` (the laptop viewer) is unrelated. I
  will say so in its docstring.

**C3: contract only.** Write `docs/NT_CONTRACT.md`: every topic read and
published, with types, units, frames, rates and timestamp semantics, plus
the safety checks expected from the team's robot code. Every topic name
becomes a config value.

### Phase 6: navigation (C9, M5, M7)

The branch's `PlanningNavigator` already routes around configured static
geometry with A*, and has target-switch hysteresis.
- `field_obstacles.py` holds keep-out polygons for the 2026 HUBs, TOWERs
  and the BUMP/TRENCH regions as **labelled placeholders** (MUST INPUT;
  `--check` reports them). I will not take dimensions from drawings I
  cannot verify here.
- The legacy `Navigator` (reactive mode) gets the pocket penalty for a
  straight path through a keep-out, and goals inside a keep-out move to
  the nearest reachable point.
- `retarget_margin` / `retarget_cycles` are added to the legacy Navigator,
  mapped to the planner's existing hysteresis.
- **M7 is not defined in the audit.** Please tell me what it is.

### Phase 7: AprilTags (H4)

- Undistort corners with `cv2.undistortPoints`. I will measure it against
  whole-image undistortion on this container (not the Jetson) and say so.
- Multi-tag `solvePnP(SQPNP)` + `solvePnPRefineLM` per camera.
- Single tag: `IPPE_SQUARE` with an ambiguity ratio, a `max_ambiguity` of
  0.2, and a gyro-constrained choice.
- Std devs scale with distance² / tag count, coefficients in config.
- Pure-math helpers are tested with synthetic projected corners, without
  `pupil_apriltags`.

### Phase 8: performance and docs (M1–M4, M8)

- AprilTag thread, batched predict, TensorRT FP16 as the documented
  default (`imgsz=(416, 640)`), and one `.cpu().numpy()`.
- `scripts/benchmark_pipeline.py` reports p50 / p95 with the platform. No
  FPS claim unless measured, and none here is on a Jetson.
- M4: configurable capture backend (`opencv_v4l2` / GStreamer) and
  `capture_latency_offset_s`.
- M8: `robot_center_offset_m` and a bumper `ground_plane_z_m`.
- Docs plus a "Known limitations" section.

### Cross-cutting

- New test `tests/regression/test_pure_imports.py` imports `geometry`,
  `localization`, `world_model`, `navigation`, `alliance` and `timing` in a
  subprocess with `cv2`, `torch`, `ultralytics`, `ntcore` and
  `pupil_apriltags` blocked.
- Python 3.10 syntax in `frc_perception/` (no `match`, no `X | Y` at
  runtime in annotations without `from __future__`). I will add a CI-style
  check with `python3.10 -m py_compile` if a 3.10 interpreter is
  available; otherwise I will use an AST check for 3.11+ syntax.
- After each phase: pytest, `test_decisions.py --scenario all`,
  `run.py --check --no-camera-probe`, new scenarios (odometry reset,
  wheel-slip re-anchor, detector recovery, teammate avoidance, fuel pile),
  then a short report.
- One commit per finding, ID first, on `audit-fixes`, never pushed.
  Commits carry your author identity and no tool attribution.

## Open questions (section 6, plus the ones above)

1. Drivetrain: swerve, tank or mecanum? Earlier you said the practice rover
   is differential and cannot strafe. Is the competition robot swerve?
2. Does the robot code use a WPILib pose estimator, and which class?
3. Which cameras are mounted today (B0332 mono only?), and is a B0385
   colour camera available for objects?
4. PathPlanner in the robot project, and which version?
5. Field variant at your events: welded or AndyMark?
6. OK to change the four tests listed under "Existing tests that encode
   behaviour the audit changes"?
7. `max_robot_speed_mps`: MUST INPUT, or a value you give me?
8. What are M7 and H8?
