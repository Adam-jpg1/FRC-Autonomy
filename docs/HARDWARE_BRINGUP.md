# Hardware bring-up: what you must supply, and how to test it

Everything in this repository that depends on the physical rover or robot is
marked `MUST INPUT` in `frc_perception/config.py`. `python run.py --profile
<profile> --check` lists the values still missing. Nothing was measured while
writing this code. The defaults are placeholders that either keep the robot
safe (e.g. pose INVALID means no translation) or are obviously wrong (e.g.
mount height 0), so they will not pass for real numbers.

Profiles (`--profile` on `run.py` and every script, or `FRC_PROFILE=`):

| profile | cameras | drive | field geometry |
|---|---|---|---|
| `frc_dual_color` (default, unchanged) | cam0 + cam1, colour | holonomic | `data/fields/rebuilt_2026_competition.json` (perimeter only, unverified) |
| `frc_single_color` | cam0 colour; cam1 declared but **disabled** (ignored by preflight and runtime) | holonomic | same |
| `rover_mono` | cam0, one black-and-white camera | differential | `data/fields/practice_synthetic.json` (**synthetic**) |

## 1. Measurements still needed

| # | What | Where it goes | How to get it | Rover | FRC robot |
|---|---|---|---|---|---|
| 1 | Camera SKU and a supported mode (fourcc, width, height, fps) | `CameraConfig.width/height/fps/fourcc` | `v4l2-ctl -d <path> --list-formats-ext`, then `scripts/camera_preview.py` prints the **negotiated** format and whether frames are mono | needed | needed |
| 2 | Persistent device path | `CameraConfig.device_path` | `python scripts/camera_preview.py --list` | needed | needed (×2) |
| 3 | Intrinsics + distortion **at the capture resolution** | `fx, fy, cx, cy, dist_coeffs, calibration_width/height` | `scripts/calibrate_intrinsics.py` (chessboard, measured square size) | needed | needed |
| 4 | Camera mount x, y, z (m) and pitch/yaw/roll (deg) | `mount_*_m`, `pitch_deg/yaw_deg/roll_deg` | tape measure + inclinometer. An explicit `0.0` counts as measured; `None` means missing | needed | needed |
| 5 | Exposure-to-receive latency (s) | `exposure_latency_s` | §4 below | recommended | recommended |
| 6 | Distance correction | `distance_poly` | `scripts/calibrate_distance.py` against tape-measured positions | needed | needed |
| 7 | Bumper-bottom height above the floor | `ranging.class_contact_height_m` (robot / bumper classes) | measure real robots; elevated bumpers make ground-contact ranging read long otherwise | needed if other robots are present | needed |
| 8 | Drivetrain type | `navigation.drive_profile` | can it strafe? `differential` never sends left_x | confirm `differential` | confirm `holonomic` |
| 9 | Robot footprint radius (half the bumpered diagonal) | `navigation.own_robot_radius_m` | tape measure | needed | needed |
| 10 | Other-robot radius | `navigation.opponent_radius_m` | tape measure a typical robot | needed | needed |
| 11 | Safe speed / turn-rate caps | `navigation.max_speed_mps`, `max_omega_radps` | choose; start low | needed | needed |
| 12 | Acceleration and **measured braking deceleration** | `navigation.max_accel_mps2`, `max_decel_mps2` | drive at cap, release, measure stopping distance d: `decel = v²/(2d)` | needed | needed |
| 13 | Stick → velocity scale and sign conventions | `controller.full_scale_speed_mps`, `full_scale_omega_radps`, `field_oriented_drive` | robot **on blocks**: command known sticks, measure wheel speed and direction | needed | needed |
| 14 | Motor receiver: gate, heartbeat expiry, override | the robot project | implement `docs/RECEIVER_CONTRACT.md` and publish `VirtualControllerFeedback` | needed | needed |
| 15 | NT server | `networktables.team_number` or `server_override` | team number / bench IP | needed | needed |
| 16 | Practice-area geometry and the taped goal | copy `data/fields/practice_synthetic.json` | tape-measure walls, obstacles and the taped goal | needed | n/a |
| 17 | Competition static structures | `data/fields/rebuilt_2026_competition.json` | official FIRST field drawings (record sheet numbers in `source`) | n/a | needed |
| 18 | AprilTag layout variant (welded / AndyMark) | `scripts/download_field_layout.py --variant ...` | ask the event | optional | needed |
| 19 | Trained weights + schema | `detector.model_path`, `detector.model_schema` | `training/` (`fuel_robot` for mono) | needed | needed |
| 20 | Possession sensor and mechanism bindings | `MechanismConfig` | real sensor key + buttons; actuation stays OFF until both exist | needed to score | needed to score |
| 21 | Verified field geometry before autonomous driving | `verified: true` in the field JSON (after measuring), or `navigation.allow_unverified_geometry` for simulation only | until then the final command is forced to zero with `geometry_unverified` / `no_field_geometry`; read-only views still work | needed | needed |
| 22 | Ramp / bump crossing speed | `navigation.terrain_crossing_speed_mps = {"bump": <m/s>}` plus a `terrain` zone in the field JSON | drive the rover over the bump at increasing speed on a tether; record the highest safe speed. **No value = impassable** (the planner routes around or reports `no_route`) | if the area has one | needed (REBUILT bumps) |
| 23 | Robot detection position noise (σ, m) at typical range | `world_model.measurement_noise_robot_m` (0.05 assumed) | park a robot at tape-measured spots 1–5 m away, record 30 s of `Perception/viz` tracks, take the standard deviation | needed | needed |
| 24 | Reliable robot detection range | `world_model.view_clear_range_m` (5.0 assumed) | walk a robot away until detections drop out | needed | needed |
| 25 | Timed-crossing planning time on the Jetson | `navigation.planning_deadline_s` | run `crossing_scenarios.py` on the Jetson; read p95 / max and missed deadlines | needed | needed |
| 26 | How fast another robot can move while out of our view | `navigation.unseen_robot_speed_mps` (1.0 assumed) and `unseen_guard_max_reach_m` (1.2) | an assumption about OTHER robots, not a measurement of ours: practice-field robots vs. FRC robots (> 4 m/s) differ; set it for the venue. Too low = the guard misses; too high = the rover waits more | needed | needed |
| 27 | Camera horizontal field of view actually delivered | `cameras[].horizontal_fov_deg` (70 assumed) | measure on the real lens at the negotiated resolution; the unseen-robot guard's look angle (`unseen_look_half_angle_rad`, 0.45) must stay inside it | needed | needed |
| 28 | How hard another robot can accelerate (and reverse) while out of our view | `navigation.unseen_robot_accel_mps2` (3.0 assumed) | an assumption about OTHER robots: from match video or a tethered test of a practice robot, take the largest speed change per second. Sets how fast a lost robot's plausible area grows in the risk policy | needed | needed |
| 29 | Our command-to-motion latency | `navigation.unseen_guard_latency_s` (0.10 assumed) | log the Jetson publish time of a stick step and the first encoder change on the rover (receiver feedback + odometry); take the p95 | needed | needed |
| 30 | Our braking deceleration (already row "acceleration and braking") used for the stopping envelope | `navigation.max_decel_mps2` | measured stopping distance from the speed cap; the "Why are we still stopped?" overlay and the risk policy both use it | needed | needed |
| 31 | Practice AprilTag size and surveyed pose | `localization.apriltag.tag_size_m`; a practice tag layout JSON (`field_layout_path`) | caliper on the printed square; tape measure x, y, z and facing in the practice frame. A mis-surveyed tag cannot be told from a shove (`docs/SHOVE_RECOVERY.md`) | needed | from the official layout |
| 32 | Tag pose noise at 1, 2, 3 m and normal odometry drift | `localization.recovery_agree_m/_rad`, `recovery_trigger_m/_rad`, `recovery_max_tag_distance_m` | garage test in `docs/SHOVE_RECOVERY.md` (drive disabled): 30 s parked per range, one lap for drift | needed | needed |
| 33 | Shove recovery accepted on the real rover | -- | garage test: slide A → B with drive disabled; FUSED must move to B and stay there for 30 s | needed | needed |
| 34 | Range at which an EMPTY spot is reliably seen empty | `world_model.view_clear_range_m` (5.0 assumed) and `navigation.viewpoint_range_m` (4.5, must stay below it) | park a robot at 3, 4, 5, 6 m: the farthest range with no missed detections over 30 s. The reachable-viewpoint option drives to within this range to check a gap | needed | needed |
| 35 | Accepting the parked-robot residual risk | `navigation.unseen_guard_parked`, `unseen_guard_parked_recheck_s` (6 s) | a policy choice, not a measurement: after one look finds a parked robot still parked, the rover does not look again for 6 s; if it starts moving while out of view in that window, the rover reacts only when it sees it | decide | decide |

## 2. Mono camera: preview and calibration

```bash
python scripts/camera_preview.py --list
python scripts/camera_preview.py --profile rover_mono --camera cam0
python scripts/camera_preview.py --profile rover_mono --camera cam0 --no-window --seconds 10
```

The preview prints the frame array (`2-D mono`, `1-channel`, `gray in 3
channels`, or real colour) and the negotiated fourcc and size. A
three-channel stream whose channels are identical is reported as MONO
content. If the size differs from the calibration size it warns you.

```bash
python scripts/calibrate_intrinsics.py --profile rover_mono --camera cam0 --board 9x6 --square-size 0.025
```

Use your measured square size. Calibrate at the size you will **run** at;
the script warns if the camera gave a different size than configured, and
`run.py --check` FAILs if calibration and capture sizes disagree. Then:

```bash
python run.py --profile rover_mono --check
```

## 3. Receiver first, on blocks

Implement the receiver contract (`docs/RECEIVER_CONTRACT.md`) in the robot
project. With the robot on blocks:

1. With the Jetson stopped, the receiver must report `gate = heartbeat_stale`
   and apply nothing.
2. Run `python scripts/goal_trial.py --profile rover_mono` (read-only). The
   receiver must still apply nothing, because `enabled` is false.
3. Pull the deadman/override: the driver's sticks win immediately.

Only `VirtualControllerFeedback` echoing our heartbeat makes the inspector
show **applied** values. "Requested" and "published" are not proof anything
moved.

## 4. Camera latency (optional but recommended)

Point the camera at a phone or monitor showing a millisecond clock. Save a
snapshot from `camera_preview.py` (`s`), and record the Jetson's monotonic
time when the frame arrived (the preview prints the frame age). The latency
is arrival time minus the clock in the picture; average 20 samples. Until
this is set, frames are stamped with their receive time and carry an
explicit uncertainty of one frame period plus `max_receive_latency_s`.

## 5. Taped-goal trial

1. Tape a cross on the floor and measure its position and the desired
   heading in the same frame as your practice-map file. Enter it as the
   `taped_goal` pose, or pass `--goal X,Y,HEADING_DEG`.
2. Rehearse offline: `python scripts/goal_trial.py --sim`
3. Read-only on the rover (nothing is commanded; watch the plan):
   ```bash
   python scripts/goal_trial.py --profile rover_mono
   python tools/live_bridge.py --team <team>        # on the laptop
   ```
4. Driving, deadman in hand, with a low speed cap:
   ```bash
   python scripts/goal_trial.py --profile rover_mono --enable-drive --max-speed 0.3
   ```
5. When it stops, tape-measure the rover's centre and heading and type them
   in (or pass `--measured X,Y,HEADING_DEG`). `trial_summary.json` stores
   both the odometry-reported error and the tape-measured error. **Only the
   tape-measured number shows where the rover went.**
6. Replay it: `python -m tools.inspector.build logs/goal_trials/<run> -o trial.html`

## 6. Shove-recovery garage test (drive disabled)

One measured practice tag and two taped floor marks, A and B. Slide the rover
from A to B by hand with the drive output disabled, and check that the
estimate moves to B and stays there across later odometry updates:

```bash
python scripts/verify_localization.py --profile rover_mono
```

The full procedure, pass criteria and the measurements to supply are in
`docs/SHOVE_RECOVERY.md`.
