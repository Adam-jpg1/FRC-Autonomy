# Team 7447 desktop simulation

## Setup

Use Linux, JDK 17, the team's Gradle 8.11 wrapper and GradleRIO 2026.2.1. The tested vendor set is Phoenix 26.1.2, PhotonLib v2026.3.2, PathPlanner 2026.1.2 and maple-sim 0.4.0-beta. Run these commands at the Jetson repository root with a sibling team checkout containing the base. Use new paths for new trials and worktrees.

```bash
git -C ../2026-rebuilt worktree add --detach ../7447-physics c2ba38a0694f364879c63880ed584896c09a12b6
git -C ../7447-physics am "$PWD"/team_patches/*.patch
python3.10 -m venv .venv
.venv/bin/python -m pip install numpy opencv-python-headless pytest
python3.12 -m venv nt_bridge/.venv
nt_bridge/.venv/bin/python -m pip install numpy pytest pyntcore==2026.2.2
.venv/bin/python scripts/sync_navgrid.py --team-repo ../7447-physics
.venv/bin/python scripts/download_field_layout.py --variant welded
nt_bridge/.venv/bin/python scripts/run_full_sim.py --team-repo ../7447-physics --perception-python "$PWD/.venv/bin/python" --fixture single --seconds 7 --manual --out sim_output/pickup
.venv/bin/python scripts/sim/replay.py sim_output/pickup/trial.json --out sim_output/pickup/replay.html
```

Open the generated HTML locally. Direct NT uses `--nt direct` with the 3.12 Python for both processes. The runner checks map parity, takes a local lock, starts headless simulateJava, verifies the session token and waits for actor, pose and field acknowledgments. It drives the team’s intake binding through left trigger axis 2. Every trial gets a new simulator process. Reserve loopback NT4 port 5810 and UDP ports 5820/5821. Run scripts/check.sh separately because it owns those UDP ports. For the Node browser test install Playwright and its matching Chromium revision as shown in CI.

Use `--fixture standard` for arena fuel, `--fixture empty` for stationary search and `--fixture wall --start 6 .7 0` for a difficult boundary case. The single fixture places a physical piece at (8, 3.8) and starts at (6, 3.8, 0). The wall case previously failed to collect and should stay visible. Use `--actors` with the SimRobots JSON array and `--seed` for actor RNG. The camera error model has its own config seed. A parked blocker trial adds `--blocked --actors '[{"role":"opponent","behavior":"parked","start":[7.3,3.8,0]}]'`. This asserts at most 20 cm displacement and no pickups. It is separate from a pickup trial.

Additional independent switches include `--blackout` for PhotonVision, `--freeze-at .4` for object camera, `--kill-bridge`, `--stall-bridge`, `--reset-moving`, `--no-intake`, `--no-assist`, `--manual` and `--auto BackFromCenterPrefill`. The auto case selects a real team routine, checks wheel motion, and switches to held teleop. It does not run an entire match. Use `--station Red1 --start 10.54 4.27 3.14159` on standard fuel for red. Run `python scripts/sim/summarize.py sim_output/*` to include successes and failures. The runner retains logs, command arguments, trial JSON and Linux perception process CPU/RSS samples. `--no-decision-log` disables only the decision recorder. AdvantageScope-style plan and track arrays are sampled from Perception/viz. The white trail is executed physical translation. Camera-derived tracks are filtered observations.

## What the model measures

One CTRE Notifier advances maple-sim every 4 ms with one substep, alongside a 20 ms Java scheduler. SimWorld synchronizes actor creation, pose changes, arena reset and snapshot reads with physics. The tested physics tick rate is reported against wall time. The initial direct test exposed concurrent modification in SimulatedBattery during actor registration. The synchronized setup fixes that race. PhotonVision observes the physical pose, while decision code consumes only the team's estimate. CameraSample is a simulation-only NT double array containing sequence, x, y, yaw, fuel count, fuel xyz triples and robot x/y/yaw/red quadruples. The NT value time supplies capture time in the host monotonic clock. A stalled feed cannot produce new exposures from old truth. NT publication time approximates acquisition, with bounded sampling and no interpolation. The truth array uses physical pieces and excludes decorative outpost drawing geometry.

|Source|Parameter|
|---|---|
|settings.json|63.5 kg, 0.86 × 0.84 m, friction coefficient 1.2, yaw inertia 6.883 kg·m², module offsets ±0.275/±0.287 m|
|TunerConstants|module offsets ±0.28575/±0.2794 m, wheel radius 0.05715 m, drive ratio 7.03125, steer ratio 26.0909, 4.94 m/s configured at 12 V, stator/supply limits 60/50 A drive and 40/40 A steer|
|Runtime body|dyn4j reported 7.6475166667 kg·m². The adapter derives inertia from the collision body. Resolve the module and inertia discrepancies against measurements.|
|Assumed|Kraken steer, full-width in-frame front intake, 60-piece capacity, 0.43 m nominal reach, camera latency and detection error, braking limit|
|Unknown|actual coast/brake curves, tread grip, sag under load, effective yaw inertia, steer model, usable intake width and extension, transfer, jam rate, hopper behavior and measured mechanism timing|

The map has 56 columns by 27 rows, 0.30 m cells, 605 blocked. The field in the file is 16.54 × 8.07 m, compared with the welded layout’s 16.541 × 8.069 m. X is the column and Y the row. Grid padding is outside the playable area. The simulator uses Arena2026Rebuilt(false) with solid hubs and flat bump surfaces. The navgrid cannot establish trench height or ramp contact. Roller-enabled intake increments the hopper on physical contact, de-duplicated by piece. The current adapter has no verified hopper-to-release, flight, scoring or jam model. Pickup rate is a short-trial extrapolation. FIRST’s season page linked the 2026 manual, but its file host returned HTTP 403. Match windows, inventory, alliance scoring and official timing remain unverified. [FIRST season materials](https://www.firstinspires.org/resources/library/frc/season-materials)

## Calibration and replay

PhotonVision owns APRILTAG_LEFT and APRILTAG_RIGHT. The B0332 mono and B0385 OV9782 color identifiers come from the profile and team notes. Verify labels on the hardware. The single object camera assumes a blank device path, XY at robot center, height 0.50 m, pitch 15 degrees down and horizontal FOV 70 degrees. Measure the lens, distortion, exposure timing and mounting before hardware use. Synthetic boxes bypass YOLO.

Run `python scripts/replay_detector.py frames --weights models/best.pt --out predictions.jsonl` with OpenCV, Ultralytics, PyTorch and a compatible model. This path reports image inference and freshness drops. No labeled camera recordings or trained weights were supplied. For synchronized trials use `python scripts/compare_sim_to_real.py --sim simulated.json --real measured.json --split held-out --maneuver braking`. Both files need rows with increasing t in seconds relative to the same command edge, optional truth and estimate triples, robot-relative speeds and pickup counts. Keep calibration and held-out runs disjoint. Repeat for straight acceleration, braking, spin, strafe and turns. The script excludes gaps above 100 ms and reports errors by channel. Physical truth requires independent instrumentation.
