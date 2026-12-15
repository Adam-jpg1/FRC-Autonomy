# Continuous collection experiment

Branch collection-continuity extends 52bfae7, the last local Phase 3A.2 checkpoint. Stable integration is d451f45, experimental sweeps are ea4d3e5. The robot worktree started at 30d082b on c2ba38a. All eight existing patches remain intact. Patch 0009 (d2b1689) adds bounded recovery and execution reports only for local simulation with FRC_SIM_CONTINUITY=1. The real binding, watchdogs, virtual controller, intake, physics constants and autonomous chooser are unchanged. This is held teleop assist using the simulated team intake and synthetic camera boxes. No hardware, human drivers or scoring were tested.

## Recording audit

I matched the reviewed clip to main/distraction/trajectory, seed 133, start (6, 0.90, 0), camera seed 0. The original of this clip is the prior corridor implementation. Screen time includes playback offsets. I used recorded MapleSim tick differences for motion and host elapsed time for decisions.

| Screen interval | Verified observation and likely mechanism | Change and regression |
|---|---|---|
| 0–5 s | The initial goal (10.77, 2.09, 0.24 rad) changed to (10.78, 1.66, 0.10). At 2.92 physics seconds the center was (9.67, 1.65), below the group beginning at y=2.30. The heading estimate started at −0.236 versus +0.006 physical. Two pickups by then. Both the selected corridor and estimator transient contributed. | coverage_planner.evaluate scores lateral lip overlap, signed velocity and expected drift. Mirrored heading, lateral velocity and camera-offset tests exercise frame conventions. |
| 5–7 s | The next diagonal leg toward (6.80, 5.76) turned into the productive group. The count rose from 8 at 5.72 to 20 at 6.43 while translating near 1.9 m/s with heading 2.10 rad. | Preserve a supported leg and plan across unused evidence. test_adjacent_return_preview_has_no_duplicate_cell_credit. |
| 8–10 s | At 6.43 physics seconds PATHFIND had ended around 1.17 m short by odometry. Autopilot reported IDLE, JetsonDrive ENDED_SHORT. The goal stayed valid through heartbeat 298–358 and translation reached zero. The pose receiver retained childGoal after clearing child. With no goal change it kept requesting zero. Python held lane:658 until its four-second commitment expired at host 8.52. Sampled stationary ENDED_SHORT time was 1.708 s. Nothing indicates a wait for intake confirmation. | JetsonDrive.Follow permits one retry after a newer accepted heartbeat with positive speed limit. heldGoalAfterShortFinishRequiresOneFreshRetry failed before the change. Python checks the acknowledged endpoint, key and send time, then retires an exhausted or completed pass. |
| 10–13 s | At host 10.35 the planner switched from a southeast pass to lane:1127 facing northeast. There were zero live fuel tracks but 44 evidence cells. Two more changes preceded the next search. Cached fuel was present. The trace cannot establish how much remained physically reachable. | Bounded continuation evaluation, cooldown and masked second/third passes. test_remaining_strip_stays_available_after_sweep. |
| 13–15 s | Neutral search began at 11.77 with one track and 29 cells, then changed at 13.09 with no tracks and seven cells. The old fan had no selected useful pass. A separate warm recovery replay proved that a geometrically permissible strip could still fail A* at every endpoint. | Add sector directions outside the forward fan and check the inflated goal cell. test_recovery_strip_trims_coast_before_inflated_grid_wall. |
| 15–16.5 s | At 14.41 host seconds the robot was traveling through (9.4, 4.4) facing −2.1. At 15.28 it was at (8.7, 2.7) facing −2.0 and count increased from 23 to 39. Forward travel intersected the other concentration. | Evaluate whole passes across dense evidence, cap local service credit and leave through a checked exit. Counts are physical events, not the track count. |
| 17–20 s | At 16.74 the next corridor was selected with two tracks and 14 cells. At 17.85 the robot reached (11.7, 2.3), and by 18.29 (12.8, 2.1) with only one additional pickup. The old score lacked explicit marginal single-piece detour and terrain time. The exact displaced piece identity is unknown. | Compare turn and extra travel time against weak evidence, use terrain-weighted segment cost and include remaining spatial opportunities. test_single_behind_is_not_a_reversal_goal and the isolated fixture. |

The previous receiver had no per-command completion cause or requested module values. The old recording proves the persistent idle state after termination, not the internal PathPlanner termination condition. AutoBuilder uses a zero terminal velocity and Java applies the Jetson speed cap. A timed child can finish before physical arrival. The new code preserves that authority. An always-nonzero terminal velocity would be unsafe if no continuation arrived. Only the first approved endpoint is sent. The future polylines are forecasts, not a continuous Java spline.

## Execution and perception contract

The simulation camera projects physical objects into synthetic boxes. Capture-time localization and the world model transform them to blue-origin field coordinates. Robot +x faces the intake, +y points left and angular quantities use counterclockwise radians. The planner consumes tracks and measured field velocity. The camera and reporting code alone see simulator state. Planner proposals pass through normal route feasibility, braking, crossing, unseen-robot and invalid-pose gates before goal publication. Direct NT and the UDP bridge carry the same goal, validity, heartbeat, obstacle and speed-limit decision. Neither bridge nor replay owns actuation.

The optional /SmartDashboard/JetsonDrive/Execution double array contains heartbeat, state (0 released, 1 following, 2 arrived, 3 ended short, 4 exhausted), child starts, retries, goal x/y/yaw, remaining translation distance, chassis speed and accepted cap. Distances are meters, speed m/s. This is a single receiver snapshot, not simulation truth. Feedback is advisory only. A sample can retire a pass only if it matches one of at most 16 recent valid transmissions for the active key and endpoint, less than 200 ms old. Goal changes clear the association. Re-press or a genuinely new goal starts a new command lifecycle. Dashboard sampling can miss brief transitions. The receiver cannot observe a cleared path or guarantee actual progress from the mere existence of a child.

## Collection policy

Use --coverage to opt in. --trajectory reproduces the previous local rolling corridors. --trajectory --continuity isolates the receiver extension. --sweeps and --density select the historical policies. Without a policy flag the current launcher uses density selection and moving search. The baseline flags explicitly retain their historical search behavior.

CollectionConfig holds dimensions, opening, speed, latency, time and search limits. The 0.84 m opening has a 0.055 m reserve per side and sits 0.43 m forward. Each observed track adds bounded confidence to a 0.2 m cell and neighbors. Confidence decays, attenuates at estimated forward lip crossings and decays faster near other robots. Lost visibility alone is never a confirmed pickup. The policy considers a bounded set of angular sectors, including the prior direction, the measured velocity direction and lateral alternatives. A sliding 0.50 m service window avoids granting extra credit for crossing a fixed bin boundary. A 0.12 s drift estimate and lateral offset discount penalize grazing passes. Terrain-weighted travel, acceleration and turning enter the predicted time. Subsequent passes mask credited cells. The three-leg horizon is 4.5 s with three main candidates and a soft 5 ms expansion budget. A forecast is recomputed from the current observations. Future dynamic clearance must be checked again before execution.

The service assumption of seven pieces/s is uncalibrated. MapleSim uses a full-width roller and placeholder capacity of 60. It does not reproduce jams, actual usable intake width, or a measured density/speed curve. No feedback from simulated pickup counts goes to the planner. The planner does not yet estimate visibility-conditioned negative evidence, reliably associate displaced pieces, or provide continuous curved or serpentine execution.


## Reproducing the experiment

In Windows PowerShell install Ubuntu with `wsl --install -d Ubuntu-24.04` if necessary. Extract the archive, copy collection.bundle to your Ubuntu home directory and use a fresh Linux checkout. These commands assume GitHub read access, an existing Git identity for git am and first-run Maven access. I ran the Linux trials with cached WPILib dependencies, JDK 17 and Python 3.12. I did not test Windows installation.

```bash
sudo apt update
sudo apt install -y git openjdk-17-jdk python3-venv nodejs npm ffmpeg
mkdir -p ~/collection-test && cd ~/collection-test
git clone -b team-integration https://github.com/Adam-jpg1/FRC-Autonomy.git
git clone https://github.com/ronin7447/2026-rebuilt.git
cd FRC-Autonomy
git fetch ~/collection.bundle collection-continuity:collection-continuity
git switch collection-continuity
git -C ../2026-rebuilt worktree add --detach ../2026-rebuilt-sim c2ba38a0694f364879c63880ed584896c09a12b6
git -C ../2026-rebuilt-sim am "$PWD"/team_patches/*.patch
git worktree add --detach ../phase3a/original d451f45
git worktree add --detach ../phase3a/sweeps ea4d3e5
python3 -m venv nt_bridge/.venv
PY="$PWD/nt_bridge/.venv/bin/python"
"$PY" -m pip install numpy pytest pyntcore==2026.2.2
npm install --prefix ../browser playwright
export NODE_PATH="$(realpath ../browser/node_modules)"
../browser/node_modules/.bin/playwright install --with-deps chromium
TEAM="$(realpath ../2026-rebuilt-sim)"
for repo in . ../phase3a/original ../phase3a/sweeps; do
  (cd "$repo" && "$PY" scripts/sync_navgrid.py --team-repo "$TEAM" && "$PY" scripts/download_field_layout.py --variant welded)
done
(cd "$TEAM" && bash gradlew --console=plain assemble)
bench() {
  "$PY" scripts/sim/collection_trials.py --team "$TEAM" --original ../phase3a/original --sweeps ../phase3a/sweeps "$@"
}
bench --cases line dense wide --seeds 71 --seconds 8 --settle --out sim_output/controls
bench --cases distraction transition --seeds 133 --arms corridors retry coverage --seconds 20 --out sim_output/approach
bench --cases competing --seeds 97 --out sim_output/competing
bench --cases crowd isolated recovery mirror_left mirror_right --seeds 211 --arms corridors coverage --out sim_output/traffic
bench --cases recovery --seeds 211 --arms corridors coverage --settle --out sim_output/return
bench --cases wall corner wall_group --seeds 31 --arms coverage --settle --out sim_output/walls
bench --cases diagonal wall_line --seeds 407 --camera-seed 83 --sensor noise --station Red1 --settle --arms sweeps coverage --out sim_output/red
bench --cases sweep_release held_release drop freeze empty --seconds 4 --arms coverage --out sim_output/safety
bench --cases concentrations --seconds 31 --seeds 311 --settle --arms coverage --out sim_output/demo
d=sim_output/controls/dense-71
"$PY" scripts/sim/replay.py "$d/coverage/trial.json" --out "$d/coverage/replay.html" --compare "$d/sweeps" --physics-compare
node tools/inspector/collection_video.js "$d/coverage/comparison.html" dense.mp4 drive
node tools/inspector/collection_video.js sim_output/demo/concentrations-311/coverage/replay.html demo.mp4 drive
"$PY" scripts/sim/collection_report.py sim_output/controls/*/* > sim_output/control-report.json
explorer.exe "$(wslpath -w "$PWD/sim_output")"
```

Use a fresh output directory per batch. Keep the machine idle and run one Java process at a time. Keep each nonzero exit for diagnosis. Inspect results.jsonl as well as the process exit code. --settle repeats the reset after startup to reduce the initial heading transient. Compare only matched reset policies. --physics-duration stops on elapsed physics ticks under a host deadline. The robot, receiver, communication watchdogs and Python remain real-time processes. This is not a deterministic lockstep simulator. The qualification gate requires overall factor within 5% of unity and sampled one-second factors within 15% to catch stalls hidden by later catch-up. A passing gate does not guarantee every 4 ms callback was timely.

Extract the whole review folder. Open review/distraction/coverage/comparison.html to compare the reviewed approach, or review/demo/coverage/replay.html for the uninterrupted trial. The other comparisons use the same relative layout. Use Layers for estimated and actual intake geometry, coverage evidence and planned continuations. The after side represents the first coverage iteration. The recovery video deliberately retains its failed strategy. The recorded comparisons end at the shorter observed span and use 30 frames per simulated second. The wall-clock toggle is for diagnosis. Timing qualification and pass status are independent of whether a clip can be viewed.

## Results from the desktop

All counts below are physical simulated intake events. The first and revised coverage columns are separate trials. The revised runs include the grid and glancing fixes. Every row used matched settled starts, synthetic camera seed zero and 8 s requests. Counts include the entire recording. Measured rate uses the difference between first and last sampled ticks, typically 7.9–8.0 s, so it may differ slightly from count divided by eight.

| Scene and seed | Original | Sweeps | First coverage | Revised coverage | Revised pieces/s | Stationary time, first → revised |
|---|---:|---:|---:|---:|---:|---:|
| Line 71 | 3 | 3 | 6 | 6 | 0.75 | 2.63% → 1.25% |
| Dense 71 | 30 | 23 | 34 | 33 | 4.18 | 2.03% → 6.58% |
| Wide 71 | 6 | 14 | 16 | 13 | 1.65 | 5.06% → 2.08% |
| Recovery 211 | — | — | 10 | 33 | 4.18 | 39.62% → 0.81% |

The previous corridor implementation collected 17 in recovery. The failed coverage attempt kept proposing endpoints near y=7.11–7.15 that the inflated A* grid rejected for roughly three seconds. The correction shortens only the free coast beyond the supported strip until the endpoint passes the planner's clearance test. Recovery reached 33 in one repeat. Timing qualified on both attempts. The new result needs repetition. Wide still lost one against sweep in the repeat. Lower stationary time alone did not solve coverage. Sampled Java starts on the revised wide run rose from 12 to 24, with 15 observed goal threshold crossings. Next isolate child replacement and actual lateral error on each approach before adjusting commitment.

Other experiments are in trials.csv. Preserve the following distinctions when interpreting it.

* Cold starts at seed 71 produced 6/6/6 on line, 20/38/32 on dense and 8/7/11 on wide in original/sweep/first coverage order. Competing 97 produced 9/9/10. The sweep controls missed timing qualification. These runs illustrate startup sensitivity. Neither the historical 6/24/9 reference nor a favorable repeat provides a reliable baseline across reset protocols.
* Held-out noisy Red1 seed 407, camera seed 83, gave 10 → 12 on diagonal and 5 → 5 on wall line against sweep. The five initial qualified pairs including the three settled seed 71 fixtures are too few for a robust estimate. There are no ten-seed families or population confidence claims.
* Distraction 133 recorded 40 in the reviewed trial and 34 on reproduction with 3.296 s of stationary short termination. Retry alone produced 40 with no sampled stationary short finish but missed the timing gate. First coverage produced 43 of 44 by 9.792 s with zero such stationary intervals, 28 child starts and four observed retries. This resolves the observed failure in this run. It cannot rule out sub-sample stops or prove an 80% reduction in all avoidable waiting.
* Crowded 211 moved roughly 0.56 m cumulatively but failed the 0.15 m displacement assertion with 13 pickups. The earlier control recorded 12 outside timing limits. The candidate spent 82% stationary. Early PATHFIND low speed was followed by no_route:start_in_collision and negative predicted clearance. Keep this failure. A feasible pass through the traffic is unproven. The harness cannot infer avoidable contact from the collection count.
* Concentrations 311 collected 53/53 in about 11 s, then explored without fuel for 19.904 s. The entire observed 30.904 s yielded 1.715 pieces/s with 1.31% stationary. This finite inventory is not a match projection. The receiver reported 42 starts including eight retries. Frequent restarts and true progress under load still require work.

### Alignment and response

The nominal test compares the true front midpoint with the straight approach axis at the near edge. On cold mirrored starts the robot started at (5.975,3.795,−0.107) instead of (6,3.8,0). Both signed errors were about −0.30 m. After settling the reset, mirrored seed 71 yielded 15 each. Signed entry errors were −0.012/−0.083 m with heading errors −6.49°/+5.94°. The absolute median of 0.0475 m fits 10% of the assumed usable opening. Median heading error exceeds 5°. This small sample cannot rule out residual right bias. Dense and wide passes can aim away from the centroid. The revised line error was −0.005 m and 0.03°. Unit tests cover mirrored angles, lateral velocity and camera mounting offsets. The full angle matrix has not been run in physics. No calibration adjustment was applied solely from these observations.

On release, the harness saw idle in 40 ms. With a fresh stick after stopping, the separate coast wait was about 483 ms. Java read to DriverStation application took 0.065 ms, then 19.105 ms to default drive request on FPGA time. From stick publication on host time, observed speed crossed 0.08 m/s at 101 ms and 0.25 m/s at 201 ms. With stick held before release the two FPGA intervals were 0.121 and 79.096 ms. The 121 ms observed speed bound can include residual motion. The earlier 850 ms threshold result did not reproduce. There is no measured first wheel response or matched pristine driver trial to assign its precise cause. Bridge termination reached observed idle in 30 ms on one trial. Camera freeze and empty search passed. The manual and fault cases are single trials.

### Processing and clocks

On the two-core quota desktop, the long run advanced at 0.998×, with sampled one-second ratios 0.897–1.100 and standard deviation 0.034. Decision rate was 29.9 Hz. Navigation milliseconds at p50/p95/p99/max were 1.38/6.79/8.88/11.42. Candidate measurements were 3.41/5.66/6.34/8.29. The soft budget was hit 24 times in 363 candidate samples. Tick observation age p95 was 104 ms including publishing and sampling. Perception averaged 20% of one CPU and peaked at 51.5 MiB RSS across process sampling including startup. The robot JVM is excluded from this process estimate.

The offline horizon diagnostic replayed 103 recorded evidence sets with zero initial velocity and no actor feedback. The 2.5/3.5/4.5 s horizons yielded 3/21/33 multipass previews and p95 of 3.85/4.28/5.41 ms. Only 4.5 s produced third legs, in two samples. Its worst cost was 120.70 ms. The budget limits extra expansions and cannot preempt an in-flight evaluation or OS scheduling. Do not assume a hard deadline or extrapolate this profile to the Orin. The experiment remains opt-in.

### Failed attempts and wall refinement

Of 59 new attempts, 55 passed scenario checks and 42 passed both scenario and clock checks. Thirteen technically successful runs missed the timing gate. One cold reference recovery timed out waiting for a fresh post-reset decision. Crowded coverage failed the movement assertion. Wall and corner 31 each failed to collect in the first run. The archived original screen recording is separate from those attempts. Its average was 0.997× but its one-second windows ranged from 0.594 to 1.417×. That explains some unevenness without explaining away the measured zero-speed interval.

At about 1.83 s in the failed wall run, near (7.68, 0.68, −0.88), the hold check used remaining progress along the intake heading while the swerve translated along the wall. It released into search before reaching the contact point. The pose regression failed before the change. Projecting progress along the translation path preserved the glancing segment. On the rerun the wall piece was collected at 2.08 s. The group slipped from six to five, and the corner remains unresolved. These results support checking entry geometry separately from heading on every future pass.

The archive contains the original recovery regression and an extra comparison in review/recovery/corrected against the same earlier corridor control. The summary JSON files contain stationary intervals and per-trial statistics. The CSV contains flattened metrics, including the host path at recording time for provenance. The trials directory contains process logs, resource samples and run metadata where available. The long demonstration includes raw decisions. Review HTML embeds the inspector snapshots. Remaining raw working directories stay local.

### Regression evidence

The pristine Java checkout passed 123 of 126 tests. The eight-patch reference passed 131 of 134. All nine patches applied in order to a fresh c2ba38a worktree and reproduced tree 2c0db986395f61fc83addbd6508b57aeb5b248eb. It passed 132 of 135. Gradle reported failure on all three builds in FieldTargetsTest, RobustShotModelTest and ShotEvaluatorFixtureParityTest. The added short-completion regression passed after patch 0009. The Playwright physics check passed against regenerated inspector pages including the camera clip, orbit, linked comparisons and missing-trace fallback. Both timing and trajectory checks passed on current replays. All 27 offline scenarios passed.

Final local check used Python 3.10 for perception and Python 3.12 for NTCore. The commands were `PYTHON=/tmp/frc310/bin/python bash scripts/check.sh /tmp/frc312/bin/python` and `/tmp/frc310/bin/python test_decisions.py --scenario all`. The full run had 798 passes and three skips in 99.85 seconds. The independent real NTCore group passed all three tests and the loopback bridge smoke test passed. No live hardware was connected.

The main remaining work is to repeat matched wide and crowded runs, measure actual command replacement and wheel-level response, and check the signed clearance history against independent collision events. Preserve safety gating and opt-in activation until these are understood. The scenario matrix, repeated seed targets, contact statistics, real intake saturation, precise driver-response attribution and Jetson timing remain incomplete.
