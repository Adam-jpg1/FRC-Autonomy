# Holonomic collection experiments

Local review only. The starting trees were FRC-Autonomy 802ddd9 and team d2b1689. The nine original patches remain intact. Patches 10 and 11 add simulator instrumentation and scheduled inventory. No drivetrain controller, assist activation, heartbeat, takeover or physical camera change is required. The new planning modes require explicit simulation flags. Keep the previous policy for deployment decisions.

## Where motion is decided

* The team profile already uses the holonomic follower. Robot +x is forward, +y left, positive yaw counterclockwise. Blue-origin field velocity rotated by negative yaw gives body velocity. The limiter considers actual translation. The old differential renderer and forward-only primitives do not describe this drive. The limitation in coverage_planner was tying the collection intake normal to each sampled travel ray. Java could already strafe toward an endpoint.
* Camera boxes project through calibrated pose assumptions to tracked field positions and the density memory. A square-on robot observation could report its near face as the center. The experimental profile accounts for face offset, uses the synthetic contact height and a conservative robot radius. The optional second synthetic camera faces aft. Its orientation and device index are assumptions. Simulator truth stays in the sensor adapter and evaluation tools.
* The bounded 4.5 s coverage search adds rays retaining chassis yaw while travelling diagonally. For a fixed yaw the cell must intersect the usable lip at positive inward velocity. Pure strafe gets no free pickup credit. For a point at (front, side) the body velocity is (vx − ω side, vy + ω front). The refinement also samples bearings from the lip and uses rotation in depletion estimates. This is a straight-leg approximation. MapleSim registers overlap with the running in-frame intake, deduplicates contacts and caps inventory at 60. It cannot validate directional acceptance, roller throughput or jams.
* The envelope uses module locations at ±11.25 and ±11 inches, nominal 4.94 m/s wheel speed and the team's 3.5 m/s, 4.5 m/s² planning limits. The 8 rad/s² angular assumption needs measurement. Combined module demand is a kinematic estimate. No steering-rate, current or traction guarantee follows from it.
* Predicted obstruction can add a lateral intermediate goal. Grid clearance, crossing checks, braking and Java veto remain authoritative. An inflated-zone escape can generate quadratic shortcut checks. Rejecting shortcuts with insufficient endpoint clearance reduced 236 segment checks to at most 38 on the regression path while retaining the route. Full trials still have long crowded cycles.
* Goal publication sends a pose and speed ceiling. JetsonDrive validates coherent decisions, can retry a short finish once, and replaces changed child goals at centimeter/degree scale. Autopilot chooses zero-end-speed PathPlanner or short alignment. Neither tracks the full Python proposal. Stable goal reuse and bounded turning anchors reduce some churn. Java retains all authority. No streaming velocity interface was added. The new request samples record controller demand before limiting and accepted translation after limiting, not measured wheel speed.

## Observations

A is coverage. B is stable with independent rays off. C is swerve. The second iteration compares forward and refined with the extra approach, rotation, search-memory and goal-hold changes in both. Dual adds the synthetic rear camera to refined. The CSV includes intermediate builds. Results are descriptive and use one seed per row unless indicated.

| Fixture and seed | A | B | C | Forward | Refined |
|---|---:|---:|---:|---:|---:|
| Left 0.75 m 71 |15|15|15| | |
| Right 0.75 m 73 |15| |15| | |
| Left and right 0.25 m 73, each |15| |15| | |
| Wide 71 |16|12|15|17|15|
| Adjacent 71 |24|24|24|18|20|
| Cross 211 |4|5|5| |5|
| Crowd 211 |14|14|14| |15 then 12|
| Red staggered 903, noise 18 |24| | |25|27|
| Wall 31 |1| |1| | |
| Corner 31 |0| |0| | |
| Blocked forward 453 |0| | | |0|
| Concentrations 311 |53| |53| | |
| Synthetic waves 517 |53| |54| | |

An earlier wide reference collected 17. Adjacent finished in 6.00/4.00/4.08 s for A/B/C. C chose zero independent legs there, so the earlier finish cannot be attributed to new yaw choices. On four offset runs median absolute entry error went from 9.7 to 6.5 cm and heading from 7.2 to 6.7 degrees. All four C lateral errors had negative sign. The heading target and evidence for symmetry remain outstanding. The 53-piece reference finished at 14.7 s versus 16.9 s for C. Neither reproduced the historical 11 s.

Synthetic waves introduce nine pieces initially and nine at each of 7, 17, 27, 37 and 48 seconds. The planner gets no schedule. The hopper is never unloaded. In 60 s A/C achieved 0.885/0.902 pickups per simulated second, 1.34/0.99% stationary, mean absolute lateral speed 0.676/0.723 m/s and 94/95 child starts. C selected independent yaw on 217 of 599 proposal cycles. C navigation p50/p95/p99/max was 1.60/5.99/8.11/32.05 ms at 0.999× physics speed. Process peak RSS was about 63 MiB. This desktop result excludes real inference. No sampled stationary valid ENDED_SHORT interval occurred on this pair. The paired clip ends at the last common clock sample, 59.90 s at 30 fps.

The separate 61 s run (seed 518) collected 54 by 49.9 s, with 1.31% stationary and 7.33 ms navigation p95. It includes exploration after depletion. The 517 C run measured 34.66 s diagonal, 10.20 s lateral and 40.09 s simultaneously rotating and translating. Categories overlap. Inferred peak module speed stayed below the nominal limit. Child initialization p50/p95/max was 124/233/7389 microseconds. Compatible goal stabilization cut crossing starts from 41 to 13 on one retry and 16 on another. The baseline had 19. The dynamic comparison shows no general reconstruction improvement.

## Failures and safety

* With five actors the matched 211 runs spent 77%, 94% and 56% stationary for A/B/C. A later refined run spent 95% stationary. Of 271 sampled assist requests 231 were vetoed by the Java collision check. No selected bypass appeared there. Navigation p95 was 79 ms despite the shortcut optimization. In a separate 453 blockage, 90/354 sampled requests were vetoed for A and 1/277 for refined. Refined selected bypass on 172 decisions and spent 34% stationary versus 80%. Neither collected. A reduction in vetoes is insufficient evidence of a safe bypass. Disc gaps can be negative and do not count physical contacts. No collision parity or avoidable deadlock claim is warranted.
* Offline gated association on crowd C matched 184 of 188 observations with two apparent actor switches. At 0.1/0.25/0.5/1/1.5/2 seconds, median position errors in meters were approximately 0.39/0.52/0.79/1.20/1.55/1.90 from extrapolation and 0.23/0.27/0.35/0.41/0.45/0.57 from holding. Nearest matching does not provide labeled identities. Keep the adaptive tracker and safety margins while investigating noisy velocities and association. A constant-position forecast can miss genuine crossings.
* A wall pickup took 1.90 s for A and 2.18 s for C. The corner piece at (0.16,0.16) cannot be reached with the existing center clearance of about 0.701 m per axis. Even a diagonal lip corner plus piece radius spans only about 0.676 m versus 0.765 m required. This proves a limit under the current clearance policy, not impossibility with all robot orientations.
* The behind fixture intersects structures and pieces disperse. All attempts failed including the initial duplicate camera index startup error. In open space the second camera cut time to first track from 3.50 to 0.024 host seconds but extended time to all 15 pickups from 10.6 to 14.2 simulation seconds. Sector age represents sampled search history, not a calibrated visibility map. No physical detector or rear camera was tested.
* Communication loss canceled assistance in about 30 ms in the drop test. Idle after release was about 20 ms. New versus already-held stick to observed motion took about 208/81 ms. These are distinct events and single samples. The old 850 ms observation wasn't reproduced.
* The experiment does not meet the throughput, command churn, qualification or crowded latency targets. Prioritize time-aligned traffic prediction and receiver veto replay, then test bounded compatible references against the same seeds. Additional headings, speeds, 10-seed blocks, calibrated camera occlusion, sustained compute, actual contact and full scheduler/bandwidth profiling remain open.

## Reproduction

Use the Linux/WSL setup in COLLECTION_CONTINUITY.md with holonomic.bundle and branch holonomic-collection in both fetch and switch commands. Use a fresh detached team worktree at c2ba38a0694f364879c63880ed584896c09a12b6 and apply all 11 patches once. Use the configured Python 3.12 environment for the following commands. Run one batch at a time. Failed assertions leave results in place and return nonzero.

```bash
batch() {
  local name="$1"
  shift
  "$PY" scripts/sim/collection_trials.py --team ../2026-rebuilt-sim \
    --original ../phase3a/original --sweeps ../phase3a/sweeps --out "sim_output/$name" "$@"
}
batch initial --cases left75 wide adjacent --arms coverage stable swerve --seeds 71 --settle
batch approach --cases right75 left25 right25 --arms coverage swerve --seeds 73 --settle
batch traffic --cases crowd cross --arms coverage stable swerve --seeds 211
batch walls --cases wall corner --arms coverage swerve --seeds 31 --settle
batch repeat --cases concentrations --arms coverage swerve --seeds 311 --settle --seconds 31
batch endurance --cases waves --arms coverage swerve --seeds 517 --settle --seconds 60
batch extra --cases waves --arms swerve --seeds 518 --settle --seconds 61
batch safety --cases parked drop freeze held_release sweep_release --arms swerve --seeds 71 --seconds 4
batch discovery --cases rear_open --arms refined dual --seeds 319 --settle --seconds 15
batch bypass --cases side_exit --arms coverage refined --seeds 453 --settle
batch instrument --cases crowd cross --arms refined --seeds 211
batch reevaluate --cases wide adjacent --arms refined forward --seeds 71 --settle
batch heldout --cases staggered --arms coverage forward refined --seeds 903 --station Red1 --sensor noise --camera-seed 18 --settle
"$PY" scripts/sim/swerve_report.py sim_output/initial/*/* > report.json
d=sim_output/initial/wide-71
"$PY" scripts/sim/replay.py "$d/swerve/trial.json" --out "$d/swerve/replay.html" --compare "$d/coverage" --physics-compare
node tools/inspector/collection_video.js "$d/swerve/comparison.html" comparison.mp4 field
```

For an already running perception PID use `python scripts/sim/jetson_profile.py PID result.json --seconds 60 --decisions LOG_DIR`. This samples Linux process statistics and reads tegrastats and power mode when installed. Only desktop process capture was checked here. Use the recorded processing stages alongside GPU, memory, thermal and cadence data on the target platform.

## Review package

The 60 attempts include early reproductions, ablations, negative controls and reruns. Fifty passed both the scenario and timing checks (83.3%). Nine completed but failed the scenario and one failed startup. No passing scenario failed timing. Timing checks require a monotone clock, overall 0.95–1.05× and rolling one-second windows of 0.85–1.15×. See trials.csv, per-batch results.jsonl and per-attempt reports. There is insufficient replication for confidence intervals. Open the extracted review/*/*/comparison.html files with their neighboring folders intact. For the 61 s Drive run see videos/uninterrupted.mp4 and extra/waves-518/swerve/replay.html. The recording contains 1,830 frames at 30 fps for 60.996 seconds of telemetry.

The pristine Java suite passed 123/126. The nine-, ten- and eleven-patch suites passed 132/135. Failures in FieldTargetsTest, RobustShotModelTest and ShotEvaluatorFixtureParityTest persisted. Reapplication from the reviewed base reconstructed tree cee871cad9443fe1ef1fd144b984954316e92c7a exactly. The updated inspector passed the physics, comparison, clock and swerve browser checks. The intermediate Python run failed the adjacent-return preview test under load. The regression now exercises both sides of the time budget with controlled local clocks and preserves the non-duplication check.

The final run passed 812 Python tests with three skipped. All three separate real NTCore tests and the bridge smoke test passed, as did 27 offline scenarios. Run PYTHON=/path/to/python3.10 bash scripts/check.sh "$PY" and python3.10 test_decisions.py --scenario all. Short-finish idle remains detectable on the failed corner test (184 ms A and 100 ms C).
