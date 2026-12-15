# Phase 3A experiments

The checkpoint branch checkpoint-phase3-ea4d3e5 preserves the Phase 3 tip. The original integration is d451f45, the sweep reference is ea4d3e5 and the adaptive candidate lives on phase3a. All three execute the team robot in held teleop simulation. The field grid must be synchronized in each checkout.

## Playback evidence

The old 25 fps line and wall recordings measured 12.04 and 17.24 s. Their host sample windows measured 7.989 and 7.993 s. Their observed MapleSim tick spans measured 8.124 and 7.692 s. The old recorder let Chromium capture navigation, startup and wall-time playback. The inspector used host decision timestamps and discarded frame delays above 250 ms. The videos lack a per-frame browser timing log, so individual stall durations cannot be attributed retrospectively. The original wall pickup itself occurred at host time 7.52 s. The crowded seed 31 reference advanced only 3.184 physics seconds.

The new recorder requests one inspector rendering per 1/30 physics second, then encodes the completed frames. Nearest preceding decision governs each frame. Pose interpolation uses successive valid nearby estimates, shortest-angle rotation and a 150 ms maximum gap. The clock selector switches between the sampled physics timeline and host diagnostic playback. Raw decisions and events retain host timestamps. The encoded line and wall recordings measure 8.133 and 7.700 s at constant 30 fps. Both round up to the next frame.

## Trial clocks

Host t is monotonic elapsed time since assist request. Each physics tick follows one maple-sim update, nominally 4 ms. Physics time in the video starts at the first observed tick. The inspector maps between pairs of host receipt times and tick counts by piecewise linear interpolation. NT batching limits that estimate. Java drive-state timestamp and NT client microseconds are recorded separately. Camera capture and decision monotonic stamps remain available in the decision logs. FPGA event stamps from the simulation harness support differences within the Java time domain. Directly subtracting those stamps from the Python clock is invalid.

The runner defaults to host-duration measurement. The --physics-duration flag terminates on tick advancement and bounds stalls with a host deadline. Watchdogs, sensors and the scheduler still operate live. This is a fixed-physics-duration experiment on a live controller. Fully synchronous virtual-clock evaluation would require clock control across WPILib, CTRE, NT, sensor generation and Python. Clock qualification uses ±5% total RTF and ±15% on each overlapping one-second window, allowing batching on a shorter interval while detecting sustained slowdown. Retain failures and unqualified results. Only one archived seed-31 line arm passed both thresholds among the archived development and held-out runs examined. No archived pair established qualified throughput superiority.

## Reproduction

Use the JDK, vendor dependencies, node Playwright, ffmpeg, Chromium, perception environment and NTCore environment described in PHASE3.md. Run from FRC-Autonomy. The team simulation worktree includes the original seven patches and the simulation-only driver timing patch. The comparisons use the same camera seed of zero because the original revision hardcodes it. The scenario seed still controls actors.

```bash
python scripts/sync_navgrid.py --team-repo ../2026-rebuilt-sim
nt_bridge/.venv/bin/python scripts/run_full_sim.py --team-repo ../2026-rebuilt-sim --perception-python nt_bridge/.venv/bin/python --nt direct --fixture empty --adaptive --physics-duration --limited-jit --seconds 8 --out sim_output/neutral --video
nt_bridge/.venv/bin/python scripts/sim/phase3a_trials.py --original ../phase3a/original --sweeps ../phase3a/sweeps --team-repo ../2026-rebuilt-sim --out sim_output/three_versions
python scripts/sim/phase3a_report.py sim_output/three_versions/*/* > sim_output/episodes.json
```

Adaptive mode evaluates existing pocket and intake-strip candidates. A broad pocket can replace strips which cover a minority of the group. Empty eligible searches enter ordinary route selection with four configurable neutral-zone viewpoints and an 18-second revisit penalty. Approaching a viewpoint within 0.65 m permits switching before arrival. Pose, fresh object capture, crossing and obstacle gates still apply. Simulation-only flags leave the reviewed physical activation settings intact. Planned turns, disjoint camera samples and partial occlusions can still invalidate intake-strip predictions.

## Results on the two-core worker

The main comparison ran sequentially, with camera seed 0 across all three arms. The original program fixes that seed. The historical Phase 3 trials used the actor seed for the camera as well, so compare these arms within their own batch only. The empty original trial ran with the team navgrid and external pose but lacked the optional tag layout file. It was restored for later runs. The adaptive empty trial preceded the density recency and heading-cost update. Original and sweep used frozen worktrees. Each row below is a single attempt per arm with eight seconds requested on the physics clock.

| Fixture | Actor seed | Original | Sweep | Adaptive |
|---|---:|---:|---:|---:|
| Empty, peak displacement in m | 71 | 0.025 | 0.025 | 3.502 |
| Line, physical pickups | 71 | 5 | 6 | 6 |
| Dense | 71 | 28 | 27 | 31 |
| Wide | 71 | 7 | 7 | 3 |
| Competing | 97 | 9 | 9 | 9 |
| Wall | 31 | 0, failed motion | readiness failed | readiness failed |
| Crowded, six robots | 71 | 12 | 9 | timed out |

Four of 21 attempts failed harness assertions or readiness, including two readiness failures. All 21 failed timing qualification. The crowded original advanced 7.948 seconds in 24.58 host seconds. Its adaptive counterpart reached 6.908 seconds before the original host deadline. With a longer harness ceiling, the adaptive retry finished with 14 collected, 0.859 average RTF and one-second extrema of 0.289 and 1.824. A separate settled wall retry collected one after 4.70 host seconds with mean RTF 1.018 and extrema of 0.754 and 1.525. Both retries failed timing qualification. Watchdog deadlines and collision geometry stayed fixed.

The initial crowded adaptive process group consumed an average 1.93 CPU cores across the two-core worker during resource sampling. Perception accounted for 0.48 cores and peaked at 54 MiB RSS. The cgroup recorded 330 throttled periods. On retry the worker averaged 1.84 cores with 130 throttled periods. This supports resource contention as a contributor. Attribution among GC, contact processing, CTRE callbacks, network publication and synchronization requires a Java profiler on an unloaded host.

The wide trial had 121 decisions selecting a neutral viewpoint, 33 selecting a pocket and 26 selecting a pass during the sampled window. Its first pickup occurred after 3.69 host seconds versus 2.50 and 1.30. Early loss of usable local candidates merits investigation. A separate count of unknown interruptions and confirmed avoidable stops still needs synchronized drivetrain and intake feedback. The report retains low-speed intervals with observed receiver state and reason, target and plan changes and observed pickup tick gaps. Out-of-order signals and topic batching can obscure causality.

## Driver control and regression evidence

The earlier 850 ms was measured from stick publication until a sampled chassis speed exceeded 0.25 m/s. That span includes transport, DriverStation, scheduling, wheel response, acceleration and polling. The new simulation patch timestamps axes read, DriverStation injection and the default translating request in FPGA time. In one post-release attempt, assist reached observed idle after 93 ms. Java took 0.15 ms from reading axes to applying them and 14.80 ms more to issue the default request. Host observations crossed 0.08 and 0.25 m/s after 180 and 291 ms. With input already held the Java interval was 100.13 ms. The latter test waits for acknowledgement before sampling speed, so 270 ms is an upper bound on observed response. A control with assist never scheduled initially waited for an IDLE event that only command termination emits. After checking for unexpected FOLLOWING directly, the same unassisted input reached the Java request in 9.81 ms after injection and both observed speed thresholds by 104 ms. This control uses the team's default teleop on the simulation worktree. A pristine teleop harness, direct motor and wheel timestamps and a causal reconstruction of the earlier outlier remain unavailable. Camera freeze and moving reset passed once each.

Python completed with 765 passes and three skips. The three NTCore interoperability tests and bridge smoke passed. Browser route verification samples the exact follower geometry before and after the 3D objects layer to account for genuine occlusion. Both clock selectors and speed settings passed browser verification on the regenerated recordings. After the unassisted-control correction and the dashboard additions, 37 focused tests passed. Java passed 131 of 134 with the existing FieldTargetsTest, RobustShotModelTest and ShotEvaluatorFixtureParityTest failures. Applying all eight patches in order at c2ba38a yielded the same tree as the simulation worktree.

Further acceptance requires reliable real-time execution, a separate clock-controlled test platform for slowed physics, more independent seeds, and evaluation of lost-camera, release, wheel and hopper sensors. The adaptive policy remains experimental. It has no validated scoring transition, curved or parallel-pass execution, or legal match scoring model.

### Local worktrees and video verification

The commands above assume these directories exist. To prepare them on another machine with these local commits, start at the Jetson checkout. Use fresh paths.

```bash
git worktree add --detach ../phase3a/original d451f45
git worktree add --detach ../phase3a/sweeps ea4d3e5
git -C ../2026-rebuilt worktree add --detach ../2026-rebuilt-sim c2ba38a
git -C ../2026-rebuilt-sim am "$PWD"/team_patches/*.patch
for repo in . ../phase3a/original ../phase3a/sweeps; do
  python "$repo/scripts/sync_navgrid.py" --team-repo ../2026-rebuilt-sim
done
node tools/inspector/physics_video.js sim_output/neutral/replay.html sim_output/neutral/second-export.webm
ffprobe -v error -show_entries format=duration:stream=r_frame_rate -of compact sim_output/neutral/second-export.webm
node tools/inspector/clock_check.js sim_output/neutral/replay.html
```

The three-version runner returns a failure status on any unqualified timing window or failed assertion and retains outputs. Use a different output directory per invocation. Use --cases separated --seed 120 or --cases depleted --seed 121 for the additional fixtures. To reproduce takeover, substitute --fixture single --manual --adaptive --seconds 6 --seed 103 --camera-seed 103 with bridge mode and the Python 3.10 perception interpreter. The held and unassisted probes use seed 109 and add --stick-held or --no-assist respectively.

Seed 120 separated pieces yielded 2 original, 2 sweep and 1 adaptive. Seed 121 partially depleted yielded 2 original, 3 sweep and 3 adaptive. All six completed. Only the original depleted run qualified. Across all 27 initial attempts, 23 completed and one passed timing qualification. No complete three-way comparison met the timing criteria. Keep the pocket policy as the default while investigating premature search transitions on wide distributions.
