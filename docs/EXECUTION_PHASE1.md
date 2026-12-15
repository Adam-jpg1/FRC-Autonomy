# Execution audit before changes

```mermaid
flowchart LR
  A[MapleSim 4 ms] --> B[SimCamera synthetic boxes]
  B --> C[App tracking and world memory]
  T[CTRE telemetry] --> C
  C --> D[Coverage, grid, follower and limiter]
  D --> E[GoalOutputBuilder]
  E --> F[NT4 direct or UDP to NT4]
  F --> G[Held teleop and JetsonDrive.usable]
  G --> H[Follow.execute 20 ms]
  H --> I{Autopilot}
  I --> J[PathPlanner to zero end speed]
  I --> K[ShortAlign PID within 0.75 m]
  J --> L[Java translation scale and veto]
  K --> L
  L --> M[CTRE requests and modules]
  M --> A
  M --> T
```

The planner's translation direction, angular rate, corridor, intermediate positions and terminal speed are absent from the control packet. Pose heading and the norm of the limited velocity survive. A lateral maneuver is possible but Java chooses its approach. Collision inhibition and the cap gate both Java paths. Pure turn requests can cap translation at zero. Follow owns the drivetrain, manually initializes and ends a deferred child at >1 cm or >1 degree. This resets short alignment PID and profiled yaw, including the settle timer, and calls a zero request in end. This is a potential source of lost response. A same-loop replacement can overwrite that zero before physics integrates. Counting cancellations alone cannot show lost time.

## Phase 1 result

Use endpoint as the default. Enable rolling in simulation to test high-rate short-range retargeting. The controller state fix is effective in that domain. There is no evidence to justify changing collection policy, increasing limits or making this a competition binding. Both original repositories were clean. The work starts from b0663ea and 901cc8a. Historical controls use 802ddd9 and d2b1689. No change to collection strategy or traffic margins is included.

### Updated execution architecture

```mermaid
flowchart LR
  A[Unchanged Python outputs] --> B[NT coherence and freshness]
  B --> C[Sim order and release checks]
  C --> D{Valid held teleop}
  D -- no --> E[End and relinquish]
  D -- yes --> F{Compatible active short alignment}
  F -- yes --> G[Retarget PID without resetting yaw profile]
  F -- no --> H[Original Autopilot selection and bounded retry]
  H --> I[Team controller]
  G --> I
  I --> J[Speed ceiling and local collision veto]
  J --> K[CTRE module control]
  K --> L[MapleSim and odometry]
  L --> A
  B -. sequence .-> M[Desktop recorder]
  J -. reference .-> M
  L -. measured feedback .-> M
```

The simulator reset handshake is independent. With --sync-reset a disabled harness reset waits for two fresh stationary CTRE samples, at least 40 ms after the request, with raw yaw within 0.25° of the requested heading. Then it aligns the estimator to that requested heading. If the body moves or doesn't settle, after 500 ms it acknowledges without forcing alignment. The desktop must still observe estimated yaw within 1° before enabling. This uses the commanded starting pose and the existing simulated IMU. No physics truth enters planning. The standard moving reset behavior is unchanged.

### Ownership and measurement boundaries

| Stage | Implementation and owner | Units, timing and failure handling |
|---|---|---|
| Acquisition and inference | sim_camera.py, inference_scheduler.py, app.py cycle | Simulated boxes bypass the real detector. Newest frames at nominal 30 Hz, observation age on host monotonic clock. Stale detection and invalid localization inhibit output. |
| State | localization.py, world_model.py, team_topics.py | Fused CTRE Pose2d in blue field coordinates is authoritative. Robot-relative ChassisSpeeds turn into field speeds through yaw. Tracking uses capture time. |
| Strategy and guidance | planning_navigator.py, corridors.py, coverage_planner.py, follower.py | Decision thread selects corridor, route, heading, limited vx/vy and omega. Safety checks before app._publish_goal. No controller-axis permission is added. |
| Decision | goal_output.py, nt_io.py | Endpoint in meters/radians, scalar m/s ceiling, obstacle triples, valid, reason, integer heartbeat. Pose is not a trajectory. NT stamps use reconstructed decision creation, including prior UDP age. Repeated unchanged values are published. |
| Bridge | nt_bridge/nt_bridge/bridge.py | Local datagrams, newest eligible creation time only. The bridge flushes NT. Late or reordered older outputs do not replace newer ones. |
| Receiver | RobotContainer.configureJetsonDrive, JetsonDrive.usable and Follow | 20 ms scheduler. Teleop, hold, coherent fields, validity, 200 ms expiration and heartbeat advancement. Short completion measured against 5 cm and 3° tolerances. Release ends child, zeros request and relinquishes drivetrain. |
| Motion | Autopilot, ShortRangeAutoAlignCommand, RobotContainer AutoBuilder | Java plans its own path. Pathfinding uses 3.5 m/s, 4.5 m/s², 540°/s, 720°/s², zero end velocity. Short align uses position P=2.5 and profiled yaw P=4, 1 m/s per translation axis and 180°/s. No route, signed velocity or terminal speed travels through the endpoint channel. |
| Plant | CommandSwerveDrivetrain, TunerConstants, MapleSimSwerveDrivetrain, Telemetry | Field-relative short alignment and robot-relative PathPlanner outputs both use Java translation scaling. CTRE controls the modules. Physics runs every 4 ms. CTRE state is sampled separately from those ticks. Tuner constants specify 2.25 in wheel radius, 7.03125 drive and 26.0909 steering reductions, 4.94 m/s nominal, 60 A slip, module offsets ±11.25 and ±11 in. Simulator reports 7.6475 kg m² inertia. Steering response, battery sag and traction have not been calibrated on hardware. |
| Evaluation | closed_loop_smoke.py, execution_report.py, execution_plot.py, replay.py | Bounded subscriber queues, first observed request per heartbeat. Joining uses session-local heartbeat, never adjacency. Estimator and physics truth remain separate. Inspector alignment uses the most recent preceding row within 100 ms. The Java module snapshot precedes actuation. First observed motion is quantized by sampling and can include existing motion. |

### Reproduction and causal findings

Concentrations starts at (6, 3.8, 0), Blue1, normal synthetic sensor, camera seed 0 and actor seed 311, direct NT, limited JVM compilation, warm reset and 31 physics seconds. Gradle 8.11, JDK 17, GradleRIO 2026.2.1, MapleSim 0.4.0-beta and pyntcore 2026.2.2 were used with the existing caches. The machine had two CPU cores available. To fit storage, fresh builds reused the team's extracted native libraries and skipped redundant native extraction. Java compilation and tests ran. The 11-second checkpoint remains historical. Its nine-patch source rerun took 20.200 s for 53, and the newer unmodified eleven-patch rerun took 12.704 s. Both ran at 0.998×. This does not isolate a planner or receiver regression. Resource and observation timing, asynchronous pathfinding and fuel contacts were not deterministically replayed.

A moving endpoint stimulus ramps yaw through 90° over two seconds while increasing x through three seconds, starting at (8,4,0). At 1.91 s the original controller's requested yaw rate was about 0.1°/s while the accepted endpoint was already at 84°. The child was resetting its profiled yaw controller on each position correction. In the other run at 1.87 s the controller requested 47°/s, measured 44°/s and had reached 58.6°. The separate reset defect left 6.130° of initial yaw bias. Blackout reproduced it. Reset instrumentation recorded old raw yaw −6.130°, estimated yaw 0°, followed by raw 0° and estimated +6.130°. Delayed confirmation removed the bias. The original diagnostic probe logs are preserved.

After reset synchronization, the three paired rolling trials produced the following final-half-second medians against physical pose. Each pair is a new JVM/physics trial using the same analytic stimulus. Samples need not land at identical times.

| Pair | Starts A / B | Heading error A / B | Lateral error A / B | Publication to request p95 A / B |
|---|---|---|---|---|
| 1 | 67 / 1 | 71.43° / 0.13° | 4.04 / 0.74 cm | 19.92 / 20.03 ms |
| 2 | 66 / 1 | 71.42° / 0.49° | 4.07 / 0.41 cm | 19.59 / 19.09 ms |
| 3 | 69 / 2 | 69.22° / 0.17° | 4.08 / 0.32 cm | 20.15 / 20.45 ms |

That is 202 starts versus 4, a 98.0% reduction on the specific stimulus. These trials do not show a material packet latency reduction. Three pairs cannot support a precise confidence interval or a general restart reduction claim. The pure left strafe after synchronization had 2.13 versus 3.40 cm final cross-track error with negligible yaw error. Both were already holonomic. All 18 stimulus names were exercised. Some are related variants, and some were only run in one arm. Motion smoke assertions establish movement and telemetry, not trajectory accuracy. Errors during invalid or deliberately changing references require interpreting the raw trace.

## Information loss, transport and alternatives

Direct line decision 129 is preserved in example-endpoint.json. Python requested field (2.061, −1.400) m/s and −0.116 rad/s. The accepted goal was (10.546, 3.600, −0.044). PathPlanner requested (0.374, −0.021) and −0.011 rad/s with scale 1 and no veto. Simultaneous measured motion was (0.083, −0.002) m/s. Creation, validation and request in Java's NT clock were 4706719, 4719996 and 4721428 µs. The measured state was sampled before the new request. The actual downstream pose, path and speed series are in the matched trial, not inferred from the goal.

| Line seed 71 | First requests | Publication to request p50 / p95 / p99 / max ms | Validation to request p95 ms | Direction error p50 / p95 | Camera age p95 ms |
|---|---:|---|---:|---|---:|
| Direct endpoint |229|11.10 / 20.54 / 23.95 / 50.28|1.50|6.70° / 95.95°|78.79|
| Direct rolling |232|11.87 / 20.84 / 27.41 / 38.89|1.89|4.57° / 78.78°|77.91|
| Bridge endpoint |230|13.74 / 23.07 / 28.95 / 35.07|1.34|7.10° / 78.52°|100.39|
| Bridge rolling |229|14.61 / 25.46 / 30.71 / 35.17|2.26|6.96° / 73.78°|100.82|

Direction compares the requested Python vector with the first limited Java field vector for the same sequence when both exceed 0.25 m/s. It includes transitions and exploration. UDP creation to bridge dequeue p95 was 5.01/5.04 ms. Tracking p95 was 0.55/0.62 ms in direct runs. Navigation p95 was 5.81/7.31 ms. The observed frame timestamp to request estimate was 99.3/98.1 ms direct and 117.9/119.2 ms bridged at p95. This adds durations measured in their own domains, using a frame present at the decision cycle. A frame can predate or differ from the detection actually consumed. It is not a physical camera latency measurement. The server-side observation is at validation, not socket arrival. Time inside a Java controller invocation excludes subsequent CAN transfer. See report.json for distributions and decision-stages.json for the joined sample counts.

* A remains the reference. Java preserves heading and limits but chooses the velocity vector. Dynamic PathPlanner boxes remain off by default. Speed and local predicted-collision limits still apply.
* B is the only actuating experiment. It preserves profile state when a compatible short endpoint changes. Most live replacements selected pathfinding. The live 53-piece pair had zero in-place corrections. Its difference cannot be attributed to this optimization. Nonzero terminal speed, path stitching and retargeting of immutable PathPlanner goals remain unresolved.
* C and D were screened offline, without transmitting a new control protocol. In reference_screen.py, a constant-velocity 100 ms segment was compared with subsequent integrated Python intent over contiguous decisions. The p95 direct endpoint line discrepancy was about 1.5 cm. This tests extrapolation only. No time-parameterized trajectory was executed. A direct velocity stream had 52 of 222 adjacent changes above 4.5 m/s² on the same trace. This includes deliberate stops. A follower would need local constraints and fresh reconciled braking intent. These screens cannot establish comparative physical performance. Neither interface is enabled.

### Frozen coverage runs

| Scenario | Endpoint count / last pickup s | Rolling count / last pickup s |
|---|---|---|
| Line 71 direct |6 / 2.160|6 / 2.144|
| Line 71 bridge |6 / 2.140|6 / 2.116|
| Left 25 cm 71 |15 / 1.580|15 / 1.520|
| Adjacent 71 |24 / 3.644|24 / 3.664|
| Wide 71 |17 / 3.500|16 / 7.020|
| Concentrations 311 |53 / 21.696|53 / 8.264|

The 31-second pair had 41 versus 45 command starts and 144 versus 264 ms of sampled ENDED_SHORT, none of it stationary below 0.1 m/s. Both earned about 1.71 pickups per simulated second across the entire window. Time to last pickup is distinct from throughput over a fixed window. Timing qualification uses the existing 0.95–1.05 overall and 0.85–1.15 rolling-second bounds. Timing qualification alone says nothing about pickup quality.

### Driver authority

In separate four-second line runs, new-stick release to observed idle was 20.4/20.1 ms. Stick to first observed 0.25 m/s was 141/121 ms, including acceleration. DriverStation applied axes to first translating default request was 19.5/18.8 ms in FPGA time. With an already held stick the harness deliberately waited for input acknowledgment before releasing assist. Idle took 40.2/40.2 ms after release. Stick to threshold was 101/123 ms and includes that test sequencing and potentially existing momentum. These samples do not explain the old 850 ms observation. Bridge kill to observed idle was 28.5 ms once. The invalid fixture stayed idle after loss and the resumed fixture moved again after a new valid decision. The tests did not establish all restart and reconnect permutations, per-wheel takeover latency, exact first motor response, collision parity, isolated instrumentation overhead or roboRIO scheduler load.

## Reproduction

Use the WSL Ubuntu prerequisites and Python environment in COLLECTION_CONTINUITY.md. In a fresh clone of team-integration use the supplied execution.bundle in place of collection.bundle. The bundle requires d451f45. For an existing b0663ea checkout the supplied delta.patch contains the source changes relative to that revision. Keep trials on the Linux filesystem. Allow disk space for Gradle, the JNI extraction and simulator logs. No field robot should be running or connected.

```bash
git fetch ~/execution.bundle execution-phase1:execution-phase1
git switch execution-phase1
git -C ../2026-rebuilt worktree add --detach ../execution-team c2ba38a0694f364879c63880ed584896c09a12b6
git -C ../execution-team am "$PWD"/team_patches/*.patch
TEAM="$(realpath ../execution-team)"
PY="$PWD/nt_bridge/.venv/bin/python"
"$PY" scripts/sync_navgrid.py --team-repo "$TEAM"
"$PY" scripts/download_field_layout.py --variant welded
(cd "$TEAM" && bash gradlew test)
```

The Gradle test command returns nonzero with the three existing fixture failures. Use an unused output path for each run. The following shell function reproduces the controlled trials on one machine. It exercises the normal Java button-held command and a fixed, isolated NT source instead of collection decisions.

```bash
trial() {
  "$PY" scripts/run_full_sim.py --team-repo "$TEAM" --limited-jit --trace-execution "$@"
}
for arm in endpoint rolling; do
  trial --nt direct --execution "$arm" --motion rolling --sync-reset --fixture empty --out "out/turn/$arm"
  trial --nt direct --execution "$arm" --coverage --fixture concentrations --seed 311 \
    --sample-20ms --settle --physics-duration --seconds 31 --out "out/many/$arm"
done
"$PY" scripts/sim/execution_report.py out/turn/*/trial.json > turn.json
"$PY" scripts/sim/execution_plot.py out/turn/{endpoint,rolling}/trial.json > turn.svg
"$PY" scripts/sim/reference_screen.py out/many/*/trial.json > interfaces.json
"$PY" scripts/sim/replay.py out/many/rolling/trial.json --out out/many/rolling/replay.html \
  --compare out/many/endpoint --physics-compare
node tools/inspector/collection_video.js out/many/rolling/comparison.html many.mp4 field
```

For the historical run use the 802ddd9 Python runner and d2b1689 team worktree, or recover its nine-patch tree with patches 0001 through 0009. Use --coverage --limited-jit --nt direct --fixture concentrations --seed 311 --settle --physics-duration --seconds 31 without the trace, sync or execution flags. The archived historical and latest pre-change trials used the original sampling cadence.

Additional convenience commands for repeated trials are below. Seeds in controlled mode identify repetitions of the same deterministic stimulus. The recorded actor and camera seeds in live mode are independent. Avoid simultaneous benchmark workers.

```bash
"$PY" scripts/sim/execution_bench.py --team "$TEAM" --out out/controlled \
  --motion forward reverse left right diagonal hold_heading yaw90 yaw180 lateral curve adjacent \
  rolling heading position moving resume reverse_step invalid --seeds 1 2 3
"$PY" scripts/sim/execution_bench.py --team "$TEAM" --out out/live \
  --live line left25 adjacent wide dense --seeds 71 --seconds 8
"$PY" scripts/sim/execution_bench.py --team "$TEAM" --out out/nt --live line --seeds 71 --nt bridge
```

### Human benchmark for WSL

The gamepad launcher requires an Xbox-compatible SDL device visible **inside Ubuntu**. Windows gamepad visibility alone is insufficient. Use a USB gamepad passed through via usbipd-win if supported, or use native Linux. Install pygame in the Python environment used for the smoke harness. WSL and a physical gamepad were not exercised on this worker.

1. On the laptop, run `"$PY" tools/live_bridge.py --server 127.0.0.1 --port 8850` in another terminal. Open http://127.0.0.1:8850 in the browser. This is the existing read-only synthetic inspector. The viewer sees perception and can see strategy advice, unlike an unaided driver. Record the chosen display and layers. Do not compare it with real driver-station visibility without a separate experiment.
2. Keep sticks and triggers centered. Press Start during the disabled setup window. The harness uses the team's WPILib axis order for left-stick translation, right-stick X rotation and left-trigger intake. Other buttons and scoring controls are excluded. Back or loss of device aborts. Assist stays released. Archive driver.json with trial.json. Use the same seconds, station, sensor seed, start, actor spec and fixture for both arms.
3. Run the commands below. The driver.json file is an input stream. Replaying it does not recreate human decision making in response to a divergent physical trajectory. Compare event timing, distance, stationary intervals and minimum separation. Manually label missed opportunities and avoidable contacts before using those outcomes.

```bash
"$PY" -m pip install pygame
pair() {
  trial --coverage --nt direct --seed 71 --settle --physics-duration --seconds 8 \
    --fixture line --sample-20ms "$@"
}
pair --gamepad --out out/human/driver
pair --execution rolling --out out/human/pass
pair --driver-log out/human/driver/driver.json --out out/replay
"$PY" scripts/sim/measure.py --reference driver out/human
```

The synthetic axes smoke run checks only the input replay and authority path. No human performance data were collected.

## Final verification and adverse results

Run manifest attempts records process exit status. Of 65 instrumented runs, all met clock bounds and 61 exited successfully. This includes diagnostic probes and the synthetic gamepad run. It is not a randomized reliability estimate. Three smoke assertions failed. One more run passed its smoke assertion but crashed in physics, so counting only the internal passed field would overstate reliability. The separate historical and pre-change reproductions completed after three failed startup attempts involving storage and a Gradle lock. Their logs are included separately.

| Additional eight-second case | Endpoint | Rolling |
|---|---|---|
| Dense 71 | 36 | 28 |
| Wall 31 | 1 at 2.20 s | 1 at 2.22 s |
| Corner 31 | 0 failed | 0 failed |
| Crowd 211 | 13 | 14 invalid, Notifier exception |
| Crowd 211 after patch 0014 | 13 failed movement assertion, 211 vetoes | 12 passed, 141 vetoes |

Neither dense trial used an in-place correction. Differences between these single trials cannot be attributed to preserving alignment state. In the first crowded pair dyn4j threw ConcurrentModificationException inside DynamicAABBTree.update. MapleSim 0.4.0-beta bytecode shows startIntake and stopIntake add and remove collision fixtures. SimWorld called them outside the lock used by the 4 ms simulation step. Patch 0014 serializes that mutation and hopper read with the physics step. This closes a real race, although the stack alone cannot identify the concurrent writer. Only the locked pair ran after this isolation change. Neither repeated the exception. The endpoint movement assertion still failed. No collision or collection logic changed.

The 14-patch series applied from c2ba38a through a detached verification checkout and matched 73d7188 tree 5beea6660145a5de92c4be67b0e3161f3d32a10b. The pristine, previous and final Java suites passed 123/126, 132/135 and 135/138. FieldTargetsTest, RobustShotModelTest and ShotEvaluatorFixtureParityTest failed throughout. Temporary builds reused extracted native libraries to conserve disk space. Some generated simulation logs were losslessly compressed. Final Python 3.10 regression passed 835 with three skips. An earlier run failed test_teammates_are_obstacles_too once. It passed 80 immediate repeats and the final suite unchanged. Its cause remains unresolved. Python 3.12 real NTCore passed 3/3, bridge smoke passed and offline decisions passed 27/27. Inspector physics, trajectory and clock checks passed.

This is an execution experiment. Retain endpoint by default. No repeated live throughput advantage, complete failure-injection matrix, physical hardware comparison, human comparison or controlled on-robot network latency result has been established.
