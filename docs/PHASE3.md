# Phase 3 · rolling fuel passes

This experiment is opt-in. Use the Java simulation worktree with patches 1–7 on team main c2ba38a0694f364879c63880ed584896c09a12b6. Patches 1–6 reproduce 4f52be5. Patch 7 only supplies reproducible initial positions for the same MapleSim pieces. The benchmark reference is the d451f45 pocket policy running on the same fixture harness. Both arms include the blocked-coordinate correction, timing instrumentation and simulator camera optimizations where indicated in the evidence report. The original d451f45 checkpoint and initial failures are retained separately.

## Architecture and audit

The team controls the drivetrain. CTRE and PhotonVision own the estimate. Synthetic boxes enter through sim_camera and the existing inference scheduler. Projection uses the pose at capture. WorldModel associates fuel and robot tracks. PlanningNavigator owns feasibility, crossing decisions and braking. It submits an endpoint and a speed ceiling through the existing stamped decision. JetsonDrive validates it, controls the Autopilot child and checks the requested direction against robot discs. Teleop assist still requires a hold, and real activation and virtual stick control remain disabled. Sim truth, actor positions, field inventory and physical pickup counters only enter the camera model and evaluation tools.

The old follower targeted the pocket center and slowed by remaining distance. Only the published endpoint had the half-meter extension. A stop at that center invalidated the decision. In other cases the Java child finished early and held the drive while Python still tracked a pocket. Neither process waited on the simulator pickup counter. Java selects short align or PathPlanner once per child, with zero goal end velocity on the latter. Changes above 1 cm or 1 degree can replace the child. The receiver does not execute Python waypoints, timing or detours. Continuing past a group with one stable endpoint leaves the existing Java brake and interruption semantics intact. Nonzero terminal velocity without a guaranteed successor was deliberately avoided.

## Policy

Use `--sweeps` on scripts/run_full_sim.py. Only run.py's local simulated camera mode reads the opt-in environment setting. No changes to driver controls are required. The existing planner remains the default.

* CollectionConfig in frc_perception/collection.py owns the experimental dimensions, speed ceilings and scoring assumptions. Team settings use 0.86 m length, 0.84 m width, 63.5 kg, 4.94 m/s free speed, 3.5 m/s maximum assist and 4.5 m/s² acceleration. The assumed 0.84 m in-frame opening, no extension, 0.075 m piece radius and seven contacts/s ranking prior require measurement. The 60-piece simulator capacity is a placeholder.
* At most 48 nearby tracks and 12 rays enter candidate scoring. Local neighborhoods around different actual tracks preserve multiple passes through a wide group. Principal axes and extents describe local distribution. The intake corridor and forward motion determine the expected contacts. Dense passes cap speed at 2.05 m/s, open passes at 2.8 and angled wall approaches at 1.0, all subordinate to ordinary caps. These are uncalibrated ceilings. Wide passes can offset heading by 0.19 rad only if contacts still fit. This is a straight strip model. Actual path curvature, entry heading and tire slip can invalidate the prediction.
* A two-opportunity score uses confidence-weighted yield, travel, acceleration, heading, reversal, intake rate and predicted endpoint contention. The second candidate must use disjoint tracks. It is a ranking estimate, never a queued drive command. The nominal five ms search cutoff limits ray generation. It cannot bound scheduling pauses, track filtering, the second-stage scoring or the existing route planner. Candidate timing is recorded separately. If no feasible pass survives, retain the normal stop/search policy.
* A compatible longer strip can replace a pass before its endpoint. The selected endpoint stays fixed through brief occlusion. A forward estimated lip crossing starts a 1.6 s track and spatial revisit delay. This estimates exposure only. There is no trustworthy hardware collection or intake-running feedback here. A missed piece can be targeted again once the delay expires and it is tracked. Confirmed hopper fill, jam detection and a learned intake model are outstanding.
* The general goal builder now checks the raw fuel coordinate before any clamp. The pass planner checks an angled contact against the original point. The wall leg requires the full rotation disc inside the perimeter, an endpoint outside the added wall buffer, the ordinary obstacle margin and a sampled free navgrid centerline. A robot already partly inside the extra wall buffer must move outward. Near corners a failed contact test rejects that approach. No global footprint reduction is used. PathPlanner can still diverge from the proposed segment.
* The existing inspector's Layers menu includes area density and projected intake passes. Green rings mark predicted contacts and purple marks exposure. Predicted contacts are distinct from the physical count. Green PathPlanner routes, blue follower routes and purple physical trails keep their previous meaning.

## Reproduction

Use the environments and vendor libraries from SIM_FUTURE.md. Run at repository root. Replace paths with fresh directories. Both commands use loopback.

```bash
nt_bridge/.venv/bin/python scripts/run_full_sim.py --team-repo ../2026-rebuilt-sim --perception-python .venv/bin/python --fixture line --sweeps --seconds 8 --out sim_output/demo --video
nt_bridge/.venv/bin/python scripts/sim/benchmark.py --team-repo ../2026-rebuilt-sim --perception-python .venv/bin/python --out sim_output/pairs --cases line wall wide single dense crowd --seeds 31 --seconds 8 --limited-jit --settle
.venv/bin/python scripts/sim/measure.py sim_output/pairs/* > sim_output/results.json
.venv/bin/python scripts/sim/screen_passes.py --seed 700 --count 20 > sim_output/screen.json
node tools/inspector/collection_check.js sim_output/pairs/line-31
```

Use `--help` for all benchmark cases. Omit cases to run the full catalog through the bridge. Each seed sets actor and simulated detection RNGs. Use different seed ranges for tuning and evaluation. Direct mode needs the Python 3.12 environment for perception too. The optional limited JIT switch selects C1 and serial GC on desktops with no overriding Java options. The optional settle gate requires a 1.5 s window within 5% of nominal physics time before repeating actor, field and pose resets. It can fail before enable. Check real-time factor during the actual trial independently. Do not compare unsteady trials as evidence of improvement.

The synthetic screen uses noisy positions and two real planners but only scores first straight-pass geometric opportunities. It excludes non-straight or rejected plans from that proxy and reports the denominator. It cannot certify pickup performance.

## Driver comparisons

For manual sim recording, use a desktop gamepad logger sampling the six raw WPILib Xbox axes at 50 Hz. Save a JSON array of objects with `t` in elapsed seconds beginning at zero and `axes` in left X, left Y, left trigger, right trigger, right X, right Y order. Include intake trigger operation. Use a human session recorded with the same field, seed, station, drivetrain and duration. Pass `--driver-log session.json` to the launcher in place of `--sweeps` and use sibling folders named driver and pass. The harness holds assist off, validates samples and releases inputs in cleanup. Compare with `scripts/sim/measure.py --reference driver PAIR_DIRECTORY`. This is open-loop input playback. Timing variation makes it different from interactive driving. No skilled driver data were supplied. The reference controller is a pocket heuristic.

The reporter retains failures, elapsed sample distributions, first motion, scalar speed derivative, stopped intervals and distance per collected piece. A stationary PATHFIND interval is not automatically wasted. Minimum center separation is not a contact detector. Counts per minute in trial.json are short-window normalizations only. No claims about avoidable collisions, actual network transit time, energy, human superiority or Jetson performance follow from this benchmark.

### Paired experiment protocol

The first set used the bridge with a pre-trial settling check. Held-out runs used direct NT with the sweep first. A third set used the revised score with a fresh seed. Use a Python interpreter with pyntcore 2026.2.2 for **both** processes in direct mode. Each trial records command.json and runtime.json. Launch from the repository root after synchronizing the map.

```bash
nt_bridge/.venv/bin/python scripts/sim/benchmark.py --team-repo ../2026-rebuilt-sim --perception-python nt_bridge/.venv/bin/python --seconds 8 --limited-jit --direct --reverse --out sim_output/held --cases wide line dense --seeds 71
nt_bridge/.venv/bin/python scripts/sim/benchmark.py --team-repo ../2026-rebuilt-sim --perception-python nt_bridge/.venv/bin/python --seconds 8 --limited-jit --direct --out sim_output/scored --cases competing line dense --seeds 97
nt_bridge/.venv/bin/python scripts/run_full_sim.py --team-repo ../2026-rebuilt-sim --perception-python .venv/bin/python --fixture wall --start 6 .7 0 --limited-jit --settle --seconds 8 --sweeps --camera-seed 31 --seed 31 --compare sim_output/pairs/wall-31/base --out sim_output/wall-recovery
python3 -m http.server 8080 --bind 127.0.0.1 --directory sim_output
```

Open `/held/line-71/pass/comparison.html` on the local server. Use Layers to turn on the projected intake strip and area outlines. A standalone replay.html also opens directly. The comparison needs both sibling directories. A rerun uses the checked-out policy, so the historical recordings are the reference for earlier scoring. JVM startup, worker scheduling and camera timing are nondeterministic even with both RNGs fixed.

### Evidence and interpretation

* In an earlier single-piece trace, collection occurred around 1.2 s. Speed was down to about 0.02 m/s by 2.16 s while a pocket was still active. No Python arrival occurred at pickup. Other trajectories did reach the follower's arrival condition. This rules out a universal wait for confirmation. It does not assign every pause to one cause. For line seed 31 the largest gap between physical pickups went from 1.21 s to 0.58 s, but the first pickup was later. Seed 71 finished earlier. The wide and dense held-out results do not support a general gain.
* Wall fuel at (8, 0.16) exposed two problems. At the publication boundary clamping could conceal a blocked raw coordinate and produce a center about 0.654 m away. Earlier than that, the planner rejected a start at y = 0.700 m against a buffered threshold near 0.701 m. Both seed 31 arms initially failed without a plan. The corrected outward path collected one piece at 7.52 s with 24 observed goal changes. An unsettled direct attempt with an erroneous initial yaw still failed. One successful attempt establishes neither reliability nor acceptable latency.
* In crowds, stale pose vetoes, rejected clearance and the Java disc brake can each interrupt motion. A 0.40 real-time factor on the reference and failed candidate readiness prevent attribution of the reported regression. Endpoint contention discounts can redirect a pass before a conflict. They do not implement a new Java detour or demonstrate that any existing brake is excessive. The next investigation should align actual Java routes and local brake events against track age and predicted crossing intervals on a real-time worker. Do not lower the clearance margins to resolve this.
* Synthetic geometry screen, seeds 700–719, perturbed each coordinate by up to 3 cm. Rejected plans and cross-track deviation over 12 cm were excluded. Of 120 pairs, 108 were comparable in the revised run. Mean changes in projected contacts were +1.0 line (20), 0 small (19), +0.5 wide (20), −0.15 competing (20), +2 separated (9) and −2.3 dense (20). The initial competing result was −7.6. It rewarded reaching the first piece of the next pile without paying for the pass. Ranking now compares the immediate rate with discounted combined yield divided by combined travel and service time. A disjoint next opportunity shown in details remains advisory. The five ms wall-clock cutoff can vary results across hosts.
* On a 144-piece recorded field, 35 desktop projection iterations gave median/p95/p99/max milliseconds of 4.13/14.40/20.85/23.00 scalar and 0.22/0.39/0.64/0.76 batched. This isolates the camera geometry kernel. Direct line seed 71 sweep navigation took 0.30/14.57/35.88/52.85 ms, with evaluation 0.016/2.35/7.16/33.72 ms. Sensor age was 71.6/164.9/227.7/249.5 ms. The telemetry includes scheduling stalls. A nominal budget is not a hard real-time guarantee.
* Use the pocket policy by default. First obtain stable 1× physics and repeat randomized pair order on an unloaded worker, with fault injection, depletion, misses and human captures. Then validate actual intake overlap during curved entry and calibrate the dense speed prior. Measure real geometry, pickup rate, hopper sensing, wheel slip, exposure and Orin inference before enabling any physical trial. No acceptance target has been established statistically.

### Planning deadline regression

Under load the original differential rover bump test returned no route. Both an archive of d451f45 and the experimental tree reported `planning_timeout` on the first cycle. The 20 ms budget, expansion limit, grid edges, corner checks and final path verification remain unchanged. A* now precomputes the least unavoidable extra terrain cost along each axis. For any step, the increase in either bound cannot exceed that edge's extra cost. The maximum of both is safe even on diagonals. The planner adds this bound to ordinary octile distance only for weighted maps with a spanning strip. On the existing crossing fixture the straight route was unchanged in both directions. Forward expansions fell from 1,429 to 90. Ten desktop calls per version gave 20.31 vs 10.47 ms median with no deadline in the diagnostic. The regression also runs with the normal deadline.

## Desktop trial results

Eight-second MapleSim windows. Each row is one attempt. Times in seconds except p95 navigation in milliseconds. RTF is physics seconds per elapsed second. Stop is observed speed below 0.1 m/s through last pickup, including startup and any safety stops. Omitted counts unsampled time, large jumps and intervals longer than 150 ms across the entire trial. Keys count changes in selected target IDs. Plan counts cycles with both a plan and replan reason. A dash means unavailable. A pass means the harness assertions passed. Timing and counts on unsteady workers are diagnostic only.

|Scenario and policy|Check|RTF|Pieces|First|Last|Max gap|Stop|Omitted|Keys|Plan|Nav p95|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|pairs/crowd-31 pocket|FAIL|0.402|10|0.782|6.501|3.005|6.399|0.0|3|4|39.088|
|pairs/crowd-31 sweep|FAIL|—|—|—|—|—|—|—|—|—|—|
|pairs/dense-31 pocket|pass|1.055|24|4.619|5.904|0.708|3.269|0.021|21|12|28.408|
|pairs/dense-31 sweep|FAIL|0.653|0|—|—|—|—|0.0|9|13|53.991|
|pairs/line-31 pocket|pass|1.003|6|1.001|3.308|1.21|0.796|0.062|1|7|13.573|
|pairs/line-31 sweep|pass|0.999|6|1.605|3.4|0.58|0.709|0.041|1|6|20.06|
|pairs/single-31 pocket|pass|0.83|1|1.396|1.396|—|0.475|0.044|0|5|10.591|
|pairs/single-31 sweep|pass|0.981|1|1.69|1.69|—|0.592|0.089|0|4|21.034|
|pairs/wall-31 pocket|FAIL|1.001|0|—|—|—|—|0.0|0|0|1.811|
|pairs/wall-31 sweep|FAIL|1.001|0|—|—|—|—|0.0|0|0|7.329|
|wall-31 corrected sweep|pass|1.001|1|7.522|7.522|—|4.603|0.02|3|7|17.444|
|pairs/wide-31 pocket|pass|0.957|7|2.603|6.808|3.597|4.226|0.0|13|9|15.043|
|pairs/wide-31 sweep|FAIL|—|—|—|—|—|—|—|—|—|—|
|held/dense-71 pocket|pass|0.953|24|4.517|7.415|1.299|4.509|0.022|22|14|32.322|
|held/dense-71 sweep|pass|1.211|15|3.5|4.402|0.39|2.391|0.216|5|9|49.711|
|held/line-71 pocket|pass|1.0|6|2.005|6.304|2.098|2.688|0.022|6|13|27.537|
|held/line-71 sweep|pass|1.026|6|1.197|3.201|0.801|0.748|0.113|2|6|14.569|
|held/wide-71 pocket|pass|1.14|9|1.7|2.28|0.409|0.682|0.057|13|8|16.731|
|held/wide-71 sweep|pass|1.172|7|2.218|3.93|1.301|1.454|0.192|3|6|12.856|
|scored/competing-97 pocket|pass|0.874|8|4.08|7.815|2.096|2.857|0.222|11|10|23.561|
|scored/competing-97 sweep|pass|1.014|10|1.599|2.299|0.397|0.552|0.042|1|7|14.498|
|scored/dense-97 pocket|pass|0.789|12|7.704|7.993|0.169|4.899|0.292|17|12|26.288|
|scored/dense-97 sweep|pass|0.565|18|5.294|7.595|0.517|2.874|0.223|6|11|41.269|
|scored/line-97 pocket|pass|1.003|5|2.393|7.807|4.098|3.866|0.024|9|13|24.837|
|scored/line-97 sweep|pass|1.117|6|2.985|6.292|1.206|3.044|0.275|5|10|31.319|

Seeds 31 and 71 used the initial follow-up score. Seed 97 used the revised score. The wall correction was tested separately. The references use the same launcher and pocket policy within each pair. These are not twelve identical-build comparisons against a pristine checkout. Worker stalls and startup pose errors matter. There is one pair per scenario and seed, no confidence interval and no robust 25%, 40% or 30% claim. The revised dense reference and sweep were especially far below real time. A higher count under those conditions does not establish a gain. The test population does not cover all requested scenarios. No 100-pair physics study was completed.

### Portable two-pane replay

Run the following command on a completed pair. It also writes a single portable.html containing the two original inspector documents. The playback clock and controls are shared. The portable file can be opened after moving it away from the run folders. This packaging is offline and has no effect on control timing.

```bash
.venv/bin/python scripts/sim/replay.py sim_output/held/line-71/pass/trial.json --out sim_output/held/line-71/pass/replay.html --compare sim_output/held/line-71/base --portable
node tools/inspector/collection_check.js sim_output/held/line-71 portable.html
```

### Interruption and negative controls

Six-second bridge runs used seed 103 for actors and cameras, with the candidate enabled. The harness stopped following 194 ms after bridge process termination. In the manual trial the receiver went idle 42 ms after release and speeds were already below 0.08 m/s by the next check. A subsequent stick command took 850 ms to reach 0.25 m/s. The manual run logged ten Java loop overruns including one robotPeriodic of 75 ms and simulationPeriodic of 60 ms. The measurement includes network sampling and simulation scheduling. The takeover delay needs investigation even though the smoke assertion passed. Disabled intake collected zero over 2.99 m maximum displacement. Disabled assist moved at most 0.025 m and collected zero. Each case passed once. RTF respectively 1.10, 1.13, 1.22 and 0.86. None of these is a guaranteed hardware bound.

```bash
for mode in kill-bridge manual no-intake no-assist; do
  fixture=line
  if test "$mode" = manual || test "$mode" = no-assist; then fixture=single; fi
  nt_bridge/.venv/bin/python scripts/run_full_sim.py --team-repo ../2026-rebuilt-sim --perception-python .venv/bin/python --fixture "$fixture" --seconds 6 --limited-jit --sweeps --camera-seed 103 --seed 103 --"$mode" --out sim_output/safety/"$mode"
done
```

### Verification at handoff

The checkpoint suite passed 737 Python tests with three skips. The last completed full run during development had 759 passes, three skips and two failures. One was the rover terrain deadline, reproduced on the baseline. After the heuristic change the focused final run covering terrain, collection and measurement passed all 31 tests. The other was the original inspector pixel check at cycle 877. In Drive view a crossing robot obscured the route, leaving 41% of sampled pixels blue against a 60% assertion. The assertion remains in place. The final full-suite attempt was interrupted before a summary. NTCore interoperability passed 3/3 and offline decisions passed 27/27. The physics replay checks and both linked and portable comparison browser checks passed. Java ran 126 tests on pristine team code and 134 on the patched code. Both had the same three failures in FieldTargetsTest, RobustShotModelTest and ShotEvaluatorFixtureParityTest. All seven patches reapplied to the documented base and produced an identical tree.
