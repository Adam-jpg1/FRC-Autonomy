# Collection corridors in held teleop simulation

Local experiment based on 28d5d58. The team worktree is 30d082b on c2ba38a. All eight patches remain unchanged, including the prior driver instrumentation patch. Physical activation and virtual controller defaults are unchanged. No field hardware, trained detector, human driver or scoring evidence was used.

## What happened in the old clips

I checked sampled frames against the retained decisions, physics ticks and receiver samples. Times below are host seconds from assist request. The earlier 25 fps capture included browser startup and delays. The replacement clips already used physics stepping. They still show pauses because the underlying commands and pose estimates changed.

* Line 71 covered 8.124 observed physics seconds. At 1.05 s the robot was moving at 1.96 m/s with PATHFIND and a 66-value path sample. At 2.18 it was IDLE at 0.01 m/s after three pickups with a no-fuel rotation decision. At 3.27 it had six pickups, travelling at 1.69 m/s with a single-piece decision. The later SHORT_ALIGN search rotated with little translation from about 4.32 to 7.58. The dry tail alone was 4.72 physics seconds.
* Wall recovery covered 7.692 physics seconds. At 1.16 the planner had switched to search with 0.98 m/s measured. At 2.38 it was stationary, then at 3.44 PATHFIND approached the angled wall pose at 0.92 m/s. Between 4.73 and 6.16 perception was unavailable and the receiver idle. Ticks advanced from 6083 to 6121, only 0.152 physics seconds during 1.43 host seconds. This includes a sensor/processing failure alongside the inefficient maneuver.
* Prior adaptive wide run started with a 12-track pocket, reported stale pose at 1.29, a nine-track pocket at 2.41 and 0.54 m/s, a single-piece decision at 3.47 and 0.21 m/s and search at 4.54 after three pickups. Observed goal changes above receiver thresholds numbered 10, 6 and 17 for line, wall and wide respectively. The wide trace included six changes of heading correction sign. Missing or inconsistent velocity samples covered 18%, 63% and 40% of these windows. NT samples cannot identify individual motor requests or count exact command restarts.

The Java receiver checks validity, coherent timestamps, recent heartbeat and obstacles. It replaces its child above 1 cm or 1 degree, requests zero after completion and holds until a change. Autopilot can choose a zero-end-speed PathPlanner route or short alignment. Java owns the drivetrain. The Python proposal, its velocity and its path are diagnostic intent. The endpoint protocol cannot impose a continuous curved path or guarantee a nonzero terminal speed. The two routes remain separate in the inspector. No receiver or watchdog relaxation was used.

## What changed

The local full-simulation launcher defaults to the experimental corridor planner. The alternatives are --density, --sweeps and --adaptive. CollectionConfig in frc_perception/collection.py holds the assumptions. The camera supplies synthetic projected detections. Ground truth and pickup counters are only used downstream for evaluation.

* Corridors stores up to 256 cells of confidence evidence at 0.2 m resolution. Each new track exposure contributes a distributed kernel with maximum fusion, three-second decay and a penalty for an estimated forward lip crossing or another robot occupying the cell. This is a heuristic occupancy estimate. Neither the mass nor the number of predicted contacts measures actual inventory.
* Up to twelve bearings, a three-second horizon and a soft 5 ms evaluation budget bound the proposal search. Each candidate tests forward lip coverage once per cell. The 0.84 m opening with 0.055 m edge reserve, 0.43 m front offset, no extension and seven pieces/s service ceiling are configurable assumptions. Half-meter bins limit expected pickup credit. Score includes turn, opposing velocity, travel time and adjacent evidence. Selected passes continue 0.65 m beyond the last supported position where clearance allows. The prior leg is preferred while useful. Angled wall passes require forward motion and room to exit, with a revisit cooldown.
* A feasible route still has to pass the team's map, planning and safety checks. When no candidate is proposed, search uses four neutral-zone viewpoints with decaying visit penalties and recent density, through ordinary route selection. It holds the selected bearing stable through a search leg. Safety vetoes, failures and blocked routes can still stop translation. No minimum speed was added.
* The inspector's optional collection and intake layers show evidence, estimated contacts, search destination, predicted coverage and recent physical intake coverage in purple. Purple is sampled geometry, not confirmation. Open decision details to inspect proposal and receiver evidence. The comparison maps the shared physics clock independently into each host timeline and maps events back. The normal inspector retains Host time for diagnosing stalls.

## Reproduction in Windows WSL2

From an administrator PowerShell on Windows if needed, run `wsl --install -d Ubuntu-24.04`. Use Ubuntu's Linux filesystem and run one simulator at a time. Keep the laptop powered and other CPU-heavy jobs idle. Dependencies need network access on first installation. Commands below assume a fresh directory, authorized GitHub access and the local bundle copied to ~/phase3a2.bundle. The bundle depends on the existing team-integration history.

```bash
sudo apt update
sudo apt install -y git openjdk-17-jdk python3-venv nodejs npm ffmpeg
mkdir -p ~/frc-sim && cd ~/frc-sim
git clone -b team-integration https://github.com/Adam-jpg1/FRC-Autonomy.git
git clone https://github.com/ronin7447/2026-rebuilt.git
cd FRC-Autonomy
git fetch ~/phase3a2.bundle phase3a2:phase3a2
git switch phase3a2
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
(cd "$TEAM" && bash gradlew --console=plain build -x test)
"$PY" scripts/run_full_sim.py --team-repo "$TEAM" --nt direct --limited-jit --fixture transition --physics-duration --seconds 20 --seed 133 --camera-seed 0 --out sim_output/demo --video
node tools/inspector/clock_check.js sim_output/demo/replay.html
explorer.exe "$(wslpath -w "$PWD/sim_output/demo")"
```

Open replay.html locally. The WebM encoder uses fixed physics steps of 1/30 s and rounds up the final frame. It can take longer than playback. Use a new output folder each time. The following three batches retain each failure and return nonzero on unqualified timing. Run all three even if one fails.

```bash
bench() {
  "$PY" scripts/sim/phase3a_trials.py --team-repo "$TEAM" --original ../phase3a/original --sweeps ../phase3a/sweeps --trajectory "$@"
}
bench --cases transition distraction --seconds 20 --seed 133 --out sim_output/main
bench --cases concentrations irregular regions recovery --seconds 20 --seed 141 --out sim_output/mixed
bench --cases standard crowd --seconds 12 --seed 152 --out sim_output/match
"$PY" scripts/sim/throughput.py sim_output/{main,mixed,match}/*/* > sim_output/metrics.json
p=sim_output/main/transition
"$PY" scripts/sim/replay.py "$p/trajectory/trial.json" --out "$p/trajectory/replay.html" --compare "$p/original" --portable --physics-compare
node tools/inspector/trajectory_check.js "$p/trajectory/portable.html"
"$PY" scripts/run_full_sim.py --team-repo "$TEAM" --nt direct --limited-jit --fixture wall --start 6 .7 0 --sweeps --physics-duration --seconds 8 --seed 31 --out sim_output/wall-geometry
```

The last command is a legacy geometry diagnostic. The mixed wall-distraction fixture is the strategic comparison. Seeds drive the harness and actors. The matched synthetic camera seed is zero. In the absence of noise or scripted actors, changing a seed alone does not generate a new distribution. Repeated runs can diverge due to live scheduling.

## Initial batch results

These are diagnostic counts of physical pickups, one attempt per arm per row. No row yielded a timing-qualified three-way comparison. Of 24 attempts, two timed out waiting for the fresh post-reset decision, 21 finished outside the clock tolerances and only irregular sweeps qualified. I kept all failures. An acceptable observed factor is 0.95–1.05 overall and 0.85–1.15 across each rolling one-second interval. The latter permits normal delivery jitter while rejecting major bursts and stalls. It includes delivery effects. Ticks come through NT, rather than direct instrumentation of the physics callback. Wall-clock watchdogs and live sensor expiry remain active. Timing failures invalidate statistical comparisons even with a similar total tick span.

| Fixture | Seed | Requested physics s | Density | Sweep | Corridor | Corridor observed s | Pickups/s | Pickups/m | Longest dry s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Concentrations |141|20|50|42|52|19.98|2.60|1.84|4.30|
| Irregular |141|20|25|29|35|19.90|1.76|1.46|3.90|
| Competing regions |141|20|38|38|38|19.84|1.92|1.33|3.08|
| Wall distraction |133|20|39|timeout|40|19.92|2.01|1.70|3.70|
| Center recovery |141|20|timeout|31|36|19.94|1.81|1.42|3.63|
| Depletion transition |133|20|46|45|39|19.90|1.96|1.65|4.00|
| Six robots |152|12|18|11|6|11.93|0.50|6.41|6.10|
| Standard |152|12|28|60|42|11.88|3.54|2.84|2.10|

Rates use observed physics spans and include all recorded time after the last pickup. The termination tick can be newer than the last pose sample. Unknown motion intervals are excluded from distance, so pickups/m may be inflated, especially with crowding. Actors and passive contact can also move fuel into the intake. Standard sweep reached the 60-piece simulation hopper at 10.836 observed seconds. No scoring or unlimited hopper is assumed.

| Corridor | Translating % | Stationary % | Unknown % | Goal changes above threshold | Heading correction sign changes | Observed one-second factor range | Candidate p95 ms | Perception p95 ms |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Concentrations |94.75|1.16|4.08|21|9|0.70–1.37|8.04|163|
| Irregular |96.02|3.98|0.00|21|6|0.86–1.18|5.68|104|
| Regions |92.18|2.30|5.53|22|12|0.60–1.44|7.33|136|
| Distraction |82.53|11.53|5.94|20|9|0.59–1.42|5.92|131|
| Recovery |86.08|4.55|9.37|22|10|0.50–1.58|7.03|142|
| Transition |89.45|2.05|8.50|21|11|0.85–1.34|6.81|154|
| Crowd |12.17|76.57|11.26|18|4|0.42–1.74|6.80|210|
| Standard |79.35|5.46|15.19|11|5|0.36–1.64|8.01|161|

Translation means sampled planar speed of at least 0.1 m/s. Useful progress is a stricter condition. These numbers cannot establish the 95% target. Acceleration and jerk in throughput.py are finite differences of sampled chassis velocity, sensitive to NT duplication and timestamp jitter. Neutral objective spans measure intent including intervening holds. Search/single labels, threshold crossings and revisited grid cells are proxies. They do not prove depletion, unnecessary stops, controller restarts or successful coverage. The candidate timing distribution covers recorded evaluations only, and the 5 ms check is between rays. The two-CPU quota worker used 1.48–1.92 CPU equivalents overall, perception alone 0.33–0.58 with 49.7–58.8 MiB peak sampled RSS. Cgroup throttled time increased by 0.37 s per host second during crowd versus 0.06 on irregular. These desktop measurements cannot predict Jetson performance.

### Failure analysis

* Transition started with an estimated heading of −0.18 rad versus −0.107 rad physical. The committed lane ended at (10.65, 2.11), well to the side of the first two groups. Only four pieces were collected at 3.52 host seconds. At 6.92 the planner changed to neutral:2 with 16 tracks and 49 evidence cells. None of those cells was within 1.5 radians of heading. The pass evaluator finished in 1.08 ms with zero choices. At 7.42 it selected a new dense pass. The fallback was caused by the available approach directions, not an empty camera. Eleven heading corrections changed sign versus two for density. Increased translation did not compensate for the lost coverage.
* Crowd started with 69 fuel tracks and a crossing hold. Of the recorded proposals 140 began with “no feasible route”. At 0.68–2.72 host seconds sampled decisions showed start-in-collision and SHORT_ALIGN near (6, 3.8). At 4.79–6.11 the same pattern recurred near (6.1, 3.6). At 6.77 and 7.44 the crossing evaluator still found no clear action. At 8.93 the robot waited for an occluded track. It remained near (6.5, 3.2) from 9.64 through 12.53. Stationary samples included 5.46 physics seconds FOLLOWING SHORT_ALIGN and 3.02 FOLLOWING PATHFIND. FOLLOWING alone cannot prove motor output or distinguish a physical blockage from conservative tracking. The observed factors for original, sweep and corridor were about 0.76, 0.94 and 0.94. Safety gates stayed active.
* On standard, the density run included more than three observed seconds of arrival stops. Corridor eliminated that particular pattern but still lost to sweep. No matched human or hardware trials are available.

The next experiment should measure executed velocity requests and command interruption reasons alongside the signed clearance to every tracked obstacle. Verify possible false start-in-collision states before changing any guard. Then compare a short entry leg with a revalidated exit against the committed straight corridor. Use a dedicated faster worker with the same contact model, qualified repetitions and held-out layouts before considering a receiver extension. A production recommendation requires higher physical throughput under those conditions.

### Separate 20 ms sampling diagnostic

I repeated the irregular case sequentially with this desktop-only subscription option after the main batch and video recording.

```bash
bench --cases irregular --seconds 20 --seed 141 --sample-20ms --out sim_output/diagnostic
"$PY" scripts/sim/throughput.py sim_output/diagnostic/*/* > sim_output/sampling.json
```

| Arm | Initial pickups | Repeat pickups | Host factor range | Server publication factor range | Observed tick age p95 ms |
|---|---:|---:|---|---|---:|
| Density |25|14|0.26–2.14|0.25–2.13|126|
| Sweep |29|38|0.61–1.39|0.67–1.31|81|
| Corridor |35|32|0.53–1.49|0.64–1.42|111|

The ranking reversed between sweep and corridor. The repeat also failed timing qualification. For the diagnostic the harness records the atomic tick value and NT server and local timestamps. The published tick range uses distinct server timestamps, while the harness reads the latest value every 20 ms of host time. The age includes clock conversion, delivery, publisher cadence and polling. It is not network transit alone. Publication irregularity remains visible even with server times. These samples cannot separate JVM scheduling from physical callback timing. Keep the diagnostic out of a combined performance average.

### Playback and verification

The two 1024×576 WebM recordings were encoded offline from the existing inspector. ffprobe counted 598 frames at 30 fps and 19.933 seconds in each file, within one frame of the 19.900 s transition and 19.920 s wall-distraction observed source spans. The elapsed physics counters at termination were 20.000 and 20.020. The difference reflects time between last observation and exit. Both runs recorded zero decision cycle gaps inside the recorded window. The comparison browser check exercised seek at 1, 3, 2 and 1 physics seconds with both layers on the candidate. I checked the synchronized screenshot and six sampled frames per recording. The shared clock never adds decisions to fill missing samples.

Extract each replay archive as a directory. Individual arm folders have replay.html when there are samples. The trajectory folder also has comparison.html wherever both original and candidate replays exist. The transition portable.html embeds both runs and can be moved independently. The evidence archive contains machine-readable summary metrics, timing failures, logs and the comparison screenshot. Use the trial JSON and decision logs in the replay archives to regenerate the per-cycle samples with throughput.py.

All eight patches applied sequentially against the reviewed base in a temporary Git index. The resulting tree matched 30d082b. The Java rerun completed 134 tests with 131 passes and three existing failures in FieldTargetsTest, RobustShotModelTest and ShotEvaluatorFixtureParityTest. Offline decisions passed 27/27. The Python run concurrent with encoding had one failure in test_desirability_is_separate_from_feasibility (the far pocket was not selected), 773 passes and three skips. This test uses the real host clock with a 20 ms planner deadline. No assertion, timeout or live control setting was loosened.

The final isolated run of `PYTHON=/tmp/frc310/bin/python bash scripts/check.sh /tmp/frc312/bin/python` passed 774 tests with three skips in 193.46 s. The same planner feasibility assertion passed unchanged. All three real NTCore tests passed in the second interpreter and the bridge smoke test passed. This is evidence of load sensitivity, not proof of the precise cause of the earlier failure. The fresh Windows installation procedure is provided for reproduction. The verified runs were on Linux with a prepopulated WPILib/Gradle cache, JDK 17, Python 3.12 for direct NT simulation and Python 3.10 for the perception regression suite.
