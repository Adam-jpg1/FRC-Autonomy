# Team 7447 autonomy checkpoint

Resume on [autonomy-performance-recovery](https://github.com/Adam-jpg1/FRC-Autonomy/tree/autonomy-performance-recovery). Based on f03f2a522db2028029be24cd2e289cebdecbdd84. Hardware activation remains disabled.

## Performance recovery checkpoint

**Navigation has failed acceptance.** [Measurements](recovery_trials.json) and [microbenchmarks](visibility_recovery.json) are separate. See [benchmark methodology](AUTONOMY_BENCHMARKS.md) for details. The independent audit ZIP was unavailable. Tests here compare the checked-in ancestor directly with an independently implemented optimization.

* Phase 0 separates visibility TTL from process startup, records simulation settings, distinguishes sampled safety from smoke status, and adds post-run evidence modes. Nine sequential Java/MapleSim motion/coverage runs used eight physics seconds, synthetic cameras, seed 83 and camera seed 83. All qualified for timing. Five passed smoke, four met strict acceptance. Eight sampled incidents in five trials remain unclassified. No conclusions about preventability from onset alone.
* Phase 1 keeps all 22 Java patches unchanged. Python tactical recovery now uses measured field velocity when present. Mirrored synthetic ±2 m/s lateral slides invalidate the straight 3.5 m/s candidate that a zero request would have allowed. Java still projects measured speed onto the requested direction. No new takeover or hardware measurements.
* Phase 2 removes redundant visibility and cost calculations, fixes dormant-track position blending and rotates turn history with corrected poses. The noiseless 2.8 s occlusion test reduced a 0.70 m reappearance error below 1e-8 m. A 90° pose correction no longer invents a 5.236 rad/s turn. Reacquisition requires a new observation. Unseen returns remain hazardous.
* Phase 3 strategies remain unchanged pending collision acceptance. One five-actor trial picked up 16 pieces in eight seconds with contact. No demonstrated throughput gain or hardware result.
* Python 3.10 passed 1,206 tests with three skips after gating the experimental grid cutoff. Python 3.12 NTCore passed 3/3. Bridge smoke and offline 27/27 passed. Both generated replays passed clock controls. Pristine Java passed 123/126 and patched Java 160/163. The same FieldTargetsTest, RobustShotModelTest and ShotEvaluatorFixtureParityTest assertions failed in both. Patch reconstruction matched the tree below.

| Trial | Pickups | Episodes | Overlap s | Min clearance m | Navigation p95 ms |
|---|---:|---:|---:|---:|---:|
| f03f2a5 front | 0 | 2 | .520 | −.007 | 19.83 |
| Front repeat | 0 | 1 | .800 | −.012 | 22.25 |
| Front with look | 0 | 1 | .624 | −.004 | 24.15 |
| f03f2a5 split | 5 | 0 | 0 | .216 | 41.16 |
| Split repeat | 5 | 0 | 0 | .082 | 41.39 |
| Split with look | 5 | 0 | 0 | .098 | 33.87 |
| Dense, split, five actors, tactical escape | 16 | 2 | .716 | −.027 | 39.56 |
| Earlier front development run | 0 | 2 | .648 | −.012 | 22.53 |
| Earlier split development run | 5 | 0 | 0 | .194 | 32.26 |

The first two development runs (front and split in JSON) preceded the cost-field rewrite and flag separation, with shared route budget and one-second visibility lifetime. The repeats (front2 and split2) used fast evidence. Reference trials used the current harness with the reviewed perception checkout. Reference route counters are unavailable. Look means the existing optional turn toward capped travel, not a general hazard scan. There is one run per treatment. No causal timing or safety gain is established. In the first front run at 4.36 host seconds the command requested rotation with zero translation, the last track was near the far edge and contact began at 4.40 s. Before the second onset at 7.21 s there were no actor observations in the preceding three seconds. The crowd trial missed 94 planning deadlines in 209 cycles. Route p95 there was 9.68 ms while navigation reached 39.56 ms. Splitting the cameras advanced first tracking from 1.26 s to 0.02 s in the development pair, at the expense of rear coverage.

Use the crossing function below with `FRC_SIM_ROUTE_BUDGET=1` and `FRC_SIM_FRESH=1` for candidate trials. Add `FRC_SIM_LOOK=1` for look and `FRC_SIM_SPLIT_YAW=30` for split. For reference use `--jetson-repo` with a separate f03f2a5 checkout containing the same map and welded layout. For crowd use benchmark.CROWD instead of [benchmark.CROSS], fixture dense, split and FRC_SIM_KEEP=1. Keep the cutoff off for ordinary use. Fresh launch previously changed the visibility lifetime. HTML regeneration alone took 0.366–0.398 s on three trials, small compared with 15.4–17.6 s launcher wall time. No persistent-worker speedup is claimed.

## Current implementation and phase gates

Read [architecture](AUTONOMY_ARCHITECTURE.md), [receiver contract](RECEIVER_CONTRACT.md), [benchmark methodology](AUTONOMY_BENCHMARKS.md) and [incident analysis](CROSSING_INVESTIGATION.md). This page supersedes older checkout instructions and patch counts.

| Phase | Progress | Unresolved gate |
|---|---|---|
| 0 | Physics-clock duration, sampled pair and union contact durations, synchronized actors and fresh perception, manifest fingerprints and storage budgets | Scheduling, camera RNG consumption, physics contacts and sensor timing still vary. Samples are asynchronous. |
| 1 | Endpoint remains default. Opt-in motion preserves independent translation and yaw. Java owns validation, watchdogs, collision veto and takeover. Patch 21 clears inhibited translation and checks track counts. Patch 22 rejects malformed counts and deeper same-step contacts. | Brake projection still assumes momentum in request direction. Validate measured-vector braking, communication faults and recovery. |
| 2 | Exposure-pose visibility and empty-view checks, per-track tactical clearance and offline forecast evaluation | Failed acceptance. Side ingress can precede detection. Returning actors can remain unseen past the prediction horizon. No general collision-free result. |
| 3 | Configurable coverage and rolling passes, memory and neutral-zone search. No strategy promotion. | Parked detours, corner reach, dense/wide variability and search time. No verified 20% advantage. |
| 4 | Synthetic front, rear and split experiments. Replay rejects missing camera inputs. | Real dual-camera detector accuracy, calibrated mounts, heat and compute cost unknown. |
| 5 | [Calibration and profiling tools](AUTONOMY_HARDWARE_READINESS.md) | Measure intake opening, pickup efficiency, camera timing, braking, traction and Jetson scheduling on hardware later. |
| 6 | SDL input, bounded Xbox log validation and replay. See [driver procedure](EXECUTION_PHASE1.md). | No matched human trials. |
| 7 | Existing simulation defender is a test actor. | Selectable competitive defensive strategy and legality unverified. No new defensive authority. |
| 8 | [Migration guide](AUTONOMY_NEXT_SEASON.md) and synthetic alternate field, footprint and piece tests | A second season has not been exercised end to end. |

## Historical evidence at the takeover checkpoint

[Machine-readable crossing results](crossing_audit.json) retain all 15 eight-second attempts. All met timing bounds, nine passed smoke and ten had contact, totaling 13 debounced incidents. A smoke pass alone does not qualify a run. Each row below uses only fresh starts. Error columns are medians of per-trial medians. Latencies are medians of trial p95 values in milliseconds. Stationary time includes legitimate stops.

| Synthetic layout | Trials | Pickups | Incidents | Overlap s | Stationary s | Position m | Velocity m/s | Forecast at 0.5 s, m | Navigation | Tracking | Publish to request |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Front | 4 | 2 | 5 | 2.292 | 1.604 | 0.173 | 0.470 | 0.323 | 24.94 | 1.80 | 20.39 |
| Split forward | 5 | 25 | 0 | 0 | 1.740 | 0.179 | 0.492 | 0.300 | 37.91 | 3.06 | 20.44 |
| Front and rear | 1 | 0 | 1 | 0.672 | 1.876 | 0.136 | 0.490 | 0.285 | 28.40 | 2.69 | 20.74 |

Two synthetic 70° cameras at ±30° detected lateral traffic earlier. This trades rear coverage for frontal coverage and exceeded the 33 ms navigation budget. One warm-start split trial had contact. Retain the experiment behind FRC_SIM_SPLIT_YAW. The first four forward-camera trials had no observed actor before first impact. Returning actors had stale tracks roughly 2.6–3.2 s old. Physical inevitability and avoidable idle time remain unclassified. The groups have few independent seeds.

* [Initial trials](takeover_results.json) include parked diagnostics, line and crossing failures. Four parked trials collected zero with no sampled contacts. Two synchronized crossings collected six and zero with 0.256 and 0.968 s overlap.
* [Endurance and manual results](takeover_endurance.json) include 27 pickups over 30.004 s from 36 scheduled pieces, 9/9/18/27 at 5/10/15/30 s and 19.216 s search-labelled time. Scripted replenishment is synthetic. Manual release to idle was 40.5 ms, stationary 484.3 ms and new stick to 0.25 m/s 142.4 ms.
* Last full implementation suite passed 1161 Python tests with three skips, three NTCore tests and bridge smoke. A subsequent empty-view refinement passed 64 focused tests. Pristine Java passed 123/126 and the 22-patch build passed 160/163. FieldTargetsTest, RobustShotModelTest and ShotEvaluatorFixtureParityTest failed in both. Storage verification uses focused tests without rerunning physics.

## Fresh checkout and reconstruction

Use Linux or WSL with Git identity configured for git am, JDK 17, Python 3.12 with venv, and access to the Gradle and vendor repositories. Python 3.10 is the perception regression environment. Keep build and trial folders on the Linux filesystem.

```bash
git clone -b autonomy-performance-recovery https://github.com/Adam-jpg1/FRC-Autonomy.git
git clone https://github.com/ronin7447/2026-rebuilt.git
cd FRC-Autonomy
git -C ../2026-rebuilt worktree add --detach ../takeover-team c2ba38a0694f364879c63880ed584896c09a12b6
TEAM="$(realpath ../takeover-team)"
git -C "$TEAM" am "$PWD"/team_patches/*.patch
test "$(git -C "$TEAM" rev-parse 'HEAD^{tree}')" = e602efad12222d93fb1f1747d56b7c48f7d9997f || exit 1
python3.12 -m venv nt_bridge/.venv
PY="$PWD/nt_bridge/.venv/bin/python"
"$PY" -m pip install numpy pytest pyntcore==2026.2.2
"$PY" scripts/sync_navgrid.py --team-repo "$TEAM"
"$PY" scripts/download_field_layout.py --variant welded
"$PY" -m pytest -o addopts='' -q tests/test_{benchmark_storage,decision_trace,collection_bench,execution_phase,cross_errors,exposure_visibility}.py
(cd "$TEAM" && bash gradlew test)
```

The Java tree is identical to local checkout crossing-safety 1ed2d32. Reapplied commit IDs vary. Expect nonzero Gradle status for the three documented failures. For manual replay and comparison use a fresh output path each time.

## Reproduce the difficult cases

Use loopback only. The default benchmark interface is endpoint unless explicitly overridden. Motion, coverage, keep-moving and sensor variations are experimental. Run sequentially.

```bash
actor=$(PYTHONPATH=scripts/sim "$PY" -c 'import benchmark,json; print(json.dumps([benchmark.CROSS]))')
run_crossing() {
  local label=$1
  shift
  FRC_SIM_FRESH=1 FRC_SIM_ACTOR_GO=1 "$PY" scripts/run_full_sim.py --team-repo "$TEAM" --nt direct \
    --limited-jit --execution motion --coverage --trace-execution --fixture line \
    --actors "$actor" --sample-20ms --settle --sync-reset --fresh-perception \
    --physics-duration --seconds 8 --out "out-cross/$label" "$@"
}
run_crossing front83 --seed 83 --camera-seed 83
FRC_SIM_SPLIT_YAW=30 run_crossing split83 --seed 83 --camera-seed 83
run_crossing rear83 --seed 83 --camera-seed 83 --rear
"$PY" scripts/sim/cross_audit.py out-cross/front83 > out-cross/front83/audit.json
```

Front83 and rear83 previously failed pickup and had two and one incidents respectively. Keep their nonzero exits. Use actor seed 71 with camera seed 0 for the reference. Mirror y coordinates 1 and 7 to 6.6 and 0.6 with actor seed 137 and camera seed 0. Remove --fresh-perception to study contamination. FRC_SIM_KEEP=1 enables experimental tactical escape. The registered fixtures and implementations live in scripts/sim/benchmark.py, fixtures.py, tests/test_sim_camera.py, test_cross_errors.py and test_exposure_visibility.py.

## Benchmark storage

```bash
"$PY" scripts/sim/collection_bench.py --team "$TEAM" --out out-bench --cases line cross \
  --seeds 71 83 --seconds 8 --keep-replays 1 --reserve-mib 512 --log-mib 32 --dry-run
```

Remove --dry-run only when ready for physics. Use a new output root for changed code or trial settings. The collection batch runner retains every trial.json and appends every attempt to results.jsonl. aggregate.json groups attempt counts, measured counts, summed pickups and representatives by case, policy, variant and outcome. Failed, incomplete, unqualified, contact-bearing and clean completions have separate quotas. Retries stay visible. Direct run_full_sim.py launches preserve their original outputs.

The runner checks free space before each attempt and polls the output reserve and individual process logs during simulation. Caps are polling limits with possible overshoot. Existing decision rotation is 36,000 records per file, ten files per run by default. Verified gzip replaces process, resource and decision logs after shutdown. The first N representatives per group keep full renderings. Later attempts may lose only regenerable replay.html and replay.webm in newly owned folders. No sweep of old runs. The inspector reads compressed decisions directly. Regenerate with `"$PY" scripts/sim/replay.py DIR/trial.json --out DIR/replay.html`. Archive the batch root before reclaiming raw samples. Team-side vendor logs, Gradle and browser caches remain separate. Monitor them before long runs.

## Engineering order

1. Reproduce the side-entry and returning-actor failures with synchronized per-tick bumper telemetry. Measure detection lead time, stale-track recovery, and whether a feasible escape remained before contact.
2. Validate measured-vector braking and post-veto acceleration under lateral and reverse motion. Repeat takeover, reconnect and fault injection. Preserve local authority.
3. Compare side observation maneuvers and camera layouts on rear ingress and five-robot traffic. Profile navigation and reduce the 37.91 ms split-view p95 before promotion.
4. After navigation acceptance, optimize productive sweeps, remaining-area memory and search discovery. Use paired held-out seeds, actual pickups per simulated second, clearance and sustained waves. Keep human superiority unclaimed until matched driver data exists.
