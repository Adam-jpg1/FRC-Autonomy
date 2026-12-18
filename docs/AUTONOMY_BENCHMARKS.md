# Reproduction and acceptance

Use [setup](PHASE1_HANDOFF.md) with branch autonomy-engineering-takeover. Replace the old patch count and tree check. From the checkout with a sibling team clone, JDK 17, Gradle dependencies, Python 3.12 with pyntcore 2026.2.2 and NumPy, run in WSL or Linux.

```bash
git -C ../2026-rebuilt worktree add --detach ../takeover-team c2ba38a0694f364879c63880ed584896c09a12b6
TEAM="$(realpath ../takeover-team)"
git -C "$TEAM" am "$PWD"/team_patches/*.patch
test "$(git -C "$TEAM" rev-parse 'HEAD^{tree}')" = dd6b29db0b4e0155335b55d831c9015a061ea325 || exit 1
PY=nt_bridge/.venv/bin/python
"$PY" scripts/sync_navgrid.py --team-repo "$TEAM"
"$PY" scripts/download_field_layout.py --variant welded
(cd "$TEAM" && bash gradlew test)
```

The Java command reports three fixture failures. Use fresh output directories. This launcher records exit status even on failure.

```bash
mkdir out-takeover
run_takeover_trial() {
  local name=$1 status=0
  shift
  "$PY" scripts/run_full_sim.py --team-repo "$TEAM" --execution motion --nt direct --coverage --trace-execution --limited-jit --sample-20ms --settle --sync-reset --physics-duration --seed 71 --out "out-takeover/$name" "$@" || status=$?
  echo "$name $status" >> out-takeover/status
}
actor=$(PYTHONPATH=scripts/sim "$PY" -c 'import benchmark,json; print(json.dumps([benchmark.CROSS]))')
run_takeover_trial line --fixture line --seconds 8
FRC_SIM_ACTOR_GO=1 run_takeover_trial syncA --fixture line --actors "$actor" --seconds 8
FRC_SIM_ACTOR_GO=1 run_takeover_trial syncB --fixture line --actors "$actor" --seconds 8
FRC_SIM_ACTOR_GO=1 FRC_SIM_KEEP=1 run_takeover_trial syncKeep --fixture line --actors "$actor" --seconds 8
run_takeover_trial manual --fixture line --seconds 4 --manual
run_takeover_trial waves --fixture waves --seconds 30
"$PY" scripts/sim/acceptance.py out-takeover/status
```

The status report returns nonzero for any incomplete, unqualified, assertion-failing or contact-bearing trial. A qualified smoke result is insufficient for safety acceptance. Keep launcher exit, smoke assertion, timing and contact evidence separate. For the parked diagnostic use single, six seconds, and the parked actor in takeover_results.json without --blocked. The old blocked control expects immobility. For the legacy crossing omit FRC_SIM_ACTOR_GO. Use d987dc6 with its 20 patches for the reference.

## Results

[Trial data](takeover_results.json) preserves all eleven initial attempts. Each met the runner clock bounds. Four passed smoke. Both line runs collected six. Legacy crossing collected zero in both arms with two incidents each. The actors started at different y coordinates (1.21 and 1.32 m). With synchronized release both repeats began at (7.4, 1). They collected six and zero with 0.256 and 0.968 seconds of sampled overlap. Tactical collected two with 0.120 seconds of overlap. All three require contact review. Four parked diagnostics collected zero without overlap. Tactical maximum displacements of 3.54 and 2.85 m did not solve the pickup. Early parked runs overlapped regression work including a local NT smoke test. Treat them as diagnostics only.

Timing uses elapsed ticks times 4 ms. Contact duration integrates the previous sampled overlap until the next sample. Pair duration sums actors. Union duration counts elapsed time once. Incident grouping still uses a 300 ms host-time separation. Pose and actor samples are asynchronous, contact penetration is geometric and approach speed does not determine responsibility. In the candidate legacy crossing at host 4.10 s the first incident had approximately 0.0001 m/s approach by us and 1.78 m/s by the actor. Earlier positioning may still have been avoidable.

Keep seeds and active options fixed. Thread scheduling, network arrival, sensor phase and physical contacts still vary. The collection benchmark now rejects incompatible resumes including changed source digests. It does not fingerprint every external dependency. Keep separate folders and do not pool different builds by seed. For a pinned prediction time advance the existing inspector on physics time and check track identity before comparing with truth.

## Recovery experiments

Use a full clone with the f03f2a5 ancestor and the interpreters from [status](AUTONOMY_STATUS.md).

```bash
"$PY" scripts/sim/visibility_profile.py > visibility.json
PYTHONPATH=. "$PY" scripts/sim/camera_azimuth.py
"$PY" scripts/sim/crossing_summary.py docs/crossing_audit.json
"$PY" scripts/sim/acceptance.py out-cross/manifest.txt > attempts.json
"$PY" scripts/sim/crossing_summary.py attempts.json
"$PY" scripts/sim/route_profile.py out-cross/*/trial.json
```

Each manifest line contains the directory relative to the manifest and the integer launcher exit code, e.g. `front83 1`. Nonzero gate exits are expected for mixed results. Use the second summary for actor trials requiring a pickup. Preserve assertion failures separately from infrastructure, timing and safety. The historical 15 had nine smoke passes, four of which had contact. Five passed all gates. Ten had sampled overlap. The 13 debounced episodes remain unresolved. An onset heuristic cannot assign physical responsibility. Even externally initiated contact fails the strict sampled-contact gate.

[Desktop comparison](visibility_recovery.json) uses Python 3.12, seed 7447, alternating order with 60 samples per arm and workload. The external audit ZIP was unavailable. This is an independent experiment. No physical inference, network or scheduler is in the loop. The tactical fixture constructs a planner per sample before timing. A live controller can reuse cost fields. Do not extrapolate absolute times. All 4,440 speed-cap records and 120 chosen velocity/hold tuples matched across arms. Fixed and varied 24-direction probes required three and four mask builds respectively instead of 24. Raw occupancy masks held 27,360 and 36,480 bytes. Eight 160×80 boolean masks would require at most 102,400 bytes excluding object overhead, distance samples, cached kernels and working buffers. First probe traced peak rose from 469,216 to 568,448 bytes. Allocation probes are separate from timing.

| Desktop p95 ms | f03f2a5 | Recovery |
|---|---:|---:|
| Fixed single | 5.76 | 3.72 |
| Fixed 24 | 96.37 | 10.88 |
| Fixed five-robot tactical | 106.57 | 16.72 |
| Varied single | 4.70 | 1.97 |
| Varied 24 | 82.73 | 12.16 |
| Varied five-robot tactical | 106.78 | 21.87 |

Before optimizing the cost field, an exploratory cProfile run on 20 varied tactical samples recorded 818 ms cumulative choose time. Cost fields consumed 561 ms (40 calls), speed caps 198 ms (480 calls), including 153 ms uncached mask builds (78 calls). Observation took 73 ms outside choose. This profile overlapped other activity and is for prioritization only. Isolated 160×80 cost fields on 30 randomized maps then took 6.85 ms median versus 20.57 ms. All 130 field comparisons including smaller maps were bit-identical. These measurements exclude profiler overhead analysis. In live runs, grid searches and other navigation work still miss deadlines. The 15 ms target is unmet.

### Evidence and experimental controls

* Full evidence remains default. `--evidence diagnostic` skips HTML on qualified smoke success while retaining decisions. `--evidence fast` additionally compresses those decisions with hash verification. These levels use the same capture path so safety evidence survives. Video and comparison force full rendering. Existing batch retention still applies. Avoid reusing output directories.
* `FRC_SIM_ROUTE_BUDGET=1` shares the earlier of the route and planning deadlines across grid calls, including candidate generation time. It remains opt-in. A fake clock left 5 ms of 20 after 15 ms and prevented a fresh fallback search after 23 ms. Hysteresis took two searches instead of three. The cutoff cannot preempt a running search or mandatory safety checks. Stress testing exposed recovery starvation on a blocked rover route. Do not promote until recovery can resume over successive ticks.
* Before this branch the launcher wrote a boolean into `FRC_SIM_FRESH`, which run.py interprets as seconds. Fresh starts forced one second, other starts zero. Startup comparisons were confounded. Now `FRC_SIM_FRESH_PERCEPTION` controls process launch. Specify `FRC_SIM_FRESH=1` to reproduce the old fresh exposure lifetime. Leaving it unset uses the profile (10 seconds). This is clear-space memory, never proof of absent moving actors. Runtime metadata records overrides.
* Synthetic azimuth sweep at 3 m, one zero-heading robot, no noise, a one-degree grid and nominal cameras gave 75/360 forward, 150 front/rear, 137 split, 154 at +45/−135, 151 at 0/150 and 212 split plus rear. All missed both direct lateral bearings. These are target visibility counts including bumper extent, not field coverage percentages. No physical layout recommendation follows.
