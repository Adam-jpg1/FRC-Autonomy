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
