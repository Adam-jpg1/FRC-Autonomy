# Claude Code handoff — Phase 1 execution

Start here on `phase-1-execution`. This branch supersedes the local bundle instructions in earlier reports. No bundle or prior simulation artifacts are needed. Implementation checkpoint 2c06cbb extends b0663ea. Read [execution diagrams, measurements and runner details](EXECUTION_PHASE1.md), [receiver contract](RECEIVER_CONTRACT.md) and [collection history](COLLECTION_CONTINUITY.md). Keep collection strategy frozen for execution comparisons. Use desktop loopback only. Keep competition activation disabled and leave both main branches alone.

## What changed

* Python app and NT transport trace decision sequences through direct and bridged publication. Java validates coherent endpoints, retains final cancellation authority and uses the team Autopilot and CTRE drivetrain. A pose and speed cap do not carry the Python velocity vector, intermediate path or terminal velocity. PathPlanner can choose a different route.
* Endpoint remains default. Simulation-only rolling updates retain short-align controller state for compatible corrections. Reinitializing the profiled yaw controller on frequent endpoint changes had suppressed rotation. Pathfinding still rebuilds. Trajectory and velocity alternatives were screened offline only.
* Patch 12 adds execution tracing and compatible updates. Patch 13 synchronizes optional disabled reset acknowledgment with gyro updates after a measured 6.13° bias. Patch 14 locks intake fixture changes against physics stepping after a dyn4j concurrency failure. Preserve the watchdogs, release barriers, collision vetoes and operator priority.
* See scripts/sim/motion_fixture.py, execution_report.py, execution_plot.py, gamepad.py and tests/test_execution_phase.py. Use the existing inspector and generated replay.html. The human input path has synthetic smoke coverage only.

## Fresh WSL Ubuntu checkout

Use a new Linux directory with Git identity configured for git am, JDK 17, Python 3.12 with venv, and access to both repositories and the Gradle vendor repositories. For browser tests also install Node and Playwright Chromium as in COLLECTION_CONTINUITY.md.

```bash
git clone --branch phase-1-execution https://github.com/Adam-jpg1/FRC-Autonomy.git
git clone https://github.com/ronin7447/2026-rebuilt.git
cd FRC-Autonomy
git -C ../2026-rebuilt worktree add --detach ../execution-team c2ba38a0694f364879c63880ed584896c09a12b6
TEAM="$(realpath ../execution-team)"
git -C "$TEAM" am "$PWD"/team_patches/*.patch
test "$(git -C "$TEAM" rev-parse 'HEAD^{tree}')" = 5beea6660145a5de92c4be67b0e3161f3d32a10b || exit 1
python3.12 -m venv nt_bridge/.venv
PY="$PWD/nt_bridge/.venv/bin/python"
"$PY" -m pip install numpy pytest pyntcore==2026.2.2
"$PY" scripts/sync_navgrid.py --team-repo "$TEAM"
"$PY" scripts/download_field_layout.py --variant welded
(cd "$TEAM" && bash gradlew assemble)
"$PY" -m pytest -q tests/test_execution_phase.py
(cd "$TEAM" && bash gradlew test)
```

The tree check compares all tracked content with local team commit 73d71880e09f23b280da2a5e220e254119ca6fad. Reapplied commit IDs can differ. Java test exits nonzero for the three existing failures listed below. Run the following separately with fresh output directories.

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
```

## Evidence and next decisions

Three controlled pairs reduced starts from 202 to 4. Median final half-second heading error fell from 71.42° to 0.17° and lateral error from 4.07 to 0.41 cm. Publication-to-request p95 stayed near 20 ms. New-stick movement to 0.25 m/s took 121–141 ms. These desktop results do not establish hardware performance.

Endpoint versus rolling pickups were 6/6 line, 15/15 offset, 24/24 adjacent, 17/16 wide, 36/28 dense, 1/1 wall and 0/0 corner. Seed 311 finished 53 pieces in 21.696 versus 8.264 seconds with zero compatible updates in either run. Do not attribute that difference to the change. Of 65 instrumented attempts, 61 exited successfully. Two corner failures, one crowded movement failure and one physics exception remain in the record. After locking, rolling collected 12 and passed, endpoint collected 13 and failed movement.

Last full regression had 835 Python passes and three skips, three real NT passes, bridge smoke and 27 offline passes. Java passed 135/138 versus pristine 123/126. FieldTargetsTest, RobustShotModelTest and ShotEvaluatorFixtureParityTest failed in both. See scripts/check.sh for the split Python 3.10 and 3.12 regression environments.

1. Repeat paired live runs in alternating order, retaining failed starts and clock qualification. Stress intake transitions and reproduce crowded vetoes without weakening safeguards.
2. Correlate accepted sequence, controller restart, field request and physical response. Separate pathfinding handoffs from short alignment. Measure dense and wide variance before changing any defaults.
3. Only prototype expiring bounded references in isolated simulation with local validation, takeover and fault injection. Keep endpoint as fallback until live evidence supports promotion. Phase 2 remains pending.
