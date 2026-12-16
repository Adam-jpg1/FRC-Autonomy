# Current handoff

Updated at each verified milestone. Read this first after an interruption.

## Where things are

- Branch: `phase2-predictive-navigation` (pushed). Latest verified commit:
  see `git log -1 origin/phase2-predictive-navigation`.
- Preserved: `phase1-execution-dev` 11b152d, `phase-1-execution` e910728,
  `main` fe26bf4. None of them are modified.
- Team integration: `team_patches/0001–0019` on `ronin7447/2026-rebuilt`
  c2ba38a reproduce the tested Java tree (6375cb5…). Java tests: 159 run,
  only the 3 known baseline failures (FieldTargetsTest, RobustShotModelTest,
  ShotEvaluatorFixtureParityTest).
- Tests at 6063641: pytest 995 passed, 2 skipped. `test_decisions.py`
  27/27 at b6a1d43 (re-run at the checkpoint).

## Phase 2 status

Done and measured (simulation):
- Footprint robot centres, partial-box handling, ID kept across blind gaps,
  calibrated prediction uncertainty, parked-robot hold, versioned
  `Jetson/RobotTracks`, time-indexed Java veto (patch 0017).
- Hold-guard escape fix (93e3df5) and stationary search-turn guard
  (b6a1d43).
- Turn guard, crowd, two 10-seed repeats each side: all contacts
  2334 → 304, contacts we started 298 → 80, fuel 439 → 344 (−22%).
  Crossing: contacts we started 22 → 14. **Kept.** With the guard the rover
  spends ~95% of crowd time making room or holding (a Phase 3 problem).
- Missed vetoes (deduplicated): mostly pushing against robots no camera has
  seen (453 of 486 in the crowd). Needs coverage or a Java stall detector.
- box_fit robot centres (6063641, opt-in): offline centre p50 3–4x better,
  parked-while-turning velocity 0.28 → 0.06 m/s, 0.5 s prediction 0.23 →
  0.11 m. Live paired runs queued (`scratchpad/p2/batch3.sh`, worktree
  `/home/user/p2boxfit`: crowd, parked, cross with box_fit).

In progress:
- Batch 2 (`scratchpad/p2/batch2.sh`):
  1. Phase 1 trajectory-accuracy regression (`tbench_p2`).
  2. Crowd repeats with the guard (`crowd_turn_r2`) and without it
     (`crowd_fix_r2`, worktree `/home/user/p2preguard` at 93e3df5).
  3. Uncrowded live collection (`live_p2`).
  4. Faults and takeover (`faults_p2`).
- Batch 3 (`scratchpad/p2/batch3.sh`, starts after batch 2): box_fit live.
- Recordings, the 60 s crowd demo and browser checks, all to run after the
  benches finish (not alongside them).
- Final `docs/PHASE2_REPORT.md` (currently a draft).

Known open problems, moving to Phase 3:
- Crowded field: 38–72% of cycles report no feasible route. Collection
  stays below the Phase 1 endpoint architecture (median 16–21.5 vs 35).
- Some trials fail a harness check after a full-length run. The reason was
  not recorded before c67e50d; `closed_loop_smoke.py` now stores it in
  `metrics["error"]`.

## Bench metrics

`docs/bench_metrics/phase2/*.json` hold per-trial metrics, truth contacts
and a manifest for every Phase 2 run. Regenerate with:

```bash
python scripts/sim/archive_metrics.py <bench_dir> docs/bench_metrics/phase2/<name>.json --label "<what>" --commit <sha>
```

Raw trial folders (replays and decision logs, several GB) live in the
session scratchpad and are not durable.

## How to run benches

Run from a frozen worktree with the gitignored data copied in:
`data/field_layout.json`, `data/field_layout.json.source.json`,
`data/fields/navgrid_7447.json`. Run one sim at a time (NT port 5810), and
never edit the `--team` repo while a bench runs.

```bash
python scripts/sim/execution_bench.py --team <patched team repo> --out <dir> --live crowd --seeds 1 2 3 4 5 6 7 8 9 10 --seconds 30 --arms motion --variant single:FRC_SIM_ROBOT_CENTER=footprint
python scripts/sim/crowd_summary.py A=<dirA> B=<dirB>
python scripts/sim/veto_classify.py <dir>/live-*/motion-*/
```

## Next

1. Summarize live_p2 and faults_p2; archive to docs/bench_metrics/phase2.
2. Summarize batch 3; decide box_fit default.
3. Recordings and browser checks.
4. Final Phase 2 report; push.
5. Create `phase3-intelligent-collection` from that checkpoint.
