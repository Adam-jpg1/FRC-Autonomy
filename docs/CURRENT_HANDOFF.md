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
- Tests at adf6f02: pytest 997 passed, 2 skipped; `test_decisions.py` 27/27.

## Phase 2 status

Done and measured (simulation):
- Footprint robot centres, partial-box handling, ID kept across blind gaps,
  calibrated prediction uncertainty, parked-robot hold, versioned
  `Jetson/RobotTracks`, time-indexed Java veto (patch 0017).
- Hold-guard escape fix (93e3df5) and stationary search-turn guard
  (b6a1d43, **kept**: crowd contacts we started 298 → 80, fuel −22%).
- Missed vetoes (deduplicated): mostly pushing against robots no camera has
  seen. Needs coverage or a Java stall detector.
- box_fit robot centres (opt-in): offline 3–4x better centres; live parked
  run moves 3.3 m with 0 contacts (footprint: 0.12 m); crossing has a third
  of the contacts but a worse worst overlap. **Stays opt-in.**
- Uncrowded loss against Phase 1 explained (report 6a): start-from-rest
  speed cap plus off-axis travel during sweep starts and moving search.
- Crowd freeze (seeds 4 and 9): a stale duplicate robot track. First fix
  4272eb6 deleted the duplicate: freezes gone, but contacts we started
  rose 32 → 86 and it broke tests/test_track_reacquire.py. Replaced by
  adf6f02 (kept, left out of collision checks only): freezes gone; contacts
  we started 66 vs 33 in one 10-seed run, 45 of them in one seed with a
  robot approaching outside the camera's view. A repeat
  (`crowd_shadow_r2`) and crossing run (`cross_shadow`) are queued to
  decide.

Queue (`scratchpad/queue2.sh`, log `scratchpad/queue2.log`, one sim at a time):
1. `p3/crowd_start` (Phase 3 candidate d9c95c7, worktree `/home/user/p3cand`).
2. `p2/crowd_shadow_r2` (adf6f02, worktree `/home/user/p2excl`).
3. `p3/cross_start`, `p3/parked_start` (d9c95c7).
4. `p2/cross_shadow` (adf6f02).
5. `p3/b0_policies` (Phase 3 policy baseline, worktree `/home/user/p3bench`
   at eeeac00; resumable manifest).

Still to do for Phase 2: decide adf6f02 from the repeat, recordings and the
60 s crowd demo (after the benches, never alongside), browser checks,
remove the draft banner, readiness section, push.

## Phase 3 status (local branch `phase3-intelligent-collection`, not pushed)

- Resumable collection benchmark with named suites and disjoint
  tuning/held-out seeds (`scripts/sim/collection_bench.py`).
- Moving-search "scan" mode (opt-in, `navigation.search_moving_mode`).
- d9c95c7: `start_in_collision` judged on where robots were actually seen;
  a predicted sweep over our position is escaped. Root cause of the crowd
  stall: 3291 `start_in_collision` rejections in one 30 s crowd trial.
  Live verification queued (item 1 above).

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

1. Summarize the queue as it completes (crowd_summary.py, parked_summary.py,
   veto_classify.py); archive to docs/bench_metrics.
2. Decide adf6f02 for Phase 2; finish recordings, browser checks, report; push.
3. Rebase Phase 3 onto the final Phase 2 commit; decide d9c95c7 from
   crowd/cross/parked; push the Phase 3 branch.
