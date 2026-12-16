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
  we started 66 vs 33 in one 10-seed run. Repeat (`crowd_shadow_r2`):
  156 fuel, 305 contacts (39 we started), 54.8 s in contact, against the
  pre-shadow repeat's 177 / 136 (33) / 3.4 s. The contact rise reproduces;
  most of it is the defender pinning a rover that stays in place.
- **Close-range robots unobserved (found while tracing crowd contacts).**
  A robot within 0.9–1.05 m of our centre fills the bottom of the image; its
  ground range was refused, so the robot pressing on us produced no
  observation. When box jitter lifted the edge a few pixels the frame edge
  was ranged as its contact and the observation landed 0.25–0.9 m off.
  Fix 3e4cf0d (Phase 3 branch; cherry-picked as 871a38c on adf6f02 and
  d75cbe1 on 724f56f in detached worktrees): a robot box whose lower edge
  is within the clip margin of the frame bottom is bounded by the ground
  point under the bottom row and reported partial (wide occupancy).
  `tests/test_close_range_robot.py`. Live crowd verification queued.

Queue (`scratchpad/queue5.sh`, log `scratchpad/queue5.log`, one sim at a time):
1. `p2/crowd_noxclose` (pre-shadow 724f56f + close fix, `/home/user/p2noxclose`).
2. `p2/crowd_close` (adf6f02 + close fix, `/home/user/p2close`).
3. `p3/crowd_close` (Phase 3 3e4cf0d, `/home/user/p3close`).
4. `p3/cross_close`, `p3/parked_close` (3e4cf0d); `p3/cross_start` (d9c95c7).
5. `p3/b0_policies` (policy baseline, `/home/user/p3bench` eeeac00).
6. `p3/b1_search` (spin vs scan, `/home/user/p3scan` f88733c).

Still to do for Phase 2: choose the Phase 2 crowd configuration from items
1–3 (pre-shadow vs shadow, each with the close fix), cherry-pick the close
fix, recordings and the 60 s crowd demo (after the benches, never
alongside), browser checks, remove the draft banner, readiness, push.

## Phase 3 status (local branch `phase3-intelligent-collection`, not pushed)

- Resumable collection benchmark with named suites and disjoint
  tuning/held-out seeds (`scripts/sim/collection_bench.py`).
- Moving-search "scan" mode (opt-in, `navigation.search_moving_mode`).
- d9c95c7: `start_in_collision` judged on where robots were actually seen;
  a predicted sweep over our position is escaped. Live crowd
  (`crowd_start`, 10 seeds): 170 fuel, 279 contacts (93 we started) vs
  shadow 173 / 305 (66): no fuel gain; not decided.
- 3e4cf0d: close-range robot observation fix (above).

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

1. Summarize the queue as it completes (`scripts/sim/crowd_seeds.py`,
   crowd_summary.py, parked_summary.py, veto_classify.py); archive to
   docs/bench_metrics.
2. Decide the Phase 2 crowd configuration; finish recordings, browser
   checks, report; push.
3. Rebase Phase 3 onto the final Phase 2 commit; decide d9c95c7 from
   crowd/cross/parked; push the Phase 3 branch.
