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
- Tests at da8e49a: pytest 1019 passed, 2 skipped; `test_decisions.py` 27/27.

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
- **Close-range robots unobserved** (fix 3e4cf0d → b9464fb, corrected by
  e360482 → 7d30e94): a robot box cut by the image bottom is bounded by the
  ground point under the bottom row (`tests/test_close_range_robot.py`).
- **Benches from 12-16 05:48–06:27 are withdrawn.** An orphaned perception
  process published `Jetson/*` beside every trial (heartbeats went
  backwards; Java restarted the stream from rest every few cycles). The
  "close-range fix cuts contacts to 3–6" and "crossing 0 fuel" results were
  both artefacts. Trials with a backwards heartbeat are now unqualified
  (c3f32e3) and the runner stops leftovers after each job. Raw folders moved
  to `scratchpad/contaminated/`.
- Clean reruns of c3f32e3 (final code before today's fixes), 10 seeds:
  crossing 50 fuel / 115 contacts / 26 started / worst −0.068 m; parked
  0 contacts but worst 0.008 m and the rover froze in most seeds; crowd
  162 fuel / 187 contacts / 44 started.
- 7dde639: moving-search rotation held near a robot (parked worst 0.008 →
  0.271 m) -- but it exposed a freeze: a side-clipped robot's 1.22 m partial
  circle covered our start (`start_in_collision`, 8/10 seeds stuck).
- 7afbb29 (port of d9c95c7) + da8e49a: the start refusal is judged on where
  robots were seen, and for clipped-only tracks on the measured visible
  point. pytest 1019 passed / 2 skipped, decisions 27/27.

Queue (`scratchpad/runner.sh` reading `scratchpad/jobs.txt`, log
`scratchpad/runner.log`; frozen worktrees `/home/user/wt/<sha>` from
`scratchpad/wt.sh`): p2 crowd_guard (7dde639); p2 parked_v9, cross_v9,
crowd_v9 (da8e49a); p2 cross_preclose (adf6f02); p3 parked/cross/crowd_v9
(6eb012f = Phase 3 + the same fixes).

Still to do for Phase 2: judge da8e49a on parked/cross/crowd, update
report 6b with clean numbers only, recordings and the 60 s crowd demo
(after the benches), browser checks, readiness, push.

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
