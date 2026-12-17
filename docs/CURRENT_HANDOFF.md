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
- Tests at the Phase 2 checkpoint (2d153b1 and later doc commits): Java 159
  (156 passed, the 3 known baseline failures); pytest
  1023 passed, 2 skipped; `test_decisions.py` 27/27; real-ntcore tests 3
  passed; bridge smoke check OK.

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

**Phase 2 checkpoint (final build da8e49a, evidence 2d153b1):**
- Matched seeds against Phase 1 (report 6c): crowd 177 vs 181 fuel,
  contacts we started 29 vs 383; crossing 48 vs 50 fuel, started 17 vs
  44; 60 s crowd seed 2: 4 contacts (0 started) vs 211 (118).
- **Open regression, not promoted:** the parked fixture's stay-put check
  fails 10/10 at da8e49a (93e3df5 passed 10/10). The rover slides along the
  robot to 0.024 m. Causes: the circumscribing-circle model with the
  escape rule "do not get worse", and false velocity from footprint
  centre drift while we rotate (report 6b). Escape-ratio arm passes 9/10
  but breaks one unseen-guard unit test and has no crossing/crowd runs.
  First Phase 3 item.
- Recordings, portable replays, screenshots and the browser check:
  `evidence/phase2/` and `evidence/phase2_evidence.tar` in the p1
  worktree (untracked, not durable; regenerate with report section 13).

Held bench jobs (`scratchpad/jobs.hold`): p3 cross_v9, crowd_v9 at
6eb012f. Wanted next: escape-arm crossing and crowd at d51b737.

## Phase 3 status (`phase3-intelligent-collection`, pushed; see docs/PHASE3_REPORT.md)

Rebased on the Phase 2 checkpoint (1f353f1). Commits since: 07426b5,
b5abed8, a60d6e7, bbe25c0, 598cfae (benchmark, scan mode, report draft, sim
arm), then:
- 9894569 search points escape a robot's margin decisively (ratio 0.5);
  fuel and goal routes unchanged. Parked stay-put check 0/10 -> 8/10, worst
  clearance 0.265 m. Crossing difference vs da8e49a is within run-to-run
  variation (2 x 10 seeds each, p 0.3-0.4). KEPT (default).
- 3854590 / aa7a2bc zero-velocity test (2 sigma) and clipped-drift rule:
  fix offline parked-turn false velocity, but live crowd contact time
  9.2 s -> 57.6 s (p = 0.047). OFF by default; sim arm FRC_SIM_ZEROV.
- 57540ab staging near blocked fuel: OFF by default; sim arm FRC_SIM_STAGE.
  Staging alone (10 seeds): 153 fuel, contact 13.6 s vs 9894569 146/180
  fuel, 1.6/7.6 s; selected in 1.8% of cycles. No gain; stays off.
- Crowd analysis (evaluation only): 66-80% of goal_blocked fuel really had
  a robot within the clearance; the seed-3 pinch was reversing into space
  an untracked robot entered after we looked (visibility memory limit).
  Motion-aware evidence was tried and not committed (caps all reversing
  with one 70 degree camera).

Tests at aa7a2bc: pytest 1043 passed, 2 skipped; decisions 27/27.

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

## Keep moving (team requirement: never stand still when a safe, productive move exists)

See PHASE3_REPORT section 6.
- 1e938ca: escape and reposition moves made without a route are now
  published. They used to produce no goal, so Java got zero motion.
- da3fa6a, 87d9a6f: escapes respect the team navgrid.
- 5c5905c: crossing holds, and yields capped to zero, hand over to keep-moving.
- b24c61e, 45053e0: tactical time-aware local planner
  (`frc_perception/tactical.py`). It samples 24 directions x 4 speeds,
  uses the same react-then-brake safety model as the roboRIO veto with the
  configured margins, and scores by cost-to-go with nearby robots blocked.
  It picks directions by observed space and takes over routes that the
  visibility cap would make crawl.
- Opt-in: `navigation.keep_moving` (`FRC_SIM_KEEP=1`). Benches
  `tac2/{parked,cross,crowd}` at 45053e0 run against `keep5` (87d9a6f).
  Promote only if contacts and contact time do not rise.

## Next

1. Remaining parked failures (seeds 3 and 8 at 3854590): an unclipped
   close-range centre drifting 0.36 m in 0.5 s. Log the box and projected
   centre per detection in the parked fixture to find the cause.
2. Travel within the camera's view: heading follows travel when the intake
   does not need to lead (crowd pinch, PHASE3_REPORT 3.6).
3. Contact metric: debounce episodes before counting "we started".
4. Policy baseline on tuning seeds, then the held-out evaluation.
