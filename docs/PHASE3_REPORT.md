# Phase 3: holonomic collection and crowded decision-making

> **Draft, in progress.** Results here are from the Java/MapleSim closed-loop
> simulation unless a line says otherwise. No physical robot, camera or
> Jetson was used. `docs/PHASE3.md`, `PHASE3A.md` and `PHASE3A2.md` describe
> earlier experiments under the old endpoint interface; they are history,
> not this phase.

Branch `phase3-intelligent-collection`, from the Phase 2 checkpoint
(`phase2-predictive-navigation`).

## 1. Audit of the existing collection policies

Seven policies exist, selected by `run_full_sim.py` flags and
`navigation.collection` settings:

| policy | flag | module | what it does |
|---|---|---|---|
| coverage | `--coverage` | `coverage_planner.py` | beam of straight intake passes from the current pose, ranked by expected contacts per second, up to 3 legs projected |
| corridors | `--trajectory` | `corridors.py` | collection corridors with a continue/replace transition rule |
| sweeps | `--sweeps` | `collection.py` | rolling straight strips through fuel groups |
| adaptive | (none) | `collection.py` | pocket ranking with adaptive pass length |
| density | `--density` | `navigation.py` | fuel-density pockets (the Phase 2 default) |
| refine | `--coverage --refine` | coverage + refinement of the travel heading |
| swerve | `--coverage --swerve` | coverage with intake yaw decoupled from travel (`swerve.py`) |

Findings:
- Every policy was tuned and judged under the old endpoint interface, which
  rebuilt Java commands 54–185 times per trajectory. Most comparisons used
  one seed and few were timing-qualified. There is no statistically
  supported winner.
- The policies duplicate the candidate scoring (expected contacts, travel
  time, turn cost) in three modules with different constants.
- `CollectionConfig.search_regions` holds four REBUILT field coordinates
  and `throughput = 7.0` is an assumed intake rate. Both are game-specific
  or unmeasured and belong in the game pack or robot profile.
- The live benchmark (`execution_bench.py`) always runs `--coverage`, so
  Phase 1 and 2 collection numbers are coverage-policy numbers.

## 2. Benchmark

`scripts/sim/collection_bench.py` runs physical-pickup trials in the
Java/MapleSim closed loop, one trial per (case, policy, variant, seed), in a
randomized order within each seed. It keeps a manifest of pending,
completed, failed and unqualified trials and resumes after an interruption.
Per-trial metrics (`scripts/sim/collection_metrics.py`): pieces at 5, 10,
15, 30, 60 s; time to 50/80/90/100%; idle time (pickup gaps over 1 s plus
the unfinished tail); path length; fuel per second and per metre; heading
reversals; replans; no-route and hold time; contacts from the physics log.

Suites:
- `uncrowded`: single, line, dense, wide, irregular, concentrations,
  competing, wall_group, corner, depleted, isolated.
- `traffic`: cross, repeat (crossing robot plus a second pass), side_exit
  (parked robot beside the exit), crowd (five robots).

Seeds: tuning 101–106; held-out 201–208, used only for the final
evaluation. Simulator truth is used only for evaluation and never reaches
the autonomy policy.

Trial length matters. Phase 2 report section 6a shows that the
unseen-space speed cap costs 0.7–1.9 s at the start of every trial (the
space beside the front bumper corners has never been seen from rest). In an
8 s trial that dominates; Phase 3 uses 12–30 s trials and reports the start
period separately.

## 3. Root causes found so far

### 3.1 Crowd stall: predicted occupancy over our own position (fixed, d9c95c7)

In the five-robot crowd the rover spent about 95% of the time holding or
"making room". In crowd seed 1 (Phase 2, 30 s) the planner rejected 3291
candidates as `start_in_collision` and almost nothing else. The logged
frame: robot #2 last seen 1.03 s earlier, 1.30 m away, closing at
0.36 m/s. The planner brought it to the present (0.90 m) and swept it 0.75 s
ahead as solid circles, so our own centre was 0.29 m from the inflated
obstacle edge, under the 0.30 m deep-overlap limit.

The deep-overlap refusal exists for a real collision or a sensor error. It
is now judged on `physical_obstacles()` (robots where they were actually
seen: no growth, no lead, no sweep). A predicted or stale circle over our
start is escaped by the existing A* rule (clearance must strictly increase
on every step until free). A real overlap is still refused
(`tests/test_start_escape.py`).

One existing test (`test_unseen_guard.py::test_a_look_that_ends_without_a_detection_still_counts_for_that_place`)
reached its stop-and-look through this refusal. With the fix the rover does
not need to look there: it keeps 1.25 m from the lost robot's last position
(old code: 1.18 m) and gets further toward its goal. The test's invariant,
never a second look for the same place, is kept (at most one look). The
look-by-place memory itself now needs a scenario that reaches a look
without a planner refusal.

Live verification: queued (`crowd_start`, `cross_start`, `parked_start`).

### 3.2 Moving search drives backwards into unseen space (opt-in fix)

In wide seed 75 (Phase 2) the worst capped stretch was "searching while
moving": the rover spun continuously at 1 rad/s while translating, so its
only camera faced away from the travel direction about half the time and
the unseen-space cap held it at 0.35 m/s. `navigation.search_moving_mode =
"scan"` sweeps the heading within ±25° of the travel direction instead
(`tests/test_search_scan.py`). Default stays "spin" until a live comparison.

### 3.3 Sweep starts translate off the camera axis (open)

When a coverage pass starts, the rover translates toward it while its
heading turns toward the pass heading, up to about 66° off the nose; the
cap slows it. Open design question: lead the heading toward the travel
direction during the transition, then turn to the pass heading.

## 4. Results

Pending: policy baseline (`b0_policies`), crowd/cross/parked with d9c95c7.
