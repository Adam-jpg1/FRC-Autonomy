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

## 3. Findings and changes

Each item below was reproduced in a trace before it was changed, and each
change has a focused test that failed first. All live numbers are from the
Java/MapleSim closed loop, 10 seeds per bench, motion-reference arm,
footprint robot centres.

### 3.1 Crowd stall from predicted occupancy over our own position

Fixed before this phase started and shipped in Phase 2 (`7afbb29`, then
`da8e49a`); see Phase 2 report section 6. Listed here only because the
earlier draft of this report described it.

### 3.2 Parked fixture: search routes slid along the robot (`9894569`)

Phase 2's final build failed the parked fixture's own stay-put check in
10/10 trials (Phase 2 report section 6b). The rover starts inside the
parked robot's safety margin; with the escape rule "clearance must not get
worse", search routes slid around the robot face, gaining a hair per grid
step, to 0.024 m. A decisive escape for every plan broke a lost-robot
approach (`tests/test_unseen_guard.py`), so the ratio is now per plan:
search points use `search_escape_min_outward_ratio = 0.5`, fuel and goal
routes keep 0 (`tests/test_escape_outward.py`).

| parked, 10 seeds | stay-put check passed | contacts | worst clearance | moved p50 |
|---|---|---|---|---|
| da8e49a (Phase 2 final) | 0/10 | 0 | 0.024 m | (moved in all) |
| 9894569 | 8/10 | 0 | 0.265 m | 0.03 m |
| 3854590 (+ 3.3) | 8/10 | 0 | 0.243 m | 0.10 m |

Crossing looked worse in the first run (contacts we started 40 vs 17). A
repeat of both builds shows that is run-to-run variation: the SAME
da8e49a build gave 17 and then 36. Pooled over 20 trials each, the
difference in contacts we started (+1.3 per trial) and in fuel (-0.45 per
trial) has permutation p = 0.40 and 0.32. Kept.

| crossing, 2 x 10 seeds | fuel | contacts | we started | worst |
|---|---|---|---|---|
| da8e49a run 1 / run 2 | 48 / 47 | 214 / 229 | 17 / 36 | -0.063 / -0.135 m |
| 9894569 run 1 / run 2 | 41 / 45 | 246 / 179 | 40 / 39 | -0.058 / -0.093 m |

### 3.3 False velocity of a parked robot while we turn (`3854590`, now opt-in)

Trace (offline `close_parked_turn`, then the live parked runs): the first
unclipped centres of a parked robot wobbled 9 cm in 0.17 s while the rover
turned. The tracker fitted 0.54 m/s at 1.5 sigma, clipped views then
coasted the track along it, and the hold guard "made room" from a robot
that never moved. Two rules:

- `velocity_zero_below_sigma = 2.0`: a robot speed below 2 sigma reads
  zero; the velocity sigma is kept, so the prediction region still grows.
- A velocity window holding only clipped boxes: motion within the
  clipped-centre bound (0.45 m over the 0.6 s window) reads zero.

Offline tracking bench (5 seeds; simulation): close_parked_turn velocity
error 0.50 -> 0.00 m/s, centre error 0.149 -> 0.064 m; brake 0.118 ->
0.002 m/s; prediction p50 at 0.5 s 0.228 -> 0.216 m with 95% coverage
kept; the other scenarios unchanged; brake/reversal correction time
unchanged (67 ms). In 20 noisy runs a parked robot showed false motion
(>0.3 m/s) in 56 -> 21 frames; a robot starting from rest is detected at
0.75 m/s just as fast (0.17 s p50); a steady 0.3 m/s robot reads zero in
1% of cycles (9% at 3 sigma, which is why 2 was chosen).

Live crowd, 2 x 10 seeds each (simulation): with both rules on, contact
time 57.6 s vs 9.2 s for 9894569, 7 vs 2 of 20 trials over 1 s of contact
(permutation p = 0.047), contacts we started 71 / 59 vs 19 / 35; fuel
166 / 212 vs 146 / 180. A safety regression, so both rules are OFF by
default (`velocity_zero_below_sigma = 0`, `clipped_drift_is_not_motion =
False`; sim arm `FRC_SIM_ZEROV`) and not promoted. Likely mechanism, not
yet traced per contact: slow movers read as parked lose their predicted
sweep and the crossing check's moving-robot handling.

Live parked (table above): still 8/10. The two remaining failures (seeds
3 and 8) are a different mechanism: the parked robot's UNCLIPPED centre
drifts 0.36 m sideways in 0.5 s at about 1.3 m range while the rover turns
only 4 degrees, a significant 0.8 m/s that the zero test correctly does not
suppress. That is a close-range measurement error (box geometry at the
image edge or bottom), not a fit artefact. The decision log does not keep
per-detection boxes, so it is recorded as the open cause; the next step is
logging the box and the projected centre per detection in the parked
fixture.

### 3.4 Crowd: what blocks the goals (evaluation only)

Crowd bench on 9894569: no target selected in most cycles; the dominant
rejection is `goal_blocked` (no clear cell within the goal tolerance of the
fuel). The covering obstacle is mostly a stale or predicted robot circle
(median 3.0 s since the robot was last seen). Joined against simulation
truth (evaluation only, `blocked_truth.py`): a real robot was within the
required clearance of the blocked fuel in 66% of the stale/predicted-only
blocks and 80% of the observed ones. Most blocks are therefore correct;
relaxing the clearance would buy fuel with contacts. The change is in the
response instead (3.5).

### 3.5 Staging near blocked fuel (`57540ab`, off by default)

`navigation.stage_near_blocked_fuel_m` (sim arm `FRC_SIM_STAGE`): when the
best fuel is goal_blocked, drive to the planner's nearest clear cell within
that distance of it, facing it, instead of holding; only when that gets at
least `stage_min_progress_m` closer (`tests/test_staging.py`). Same planner
clearance, follower and limits.

First live crowd run (10 seeds) had the 3.3 rules on as well: 206 fuel but
45.1 s of contact; confounded and not promotable. Rerun with staging alone
(aa7a2bc + `FRC_SIM_STAGE=1.5`, 10 seeds) against the two 9894569 runs:

| crowd, 10 seeds | fuel | contacts we started | contact time | trials > 1 s contact |
|---|---|---|---|---|
| 9894569 run 1 / run 2 | 146 / 180 | 19 / 35 | 1.6 / 7.6 s | 0 / 2 |
| staging only | 153 | 17 | 13.6 s | 3 |

Staging was selected in only 1.8% of cycles and gained no fuel. Kept OFF.
Most no-selection cycles are not "a blocked fuel with a clear point nearer
to it": the rover already holds close to the blocked fuel, or it is
waiting on traffic around itself.

### 3.6 Crowd pinch: reversing into space a robot entered after we looked

Crowd seed 3 at 3854590 had 67 "contacts we started". Trace (simulation
truth for evaluation, decision log for what the Jetson knew):

- 8.6-8.9 s: "Continuing sweep" travels at +158 to +164 degrees from the
  heading (backwards) at 1.3-1.7 m/s. The visibility cap allowed it: 1.10 m
  "observed ahead of travel", evidence from earlier, while the rover faced
  that way.
- Robot 0 was beside that space, never tracked (the nearest track was
  2-4 m away), and drove into it at about 1.1 m/s. Contact at 8.88 s.
- 9.5 s: a new reference accelerated again while in contact; from 9.57 s
  the Jetson holds, the Java ramp brakes from -1.8 m/s at its 4.5 m/s^2.
- 9.8-13 s: pinned between robots 0 and 2, clearance flickering around
  0.00 m while the command is zero. Each flicker counts as a new episode,
  so one pinch scores dozens of "contacts we started".

This is the documented limitation of the visibility memory
(`VisibilityConfig.fresh_s`): space seen empty stays clear for 10 s, and a
robot that MOVES into it afterwards is left to the tracker and the Java
veto, neither of which had this robot. It is not caused by 3.3 (the robot
had no track at all).

Experiment, not committed: motion-aware evidence (hidden-robot centres may
drive through earlier-observed space at an assumed speed). With one 70
degree front camera it capped ALL reverse travel to the 0.35 m/s minimum,
even immediately after driving through the space, at 1.0 and 1.5 m/s alike,
and doubled the cap query cost (3.1 -> 6.4 ms, desktop). Under that
worst case reversing is never provably safe with this camera layout. The
remedies are a rear camera (Phase 4 hardware) or keeping travel within the
camera's view (heading follows travel when the intake does not need to lead;
the open item below). Metric note: contact episodes need debouncing before
"we started" counts are compared; contact time is the more robust measure.

### 3.7 Earlier opt-in changes (not yet live-compared)

- Moving search "scan" instead of a full spin (`b5abed8`,
  `search_moving_mode`), from Phase 2's wide seed 75.
- Sweep starts translate up to 66 degrees off the camera axis; open design
  question (lead the heading toward the travel direction first).

## 4. Results so far (simulation)

Promoted (default): 3.2, the search-point escape (parked 0/10 -> 8/10, no
measurable crossing or crowd cost). Opt-in only, with the reason measured:
3.3 (crowd contact regression), 3.5 (no gain). Not committed: motion-aware
visibility evidence (3.6). Phase 3 throughput targets are NOT reached yet:
no crowd fuel gain without more contact has been demonstrated.

Pending: policy baseline (`b0_policies`) on the tuning seeds; held-out
evaluation; the open items in docs/CURRENT_HANDOFF.md.

## 5. Continuation: evaluation, perception reliability, visibility

All results in this section are closed-loop simulation (team robot code with
MapleSim, synthetic camera). None of it is a camera, Jetson or robot
measurement.

### 5.1 Contact incidents (evaluation fix)

`scripts/sim/contact_metrics.py::contact_incidents` merges footprint contact
separated by less than 0.30 s of clearance into one incident. It records
duration, deepest overlap, approach speed of both robots 0.20 s before
onset, the initiator (`us`, `them` or `unclear` when both are under
0.1 m/s), severity (light, moderate, severe by depth and closing speed) and
a class: `planner_induced` (we initiated at 0.2 m/s or more),
`sustained_pinning` (1.0 s or longer) or `incidental`. The older per-sample
counts are kept for comparison. `scripts/sim/incident_table.py LABEL=DIR
...` prints the table. Re-scoring existing benches (10 trials each):

| Bench | old contacts | old "we started" | incidents | planner-induced | contact s |
|---|---|---|---|---|---|
| Cross, Phase 2 | 115 | 26 | 23 | 8 | 3.95 |
| Cross, Phase 3 run 1 | 246 | 40 | 19 | 2 | |
| Cross, Phase 3 run 2 | 179 | 39 | 23 | 4 | |
| Crowd, Phase 2 final | 187 | 44 | 26 | 0 | 19.5 |
| Crowd, Phase 3 run 1 | 135 | 19 | 13 | 0 | 1.63 |
| Crowd, Phase 3 run 2 | 323 | 35 | 19 | 2 | 7.58 |
| Crowd, zero-velocity arm | 440 / 387 | 71 / 59 | 44 / 47 | 4 / 3 | 23.1 / 34.5 |

One long pinch previously counted as dozens of contacts we started; under
incidents the Phase 3 crowd runs have 0–2 planner-induced incidents.

### 5.2 Run-to-run variance

Repeating the same seed three times gave very different outcomes (crowd
seed 2 contact time 0.3, 0.3 and 19.7 s). Two causes:

1. Scripted actors started moving before the measured trial began, at
   different offsets (0.06–0.26 m apart at t = 0). Fixed: team patch 0020
   (sim only) adds an optional hold that the harness releases on the same
   flush that defines the trial start (`FRC_SIM_ACTOR_GO=1`). The start
   offset is now zero.
2. The team simulation runs in real time with asynchronous threads (CTRE
   odometry notifier, NetworkTables, the perception cycle). Even with
   identical starts, trajectories diverge within about 0.2–1 s. Removing
   this needs lockstep stepping of the WPILib simulation, which is not
   done. Comparisons therefore use paired seeds, repeats and permutation
   tests, and no single trial is used as evidence.

### 5.3 Parked-robot failures: root cause

Per-observation records (`observations` in each decision snapshot: box,
confidence, capture time, projection pose, field position, residual to the
prior track, and, in simulation only, the pose the camera was rendered
from) showed the drift is not perspective, clipping or association. After
the harness warm reset, the team estimator's `DriveState/Pose` glides up to
1.5 m and 14 degrees toward the true pose over about 0.5 s while the robot
is still and its reported speeds are zero. Detections projected through
that gliding pose make a parked robot appear to move at up to 2.8 m/s, and
the prediction then pushes the planner.

Fix (opt-in, `localization.compensate_pose_corrections`): when an external
pose sample departs from odometry-predicted motion by more than a floor
(3 mm, 3 mrad), the difference is treated as an estimator correction of
the frame. Pose history is moved by it, and world-model tracks are moved
by the same transform without resetting velocities. It is not a velocity
override: a robot that really moves keeps its measured motion.

Parked, 10 seeds, synchronized actors: 8/10 pass without it (seeds 2 and 5
fail: motion against the parked blocker), 10/10 with it.

### 5.4 Active perception (opt-in)

`visibility.look_toward_travel`: when the visibility cap is limiting speed
because travel points outside every camera's view, the rover rotates
toward the travel direction at a bounded rate (gain 3 /s, at most 3 rad/s)
while translating, unless a robot is within turning reach. Reversing and
strafing stay allowed; the robot looks while it moves instead of crawling.

### 5.5 New scenarios

`blind_cross` (a robot crosses behind the rover), `strafe_parked`,
`behind_entry` (a robot approaches from outside the camera view),
`multi_cross` (two crossers), `narrow` (an escape between two parked
robots) and `crowd_dense` (dense fuel in a crowd), in
`scripts/sim/benchmark.py`.

### 5.6 Inspector

New layers: raw detections (`observations`: each detection, its camera and
frame, capture age and residual to the predicted track) and contact
incidents as replay events, labelled as evaluation truth.

## 6. Keep moving: never stand still when a safe, productive move exists

Requirement (team): a match is fast-paced; the rover should keep moving,
evade and look for work, not wait. The parked test's old pass criterion
(moved < 0.2 m, picked nothing up) rewarded standing still. It stays
visible in the tables, but the target is now: no contact, never closer to
the parked robot than at the start, and useful work.

### 6.1 Why the rover stood still (simulation, old default)

| Test | Stationary (median) | Mean speed | Main stationary reasons |
|---|---|---|---|
| Parked | 100% | 0.01 m/s | holding heading near the robot, no route |
| Cross | 24.5% | 0.83 m/s | crossing hold |
| Crowd | 82% | 0.09 m/s | "making room" while Java was IDLE, holding heading |

Measured with `scripts/sim/motion_activity.py` (MapleSim truth pose,
evaluation only: a 0.1 s window is stationary when the chassis moved
under 2 cm). Root causes found and fixed:

1. **Routeless moves were never published** (`1e938ca`). An escape or
   reposition chosen without an A* route produced no goal, so the goal was
   invalid and the motion reference carried zero. Java never moved.
2. **Escapes into navgrid-blocked cells** (`da3fa6a`, `87d9a6f`). The goal
   publisher refused them, so again nothing reached Java.
3. **Crossing holds just waited** (`5c5905c`). A hold, or a yield capped
   to zero, now hands over to the keep-moving layer.
4. **The first keep-moving sampler chose bad moves** (found in the
   `keep4/cross_keep` replays). It accepted any direction no worse than
   holding, including straight at a robot crossing 1 m ahead, and asked
   for 2.8 m/s; only the roboRIO veto stopped it, so the rover crept at
   about 0.09 m/s. Replaced by the tactical planner below.

### 6.2 Tactical planner (`frc_perception/tactical.py`, `b24c61e`, `45053e0`)

A short-horizon, time-aware local planner used whenever the route
planner would otherwise stand still (no route, nothing known, crossing
hold or zero-speed yield, searching in place), and whenever the route
heads into unobserved space and the observed-space cap would make the
follower crawl.

- **Candidates:** 24 directions x 4 speeds plus stopping, field frame,
  each capped by the observed-space speed cap for its direction. Each is
  rolled out from the current velocity at the acceleration limit.
- **Hard safety, mirroring `RobotTracks.blocked` on the roboRIO:** follow
  the command for the reaction time (0.2 s), then brake at 2.0 m/s². That
  path must keep our footprint clear of every robot's predicted
  footprint at the same instants. Each robot gets its radius, the
  prediction growth (0.5·0.3·t² plus 0.10 m/s·t for moving robots) and
  the configured margin: `safety_margin_m` for parked robots,
  `crossing_margin_m` for moving ones (the veto's 0.10 m is the floor,
  never the target). Structures, field walls and the team navgrid are
  checked the same way. When we already start inside a margin, a command
  is allowed only if it never leaves less room than stopping would at
  the same instant, so backing or sliding away is possible and driving
  deeper never is.
- **Score over 1.2 s of cruising:**
  - Progress on a cost-to-go map to the selected target. It is solved on
    0.2 m cells with nearby robots blocked in (their predicted positions
    over the next second), so going around a robot counts as progress. It
    falls back to the static map plus a depth penalty when we start
    inside a robot's disc.
  - Smaller terms: progress toward the other wanted targets, comfort room
    from robots (0.45 m) and structures, and a penalty for changing the
    previous choice (no dithering).
- **Holds only** when no sampled motion is safe ("no safe move: ...") or
  none beats holding. The reason is recorded in the decision snapshot
  (`navigation.keep_moving`: options, safety verdicts, scores, chosen
  direction and speed).
- **Cost:** about 6 ms per cycle with five robots on the development
  desktop (Python, numpy). Not measured on the Jetson.

Unit tests (`tests/test_tactical.py`, `tests/test_keep_moving.py`)
cover:
- an open field: full speed at the target;
- starting inside a parked robot's margin: backs or slides out, then
  goes around it to the fuel;
- a robot crossing ahead: never driven into, and the rover gets going
  once it has passed;
- a head-on robot: evaded sideways instead of waiting;
- a wall between us and the target: goes around;
- boxed in: holds and says why;
- an unobserved direction: angles through observed space at speed instead
  of crawling blind.

It is opt-in (`navigation.keep_moving`, `FRC_SIM_KEEP=1` in the sim)
until the closed-loop benchmark confirms it. Results are in 6.3.

### 6.3 Closed-loop results

Pending: `tac2/{parked,cross,crowd}` at `45053e0`, 10 seeds each, against
`keep5` (`87d9a6f`) and `corr` baselines.
