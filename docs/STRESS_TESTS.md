# Autonomy stress tests (SIMULATION)

One command generates every run, the replays, thumbnails, the gallery page and
the side-by-side comparisons, then opens the gallery:

```bash
python -m tools.stress.suite
```

Add `--full` for the behaviour/geometry sweeps (about 1,500 runs, ~20 min
on 4 CPUs). Output goes to `stress_output/` (not committed).

**What this is.** The production tracker (`world_model`), target selector,
planner, crossing check, follower, virtual controller and receiver contract
(`receiver_sim`) drive a simulated rover (`sim.RobotPlant`). Other robots
follow fixed scripts. Each rover gets only the detections its **own** camera
could produce from its **own** pose: 70° field of view, 0.3–6 m, occlusion
by nearer robots, seeded range/bearing noise. Maps are synthetic and
labelled `synthetic: true, verified: false`.

**What this is not.** It does not measure camera accuracy, detection range or
Jetson timing. Planning times are from the machine that ran the suite. A
published, or even acknowledged, command is not evidence that a rover moved.

## Commands

| what | command |
|---|---|
| gallery + regression and held-out seeds, open it | `python -m tools.stress.suite` |
| plus behaviour/geometry sweeps | `python -m tools.stress.suite --full` |
| rerun one exact case and open its replay | `python -m tools.stress.suite --case 'three_futures:reverses' --seed 1 --open` |
| the same case on the a5251f2 baseline | add `--impl 'timed@a5251f2'` (or `'swept@a5251f2'`) |
| record the baseline (once, before changing behaviour) | `python -m tools.stress.suite --record-baseline` |
| re-score recorded baseline runs with the current evaluator | `python -m tools.stress.suite --reevaluate-baseline` |
| browser checks against the generated files | `node tools/stress/browser_check.js stress_output` |

The baseline implementations run from a read-only git worktree of `a5251f2`
next to the checkout (`../frc-baseline-a5251f2`, created automatically).

## Implementations compared

| label | code | crossing |
|---|---|---|
| `swept@a5251f2` | commit a5251f2 | `crossing_mode = "swept"` (pre-a5251f2 behaviour) |
| `timed@a5251f2` | commit a5251f2 | timed (the reviewed baseline) |
| `current` | this checkout | timed + the fixes in `CHANGES.md` ("Stress-suite fixes") |

All three get identical actor scripts and identical counter-based noise
(`random.Random(f"{seed}:{stream}:{k}")` per frame and detection). Every
rover sees only what its own camera could see from its own pose, so two
rovers that drive differently also observe differently. That is the
point of a closed-loop comparison.

## Seeds

* Regression seeds `1, 2, 3`: used while developing.
* Held-out seeds `101, 102, 103`: never looked at while tuning. Reported
  separately.
* Sweeps: `crowded_fuel:geom` (fuel and actor positions jittered by seed),
  the occlusion grid (separation 0.6/0.65/0.7/0.8/0.9/1.1 m around the
  0.65 m same-camera merge threshold × crossing angle × relative speed ×
  our own turning, plus bumper size and apparent-size scale),
  `sporadic:far_close`, and terrain limits 0.1–0.8 m/s with a "bump only" twin.

## Scenario families

| family | what it tests | goal |
|---|---|---|
| crowded fuel | 3 clusters; a teammate takes the nearest, a robot crosses toward the second, the third is far but open. Real target selector, simulated intake, pieces removed when collected, two scores | score 2 |
| three futures | identical opening; the crossing robot then clears / brakes and parks / reverses into the lane. Decisions must match until the observations differ | goal pose |
| sporadic driver | seeded hard braking, pauses, reversals, feints, turns (acceleration ≤ 3 m/s²), one robot near our route and one far | goal pose |
| occlusion | two robots crossing in front of our camera, swept separation/angle/speed/size; plus a parked robot observed while we turn | goal pose |
| blind side | a robot leaves view and re-enters; a robot first appears from outside the view; a robot that is never visible | goal pose |
| trap | both sides of a gap blocked, then one opens; and a slow leader where waiting beats the long way | goal pose |
| terrain | short route over a mapped bump vs longer flat route; crossing limit unset / 0.1–0.8 m/s | goal pose |
| degraded | frame jitter (30 ± 20 ms), 15 % dropped detections plus 0.3 s bursts, a 1 s odometry dropout, receiver feedback 3 cycles late | goal pose |

## Definitions

* **Clearance**: edge to edge, i.e. centre distance minus both radii
  (rover and robot), or rover edge to a mapped structure or wall.
  **Contact** = clearance ≤ 0.
* **Contact class**:
  * `never_seen`: the robot was never in the camera's view before contact
    (a coverage limit of one 70° camera, not a decision).
  * `seen_then_lost`: seen, then out of view for more than 1 s before
    contact.
  * `in_view`: visible within 1 s of contact (a decision failure).
* **Stopped**: speed < 0.05 m/s and turn rate < 0.15 rad/s, after 0.5 s and
  before the task is done, excluding the deliberate possession and score
  dwell. Split by the cause in the decision record.
* **Avoidable stop**: a stopped instant at which, with the TRUE future
  motion of every robot (which the rover could not know), either:
  * continuing the route it was following would have kept ≥ 0.10 m
    clearance for the rest of the route (up to 20 s), or
  * a route around the robots' current positions would have kept that
    clearance and arrived no later.

  **Necessary**: neither was possible. **Policy**: stopped because the pose
  was invalid. **Unclassified**: the evaluation cannot tell (no route or
  goal at that instant). Sampled every 5th stopped cycle.
* **Route switch**: a new plan whose path differs from the previous one
  ahead of the rover. **Target switch**: the selected target moved more
  than 0.8 m.
* **ID swap**: a track id that followed robot A is later matched to robot B
  (truth association, greedy nearest within 0.8 m). **Merge**: two
  visible robots within 1.5 m of each other but only one track, for
  ≥ 0.3 s. **False velocity**: within 0.5 s of a robot being matched again
  after ≥ 0.3 s, its track velocity is off by more than 0.5 m/s.
* **Prediction error at horizon h**: the track at time T, extrapolated with
  its own velocity at T (what the tracker knew), compared with the robot's
  true position at T + h.
* **Deadline miss**: a planning cycle over `navigation.planning_deadline_s`
  (20 ms), measured on the machine that ran the suite. **Not Jetson
  timing.**

The evaluator (`tools/stress/evaluate.py`) is self-contained: it has its own
rollout and grid A*, and does not import the production planner, follower or
crossing code. Changing those cannot change how they are judged.

## Reading a replay

* Drive and Field views; overlays are under **Layers** (the default view is
  unchanged). *SIM ground truth* is off by default and labelled
  "evaluation only".
* The event menu jumps to:
  * target switch and route switch;
  * first maneuver evidence and brake onset (truth);
  * closest approach, contact;
  * ID swap, merge, false velocity, lost visibility;
  * first possible view (truth), first detection, first avoidance command;
  * pickup, score, recovery;
  * for three futures, the first different observation and the first
    different command.
* **Pin prediction** (key `p`) freezes the motion prediction the tracker
  actually made at that record. **+0.5 s** then moves time on while the old
  prediction stays drawn in orange, with its error against the
  measurement, and against truth if that layer is on. The pinned prediction
  is computed only from the pinned record. The browser check overwrites
  every later record and verifies that the prediction does not change.
* **Compare** puts the a5251f2 replay and the current replay side by side
  under one simulation-time cursor. Each pane shows its own record at that
  time, so the clocks stay aligned when the rovers take different routes.
  A run that has ended shows its last record and says so.

## Results

All numbers: SIMULATION on synthetic maps with synthetic detections,
x86_64 container (4 CPUs, Python 3.13), 4 runs in parallel. 492 runs per
implementation: 18 gallery cases + 64 sweep cases, each on 3 regression seeds
(1, 2, 3) and 3 held-out seeds (101, 102, 103). `current` is `a5251f2` plus the
fixes in `docs/CHANGES.md` ("Stress-suite fixes").

### Totals

| split (runs per impl) | metric | current | timed@a5251f2 | swept@a5251f2 |
|---|---|---|---|---|
| regression (54) | runs with contact | 13 | 12 | 12 |
| | worst / median clearance (m) | -0.67 / 0.72 | -0.67 / 0.72 | -0.67 / 0.58 |
| | runs failing any check / timeouts | 15 / 0 | 15 / 0 | 15 / 3 |
| | stopped s (avoidable / necessary) | 75.2 (20.5 / 53.1) | 75.8 (24.0 / 50.5) | 145.7 (65.9 / 78.7) |
| | route / target switches | 139 / 24 | 109 / 24 | 127 / 21 |
| | ID swaps / false velocity | 1 / 8 | 2 / 11 | 2 / 10 |
| | median time to first pickup / score (s) | 9.0 / 19.6 | 9.0 / 15.8 | 10.5 / 17.5 |
| held-out (54) | runs with contact | 11 | 11 | 15 |
| | worst / median clearance (m) | -0.67 / 0.74 | -0.67 / 0.73 | -0.67 / 0.35 |
| | runs failing any check / timeouts | 18 / 0 | 18 / 0 | 21 / 3 |
| | stopped s (avoidable / necessary) | 85.9 (26.3 / 58.3) | 68.9 (10.6 / 57.3) | 103.9 (52.0 / 51.1) |
| | route / target switches | 144 / 24 | 118 / 25 | 111 / 22 |
| | ID swaps / false velocity | 5 / 11 | 8 / 14 | 1 / 10 |
| | median time to first pickup / score (s) | 13.4 / 20.4 | 8.9 / 15.9 | 10.8 / 17.8 |
| sweeps (384) | runs with contact (never seen) | 38 (36) | 38 (36) | 40 (36) |
| | runs failing any check / timeouts | 22 / 0 | 19 / 0 | 23 / 9 |
| | stopped s (avoidable / necessary) | 35.3 (25.6 / 5.5) | 32.3 (24.1 / 4.4) | 124.2 (112.0 / 7.3) |
| | ID swaps / merges / false velocity | 46 / 3 / 17 | 45 / 3 / 18 | 41 / 3 / 14 |

Unclassified stop time was 0.0 s in every split. Pickups and scores were
equal for all three implementations (6 / 6 / 12 per split).

Prediction error (median of per-run medians, m) at 0.5 / 1 / 2 s: current
0.07 / 0.12 / 0.22, timed@a5251f2 0.07 / 0.12 / 0.23 (regression seeds);
the held-out and sweep splits differ by ≤ 0.02 m.

Planning time on THIS container (not the Jetson), 20 ms deadline:

| impl | planning cycles | deadline misses | worst per-run p95 | max |
|---|---|---|---|---|
| current | 20,101 | 143 (0.7 %) | 28.6 ms | 57.2 ms |
| timed@a5251f2 | 18,934 | 208 (1.1 %) | 64.4 ms | 74.0 ms |
| swept@a5251f2 | 32,614 | 112 (0.3 %) | 32.2 ms | 51.1 ms |

In the sweeps alone, current missed 21 deadlines against 1 for
timed@a5251f2: the terrain-weighted A* and escape planning cost more on
open maps. Four runs shared 4 CPUs, so these timings include contention.

### What changed, case by case (seed 1)

| case | current | timed@a5251f2 |
|---|---|---|
| three_futures:reverses | no contact (0.00 m), done 20.1 s | **contact -0.25 m**, 13.5 s |
| terrain:limit=0.2 | flat detour, 16.1 s | slow bump, 19.0 s |
| trap:bottom_opens | 22.2 s, 5.7 s stopped (2.5 avoidable) | 29.4 s, 14.7 s stopped (11.4 avoidable) |
| sporadic:base | 1.02 m clearance, 18.9 s | 0.28 m, 13.2 s |
| three_futures:clears | 13.9 s | 12.0 s |
| wait:slow_leader | **contact -0.05 m (seen then lost)**, 27.6 s | 1.04 m, 18.2 s |
| crowded_fuel:base | contact -0.23 m (never seen), 41.5 s | contact -0.18 m (never seen), 36.4 s |

Contacts in current that timed@a5251f2 did not have (all seeds):
crowded_fuel:base s2 (rover stopped when the crosser drove into it),
sporadic:far_close s3 (-0.002 m), wait:slow_leader s1. Fixed relative to
it: three_futures:reverses s1, crowded_fuel:geom s101. Net: one more
contact on the regression seeds, equal on held-out seeds. **The current
code is not uniformly better.** It is slower to score: median first score
19.6 s vs 15.8 s on regression seeds. Most of that is the out-of-view guard
stopping and turning to look at robots that leave the 70° view.

### The 2.8 s stops (from `docs/CROSSING.md`)

They come from noise seed 4 only, in both crossing scenarios. At t = 2.52 s
the noisy velocity estimate makes "continue" marginal and the rover yields.
The two scenarios are identical until the robot brakes at t = 5.5 s, so the
same choice was made on the same evidence:
- In *brakes*, the full wait was correct (0.00 s unnecessary).
- In *clears*, 2.40 s was unnecessary in hindsight.

After the guard was added, every *clears* seed also stops for about 1.1 s
while the rover turns to look for the robot that left its view.

### Remaining failures

* **blind_side:reenter** (all three implementations, worst clearance
  -0.67 m). The robot is seen at t = 0, leaves the view, and comes back
  toward us just outside the 70° edge. It is never visible again before
  contact (last visible 1.10 s, contact 7.44 s). The rover still holds the
  track, but frozen at the old position. Its age (6 s) is beyond the
  out-of-view guard's 3 s window, so the guard no longer protects against it.
  The evaluator now labels this "approached OUT OF VIEW"; it used to call it
  a late software response by measuring from the first sighting. The case
  does not actually re-enter the view before contact, so it does not yet test
  re-entry.
* **wait:slow_leader**: new contact (see above). The "waited instead of the
  long way" check fails in every implementation.
* **trap:top_opens / bottom_opens**: left/right flapping (3–4 side
  changes) and, on top_opens, a 4.7 s restart after the gap truly cleared.
* **crowded_fuel**: contacts with a crosser that is never in view
  (rear-right).
* **occlusion sweeps**: 36 never-seen contacts at t < 1 s, where sweep
  geometry puts a crossing robot through the rover's start. These are a
  coverage/scenario artifact; every occlusion case now fails if the robot
  was ever seen.


### Three replays to open first

```bash
python -m tools.stress.suite --full
```

This takes about 12 minutes on 4 CPUs. Without `--full` only the gallery
cases run. The command then opens `stress_output/index.html`.

1. **Most revealing success: `stress_output/compare/three_futures_reverses@s1.html`.**
   On the left, timed@a5251f2 drives into the robot reversing into its lane
   (-0.25 m). On the right, current stops, turns to look, and reroutes. Use
   "Jump to event → first obs diff" to see where the three futures diverge.
   Pause at that moment, then press "Pin predictions at t" and "+0.5 s".
2. **Worst remaining failure: `stress_output/runs/current/blind_side_reenter@s1/replay.html`.**
   The robot leaves the view at 1.1 s and hits the rover at 7.4 s from just
   outside the camera's edge.
3. **Waiting was correct: `three_futures:brakes`, held-out seed 102.**
   The rover holds 1.7 s while the robot brakes in its lane; the evaluator
   classifies the hold as necessary. Generate it with:

   ```bash
   python -m tools.stress.suite --case three_futures:brakes --seed 102 --open
   ```

Screenshots: `docs/img/stress/`.
