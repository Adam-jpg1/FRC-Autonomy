# Autonomy stress tests (SIMULATION)

One command generates every run, the replays, thumbnails, the gallery page and
the side-by-side comparisons, then opens the gallery:

```bash
python -m tools.stress.suite
```

Add `--full` for the behaviour/geometry sweeps (about 2,000 runs, ~25 min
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
| the same case on the previous commit | add `--impl 'current@0993e0c'` |
| this round's comparison (B vs C, all seeds) | `python -m tools.stress.suite --impls current,current@0993e0c --full --final` |
| real-clock planning-time pass (this machine, not the Jetson) | `python -m tools.stress.suite --timing --no-open` |
| record the baseline (once, before changing behaviour) | `python -m tools.stress.suite --record-baseline` |
| re-score recorded baseline runs with the current evaluator | `python -m tools.stress.suite --reevaluate-baseline` |
| the final, untouched seeds (once, after tuning) | `python -m tools.stress.suite --final --out stress_output_final` |
| browser checks against the generated files | `node tools/stress/browser_check.js stress_output` |

The baseline implementations run from a read-only git worktree of `a5251f2`
next to the checkout (`../frc-baseline-a5251f2`, created automatically).

## Implementations compared

| label | code | crossing |
|---|---|---|
| `swept@a5251f2` | commit a5251f2 | `crossing_mode = "swept"` (pre-a5251f2 behaviour) |
| `timed@a5251f2` | commit a5251f2 | timed (the reviewed baseline) |
| `current@5d1924c` | commit 5d1924c | timed + stop-and-look for lost robots (B of the hesitation round) |
| `current@0993e0c` (B, this round) | commit 0993e0c | timed + risk-conditional response to lost robots |
| `current` (C) | this checkout | adds shove recovery, one look per parked lost robot, reachable viewpoints, hold/turn traffic guard |
| `stop_look@current` | this checkout with `unseen_guard_policy = "stop_look"` | isolation check only |

All three get identical actor scripts and identical counter-based noise
(`random.Random(f"{seed}:{stream}:{k}")` per frame and detection). Every
rover sees only what its own camera could see from its own pose, so two
rovers that drive differently also observe differently. That is the
point of a closed-loop comparison.

## Seeds

* Regression seeds `1, 2, 3`: used while developing.
* Held-out seeds `101, 102, 103`: never looked at while tuning. Reported
  separately. (The 5d1924c held-out results were visible before this round of
  tuning; they are kept and reported, but the final seeds below are the
  untouched check.)
* Final seeds: reserved; run once, after tuning, with `--final`. Never used
  while developing. `201–203` were spent in the 0993e0c round. `301–303`
  were spent in the shove/lost-robot round: running them exposed a look loop
  (`degraded:all` seed 302, a timeout), which was then fixed, so they no
  longer count as untouched. The current untouched seeds are `401–403`.
* Disclosure: `crowded_fuel:geom` held-out seed 101 was used as a tuning
  target in the shove/lost-robot round, because the request named it.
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

* **Scorecard (three independent results per run)**:
  * *physical outcome*: CONTACT / near miss (< 0.10 m) / clear, the minimum
    signed edge-to-edge clearance and when it happened, and every footprint
    contact, including a robot driving into our stopped rover. **Any contact
    fails the run**, whether or not the camera could see the robot.
  * *observability before contact*: never seen / seen then lost / in view.
  * *planner response*: drove into it / struck while moving / struck while
    stopped (rover < 0.05 m/s for the 0.5 s before contact).
* **Unnecessary look** (hindsight): a stop-to-look whose "continue along the
  current path" rollout, checked against the robots' TRUE motion, keeps
  ≥ 0.10 m.
* **Stopped after the route opened** (hindsight): from the first instant a
  route existed around the robots' TRUE positions until the simulated rover
  moved, split into visibility (the camera had not re-observed the blocker),
  track memory (the blocker was only dropped when its track expired),
  planner (evidence allowed a route, motion not yet requested), actuation
  (requested, receiver not yet applying a nonzero stick) and motion.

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

All numbers: SIMULATION on synthetic maps with synthetic detections, x86_64
container (4 CPUs, Python 3.13). Decisions run on frozen clocks (see
"Determinism" below), so these results do not depend on machine load.
Older results are in the git history of this file.

### This round: 0993e0c (B) → current (C)

Shove recovery, one look per parked lost robot (remembered by place),
reachable viewpoints, and the hold/turn traffic guard. 690 runs per
implementation: 34 gallery cases on regression seeds 1–3, held-out seeds
101–103 and fresh final seeds 401–403, plus 64 sweep cases on seeds 1–3 and
101–103. B and C get identical actor scripts and seeded noise, and each rover
sees only what its own camera can see. B and C differ in several behaviours,
so this is a before/after comparison, not an isolation test.

Reproduce: `python -m tools.stress.suite --impls current,current@0993e0c --full --final`

| split | pairs | impl | runs w/ contact (contacts) | timeouts | median time to score (n) | looks / unnecessary (hindsight) | stopped after route open (s) | worst clearance (m) | deadline misses |
|---|---|---|---|---|---|---|---|---|---|
| regression | 102 | B | 17 (17) | 1 | 11.0 (101) | 21 / 13 | 46.4 | -0.695 | 106 |
| regression | 102 | C | 11 (11) | 0 | 11.7 (102) | 43 / 36 | 17.92 | -0.673 | 327 |
| regression | | C vs B | C worse in 29 pairs, better in 20; median C − B time to score 0.0 s (n=101) | | | | | | |
| heldout | 102 | B | 17 (17) | 0 | 10.8 (102) | 16 / 9 | 61.12 | -0.695 | 68 |
| heldout | 102 | C | 12 (12) | 0 | 11.4 (102) | 24 / 20 | 23.94 | -0.672 | 383 |
| heldout | | C vs B | C worse in 25 pairs, better in 24; median C − B time to score 0.0 s (n=102) | | | | | | |
| final | 102 | B | 17 (17) | 0 | 10.74 (102) | 20 / 13 | 56.32 | -0.695 | 73 |
| final | 102 | C | 11 (11) | 0 | 11.15 (102) | 31 / 31 | 26.14 | -0.617 | 420 |
| final | | C vs B | C worse in 31 pairs, better in 17; median C − B time to score 0.0 s (n=102) | | | | | | |
| sweeps | 384 | B | 2 (2) | 0 | 7.7 (384) | 20 / 12 | 126.86 | -0.457 | 64 |
| sweeps | 384 | C | 1 (1) | 1 | 7.7 (383) | 21 / 15 | 138.98 | -0.527 | 96 |
| sweeps | | C vs B | C worse in 31 pairs, better in 11; median C − B time to score 0.0 s (n=383) | | | | | | |

"Unnecessary" looks are judged in hindsight against the TRUE robot motion: a
look counts as unnecessary if continuing would have kept 0.10 m. The metric
overcounts against C. In `parked_lost:toward`, every look is classed
unnecessary, yet B, which never looked, hit the robot on all 9 seeds.
"Deadline misses" in this table are planning cycles over the 20 ms budget
while 4 simulations share 4 CPUs. See the real-clock pass below.

**Per case (regression + held-out + final seeds, 9 runs each):**

| case | seeds | B contacts | C contacts | B worst clr | C worst clr | B median score (s) | C median score (s) | C looks | C worse/better pairs |
|---|---|---|---|---|---|---|---|---|---|
| blind_side:lost_never_reacquired | 9 | 9 | 9 | -0.673 | -0.673 | 10.7 | 10.7 | 0 | 0/0 |
| blind_side:never_seen_passes | 9 | 0 | 0 | 2.334 | 2.334 | 10.0 | 10.0 | 0 | 0/0 |
| blind_side:reacquired | 9 | 2 | 2 | -0.566 | -0.566 | 12.6 | 12.6 | 0 | 0/0 |
| blind_side:side_entry | 9 | 0 | 0 | 0.61 | 0.61 | 11.6 | 11.6 | 0 | 0/0 |
| blind_side:side_unavoidable | 9 | 9 | 9 | -0.258 | -0.258 | 10.0 | 10.0 | 0 | 0/0 |
| crowded_fuel:base | 9 | 1 | 1 | -0.18 | -0.181 | 20.5 | 23.9 | 18 | 7/7 |
| degraded:all | 9 | 0 | 0 | 0.509 | 0.457 | 16.7 | 16.8 | 10 | 4/1 |
| occlusion:sep=0.65,angle=0,rel=0,turn=0,r=0.35,scale=1 | 9 | 0 | 0 | 1.634 | 1.633 | 4.0 | 4.0 | 0 | 1/0 |
| occlusion:sep=0.8,angle=90,rel=0.6,turn=1,r=0.35,scale=1 | 9 | 0 | 0 | 1.036 | 1.036 | 8.5 | 8.6 | 0 | 0/0 |
| occlusion:stationary_turn | 9 | 0 | 0 | 1.603 | 1.603 | 5.5 | 5.5 | 0 | 1/0 |
| parked_lost:away | 9 | 0 | 0 | 1.337 | 1.363 | 8.8 | 11.8 | 8 | 9/0 |
| parked_lost:stays | 9 | 0 | 0 | 0.727 | 0.775 | 8.6 | 11.7 | 8 | 9/0 |
| parked_lost:toward | 9 | 9 | 0 | -0.507 | 0.191 | 8.6 | 13.6 | 23 | 9/9 |
| shove:bad_frames | 9 | 0 | 0 | None | None | 4.7 | 4.7 | 0 | 0/0 |
| shove:misplaced_tag | 9 | 0 | 0 | None | None | 6.1 | 6.2 | 0 | 3/0 |
| shove:no_tags | 9 | 0 | 0 | None | None | 4.7 | 4.7 | 0 | 0/0 |
| shove:rotate | 9 | 0 | 0 | None | None | 6.9 | 7.1 | 0 | 1/0 |
| shove:skid_large | 9 | 0 | 0 | None | None | 4.7 | 8.1 | 0 | 8/1 |
| shove:skid_reacquire | 9 | 0 | 0 | None | None | 10.9 | 8.8 | 0 | 0/7 |
| shove:skid_visible | 9 | 0 | 0 | None | None | 5.6 | 6.3 | 0 | 8/0 |
| shove:small | 9 | 0 | 0 | None | None | 4.7 | 4.7 | 0 | 0/0 |
| sporadic:base | 9 | 2 | 1 | -0.691 | -0.078 | 14.5 | 14.5 | 8 | 3/4 |
| terrain:limit=0.2 | 9 | 0 | 0 | None | None | 16.1 | 16.1 | 0 | 0/0 |
| terrain:limit=0.6 | 9 | 0 | 0 | None | None | 13.6 | 13.6 | 0 | 0/0 |
| terrain:limit=unset | 9 | 0 | 0 | None | None | 16.1 | 16.1 | 0 | 0/0 |
| three_futures:brakes | 9 | 0 | 0 | 0.667 | 0.521 | 15.7 | 17.6 | 10 | 5/0 |
| three_futures:clears | 9 | 0 | 0 | 0.7 | 0.7 | 12.3 | 12.3 | 0 | 0/0 |
| three_futures:reverses | 9 | 1 | 1 | -0.007 | -0.009 | 18.6 | 17.7 | 7 | 3/5 |
| trap:bottom_opens | 9 | 0 | 0 | 1.202 | 0.748 | 20.4 | 20.3 | 0 | 0/1 |
| trap:top_opens | 9 | 0 | 0 | 0.577 | 0.923 | 31.8 | 27.8 | 1 | 1/8 |
| turn_traffic:approach | 9 | 9 | 2 | -0.242 | -0.527 | 11.0 | 20.7 | 1 | 9/9 |
| turn_traffic:finish_turn | 9 | 0 | 0 | 0.713 | 0.713 | 11.0 | 11.0 | 0 | 0/0 |
| turn_traffic:unavoidable | 9 | 9 | 9 | -0.695 | -0.454 | 13.8 | 8.8 | 0 | 0/9 |
| wait:slow_leader | 9 | 0 | 0 | 1.215 | 1.178 | 18.0 | 18.9 | 4 | 4/0 |

**What got better**

* Shove: `shove:skid_large` reaches the goal on all 9 seeds, with final
  error at most 0.02 m. B "finishes" at 4.7 s on 8 seeds while 2.25 m from
  the goal: its fused pose never accepted the correct tags. B's shorter time
  to score there is a false arrival, not an advantage.
* `parked_lost:toward`: B hit the robot on 9/9 seeds; C on 0/9 (worst
  clearance 0.19 m).
* `turn_traffic:approach`: contacts on 9/9 seeds for B, 2/9 for C.
* `trap:top_opens`: B restarts 4.5 s after the gap physically opens on 8 of 9
  seeds, waiting for track memory, with evidence 3.9 s after opening. C
  restarts within 0.2 s of the opening, or earlier from a timed crossing,
  with no contact.
* Contacts overall: regression 17 → 11, held-out 17 → 12, final 17 → 11,
  sweeps 2 → 1.
* Time still stopped after a route was physically open: regression
  46.4 → 17.9 s, held-out 61.1 → 23.9 s, final 56.3 → 26.1 s.

**What got worse (kept visible)**

* `turn_traffic:approach` still has 2 contacts in C: held-out seed 102
  (−0.53 m, B −0.14 m) and final seed 403 (−0.15 m, B −0.11 m). The rover
  starts toward its goal while the robot is still closing. C takes ~20.7 s to
  score there against B's 11.0 s, because it now holds instead of driving
  through.
* `sporadic:far_close` sweep seed 103: a new contact in C (−0.53 m, B
  +0.10 m). The erratic robot struck the rover while it was moving.
* One sweep timeout in C:
  `occlusion:sep=0.6,angle=90,rel=0.6,turn=0` seed 3.
* Stop-to-look costs time: `parked_lost:stays` / `away` +3 s per run
  (one look each); `three_futures:brakes` 15.7 → 17.6 s; `crowded_fuel:base`
  20.5 → 23.9 s median; `wait:slow_leader` 18.0 → 18.9 s.
* Shove scenarios score later because the rover stops while recovering:
  `skid_visible` 5.6 → 6.3 s, `skid_large` 4.7 → 8.1 s (see above).
* `shove:misplaced_tag`: one false reset per seed (9/9, 0.81 m error). This
  is the documented limitation: repeated sightings of one misplaced tag agree
  with each other. See docs/SHOVE_RECOVERY.md.
* Simulated deadline misses rose (regression 106 → 327 of ~72,000 cycles),
  because the guard evaluates more trajectories per cycle.

**The previous final seeds (301–303).** They were run once, before the
look-loop fix, on commit ae0b231. Against B they showed `degraded:all` seed
302 timing out (nine looks) and new `sporadic:base` contacts on seeds 302 and
303. The loop is fixed and preserved in `benchmarks/failing_replays.json`.
These seeds are spent and are not part of the tables above.

**Real-clock planning time** (`python -m tools.stress.suite --timing`; this
container, 2 workers, gallery cases, seed 1; NOT a Jetson): 1,935 planning
cycles, 11 over the 20 ms budget (trap:top_opens 5, terrain:limit=unset 4,
wait:slow_leader 2), worst cycle 29.9 ms. Jetson timing is unverified.

### Previous round: a5251f2 / 5d1924c / hesitation fixes

Implementations: **A** = `timed@a5251f2`, **B** = `current@5d1924c`,
**C** = current (risk-conditional response to a lost robot). Identical actor
scripts and seeded noise; each rover sees only what its own camera can see.
504 runs per implementation: 20 gallery cases + 64 sweep cases, each on
regression seeds 1–3 and held-out seeds 101–103.

### Isolation: B → C is the lost-robot response alone

C with `navigation.unseen_guard_policy = "stop_look"` reproduces B cycle for
cycle (pose and published axes) on all 15 focus runs (5 cases × seeds 1–3).
Tracker, noise, terrain, planner and crossing are identical between B and C.

### Paired by case and seed

| split (pairs) | impl | runs with contact | timeouts | median time to score (n) | looks / unnecessary | stopped after route open (s) | worst clearance (m) | route switches |
|---|---|---|---|---|---|---|---|---|
| regression (60) | A | 9 | 0 | 13.53 (60) | 0 / 0 | 38.4 | -0.67 | 111 |
| | B | 10 | 0 | 15.06 (60) | 44 / 39 | 23.8 | -0.67 | 136 |
| | C | **8** | 0 | **13.56** (60) | 15 / 10 | 26.1 | -0.67 | 158 |
| held-out (60) | A | 9 | 0 | 13.58 (60) | 0 / 0 | 42.7 | -0.67 | 115 |
| | B | 9 | 0 | 14.85 (60) | 41 / 33 | 44.6 | -0.67 | 139 |
| | C | **8** | 0 | 14.75 (60) | 10 / 6 | 40.8 | -0.69 | 131 |
| sweeps (384) | A | 2 | 0 | 7.70 (384) | 0 / 0 | 279.2 | -0.39 | 89 |
| | B | 2 | 1 | 7.70 (383) | 59 / 54 | 144.8 | -0.63 | 106 |
| | C | 2 | 0 | 7.70 (384) | 20 / 12 | 126.9 | -0.46 | 101 |

C vs B, pair by pair: better in 23 / 22 / 49 pairs and worse in 5 / 6 / 11
(regression / held-out / sweeps). Paired median time-to-score difference is
0.0 s in every split (most cases do not involve a lost robot).
**Final, untouched seeds 201–203** (gallery cases, run once after tuning,
`stress_output_final/`): runs with contact A 9 / B 8 / **C 6**; median time to
score A 13.6 / B 15.5 / **C 14.5 s** (60 samples each); stop-to-look turns
B 43 (40 unnecessary) / **C 17 (12)**; worst clearance -0.68 m in all three
(sporadic:base, a contact in every implementation). C is better than B in 24
pairs and worse in 7. **One metric got worse:** time still stopped after the
route was physically open, B 17.8 s vs C 28.4 s in total. It comes from
crowded_fuel:base 203 (+4.7 s) and degraded:all 202 (+5.8 s), where C is in a
different position when the gap opens. The isolation check passed again.

**Every case that gets worse** is listed in `stress_output/paired.json` and
in the gallery's "Every pair where C is worse" table. The ones that matter:

* **crowded_fuel:geom seeds 3 and 101: two new contacts vs B.**
  - Seed 101 (`compare/crowded_fuel_geom@s101_before_after.html`): the
    crossing robot was last seen PARKED, then started moving while out of
    view. Neither B nor C guards a robot whose last estimate was stationary
    (the guard only considers robots seen moving). B happened to be stopped
    elsewhere looking for another robot; C, no longer stopping, drove into
    its path at 0.8 m/s. **Remaining failure, not fixed.** Guarding every
    parked robot that leaves view would add hesitation everywhere; it needs
    a decision about what parked robots at the venue do.
  - Seed 3: a robot in view drove into our rover while it was turning in
    place ("struck while stopped").
* **crowded_fuel:base seed 2**: 15.9 → 28.1 s to score, with 4 stop-to-look
  turns that were unnecessary in hindsight. C still stops to look when no
  slower speed or detour keeps its envelope clear.
* **blind_side:reacquired**: clearance 0.37–0.40 → 0.29 m (still clear).
* **sporadic:base**: clearance 1.02 → 0.28 m (seed 1); seed 103 is a contact
  in all three implementations (-0.54 / -0.69 m).
* vs A only: three_futures:reverses is 2–9 s slower (A drives into the
  reversing robot on seed 1); C keeps one necessary look in three_futures:brakes.

### Minimum clearance sensitivity (marginal contacts)

Runs within 0.02 m of contact were re-run with 10 physics sub-steps per
20 ms cycle (2 ms). The original result is the reported one; the fine result
is shown next to it in the gallery.

| run | 20 ms | 2 ms | contact changes? |
|---|---|---|---|
| C three_futures:reverses s2 | -0.007 | -0.008 | no |
| C three_futures:reverses s103 | 0.020 | 0.001 | no |
| B three_futures:reverses s1 | 0.001 | -0.000 | **yes** (touch) |
| B three_futures:reverses s103 | -0.017 | -0.033 | no |
| B crowded_fuel:geom s2 | 0.008 | 0.016 | no |
| B sporadic:far_close s3 | -0.002 | -0.004 | no |
| swept@a5251f2 sporadic:far_close s103 | 0.001 | -0.355 | **yes** |

### Wait:slow_leader seed 1, explained

* 0–1.4 s: A, B and C behave identically; all yield and head for the top route.
* **1.46 s (first divergent decision, `compare/wait_slow_leader@s1_A_vs_B.html`)**:
  the slow leader has been out of view 0.5 s. It is in the bottom lane,
  moving +x at 0.3 m/s, while the rover heads away to the top route. B's
  stop-and-look guard stops and turns back toward it. A has no guard and
  continues. C keeps moving at a reduced speed: its plausible area does not
  reach our stopping envelope at those speeds.
* B sees the leader again; the planner now prefers following it through the
  bottom gap. It yields behind it at 0.2 m/s for about 6 s, looks again at
  3.3 s, and at 11.8 s replans to the top route from a worse position.
* **21.4 s: B drives into the leader**, which turned north out of view at
  11.8 s: 9.6 s unseen, outside the 3 s guard window, so neither guard covers
  it. B: contact -0.05 m, 27.6 s. A: 1.04 m, 18.2 s. C: 1.22 m, 18.4 s with
  no stop-to-look turns.

### Restart delay: trap:top_opens (still 3.9 s in B and C)

| interval | seconds | meaning |
|---|---|---|
| visibility | 0.00 | — |
| track memory | 3.86 | gap physically open at 9.42 s; the blocking track expired at 13.28 s |
| planner | 0.00 | selected the route the same cycle the evidence allowed it |
| actuation | 0.04 | simulated receiver applied a nonzero stick |
| motion | 0.02 | simulated rover moved |

The top robot was last seen at 7.27 s, 5.99 m away. That is beyond the 5 m
in-view clearing range (`view_clear_range_m`) and the no-route look range,
so looking at it cannot clear it; the track lives out its 6 s memory. The
fixes would be shortening memory or clearance, which were ruled out, so
this is **not fixed**. It is now attributed instead of guessed.
A (a5251f2) restarts after 2.9 s here because it planned a different route.

### Determinism (benchmark harness defect found and fixed)

The A* search and the navigator's per-cycle planning budget stopped on
WALL-CLOCK time, so running 24 simulations on 4 CPUs changed routes: B's
wait:slow_leader flipped between a contact and 0.48 m clearance. The engine
now runs decisions on frozen clocks (bounded by the expansion budget) and
times `navigator.plan()` itself. The three a5251f2 failing replays still
reproduce bit-for-bit. Deadline misses counted with 4 runs in parallel on
this container (not the Jetson): A 112 / B 418 / C 160 on regression seeds;
these include CPU contention.

### Replays to open first (this round)

```bash
python -m tools.stress.suite
```

This builds the gallery (about 5 minutes on 4 CPUs; add `--full --final` for
every seed) and opens `stress_output/index.html`. The files below are written
by that command.

1. **Shove, watch this first:**
   `stress_output/runs/current/shove_skid_large@s1/replay.html#view=field`.
   Pick "Shove (simulation)" in the event list and step through to "First
   resumed drive command". The Field view shows three labelled outlines:
   CORRECTED (published pose), ODOMETRY ONLY, and SIM TRUTH (evaluation
   only). The comparison with 0993e0c, which arrives 2.25 m off, is
   `stress_output/compare/shove_skid_large@s1_before_after.html`.
2. **Lost parked robot that drives toward our lane:**
   `stress_output/compare/parked_lost_toward@s1_before_after.html`. B hits it;
   C looks once and gives way.
3. **Worst remaining failure:** `turn_traffic:approach` held-out seed 102.
   It is not in the gallery (seed 1 only), so regenerate it:
   `python -m tools.stress.suite --case 'turn_traffic:approach' --seed 102 --open`.

Screenshots: `docs/img/stress/`, including `shove_field_correction.png`.
