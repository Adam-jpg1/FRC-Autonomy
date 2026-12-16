# Phase 2 report: predictive robot tracking and dynamic navigation

> Final Phase 2 build: **da8e49a** (plus report and tooling commits). Section 6b has the late fixes; section 6c compares it with Phase 1 on matched seeds and lists the recordings.

Branch `phase2-predictive-navigation`, built on the Phase 1 checkpoint
`phase1-execution-dev` 11b152d (preserved; `phase-1-execution` e910728 and
`main` are untouched).

**Every result here is from simulation** (MapleSim physics running the
team's robot code, a synthetic colour camera, scripted robots). No physical
robot, camera or Jetson was used. Desktop timing comes from a 4-core
2.3 GHz Xeon that was also running the Java simulation. It says nothing
about Jetson timing.

## 1. Summary

| Question | Answer (simulation) |
|---|---|
| Is the bumper-to-centre defect (M8) resolved? | **Yes.** Robot centres now come from the footprint behind the visible bumper face, including clipped boxes. The median centre error is 8.5–17.6 cm, down from the 0.6 m face-as-centre error. |
| Where are surrounding robots located? | Centre error p50 8.5–17.6 cm, p95 14–30 cm across 11 tracking scenarios (target: p50 < 10 cm, p95 < 25 cm; p50 **met in 2 of 11 scenarios**, p95 met in 8 of 11). |
| How accurate is their velocity? | Median error 0.02–0.20 m/s in 6 of 11 scenarios (target < 0.25 m/s). Crossing, reversing, arcs and cases where our own robot turns are 0.28–0.50 m/s (**not met**). |
| How accurate is a 0.5 s prediction? | Median 0.20 m for constant-velocity motion (target < 0.20 m: **borderline, not met**). After abrupt manoeuvres it is 0.45 m. The published uncertainty radius contains the true position 95% of the time at 0.5 s (legacy: 34%). |
| Does a second (rear) camera help? | It cuts the bearing blind zone from 290° to 219°. In the crowd it changes contact counts but **does not improve throughput** in our runs (see §6). |
| Avoidable parked-robot collisions? | **0/10** (Phase 1: 4/10, impacts at 1.5–2.5 m/s). But the final build slides along the parked robot to 0.024 m and fails the fixture's stay-put check in 10/10 seeds (93e3df5: 0/10 failures). Not promoted; see §6b. |
| Unnecessary vetoes? | Crossing scenario, tracks veto: 108, down from 351 in Phase 1 (−69%; the target was −80%). In the crowd the target is **not met** (§6). |
| Crowded-field collection recovered? | **Partly.** On the same 10 seeds da8e49a collects 177 fuel against 181 for Phase 1 motion, while contacts we started fall from 383 to 29 (§6c). It is still below the endpoint architecture (349), which pushes through robots. |
| Is motion-reference execution still more accurate? | Yes. Execution code is unchanged from Phase 1. |
| Ready for internal promotion? | Promote the **perception and tracking** work (M8, partial-aware tracking, reacquisition, calibrated prediction, the versioned robot-track message). Do **not** treat crowd navigation as solved. |
| Is Phase 3 ready to start? | Only on uncrowded collection. Crowded navigation is still the limiting factor. |

## 2. Root causes of the Phase 1 collisions (verified)

1. **Bumper face reported as robot centre (M8).** The ground-plane hit of
   the box's bottom edge is the near bumper face. Everything downstream (the
   planner, the Java veto) treated it as the centre, so the robot sat about
   0.43 m (half a bumper) plus projection error closer than reported. With
   clipped boxes it was off by about 0.6 m. Fix: footprint model
   (`frc_perception/robot_footprint.py`). Centre = face + half depth along
   the view ray; boxes clipped at the image edge use the visible edge as an
   anchor and are marked `partial`.
2. **The parked robot was forgotten.** A search turn lasted longer than the
   4 s expiry, so the planner dropped the robot and routed through it
   (parked_v3 seeds 4–7). Fix: confirmed robots with a valid velocity at or
   below 0.5 m/s are held for 30 s (`hold_parked_robot_s`,
   `hold_parked_max_speed_mps`).
3. **"Seen empty" cleared partly visible robots.** The old test checked
   only the centre bearing. Fix: the whole robot (centre ± half width) must
   be inside the field of view before an empty view clears it.
4. **Driving into space we have not observed.** The robot approached about
   3 m/s while nearly backwards. Fix: visibility speed cap. Speed is limited
   by how far along the direction of travel the cameras have actually
   observed (`navigation.visibility`).
5. **Java received a stationary-only obstacle list with face-as-centre
   positions.** Fix: the versioned `Jetson/RobotTracks` message (centre,
   velocity, radius, age, sigma, flags) and a time-indexed veto in Java
   (patch 0017; see `docs/COLLISION_INTERFACE.md`).
6. **Found during Phase 2 benchmarking:**
   - **Second track ID after a blind gap shorter than expiry** (60f291a). A
     live but stale track was compared with a prediction capped at 1 s, so a
     robot driving front camera → blind side → rear camera got a new ID.
     Affected scenarios: handoff+rear, five+rear and occlusion, all now 1 ID
     per robot.
   - **Hold guard rejected every escape** (93e3df5). Cross seed 4: a stale
     duplicate track put our own position inside its "static" margin, so
     every escape, including straight away, was judged infeasible and we
     held while a robot drove into us.
   - **Search turns next to a robot** (b6a1d43). Turning a rectangle in
     place swings its corners about 0.18 m outward. In the crowd most
     contacts we started while stopped came from this.

## 3. Tracking and prediction (offline bench, 5 seeds, footprint centres)

`scripts/sim/tracking_bench.py`, at the current commit:

| scenario | cameras | centre p50 m | centre p95 m | velocity p50 m/s | IDs per robot |
|---|---|---|---|---|---|
| approach | front | 0.128 | 0.202 | 0.07 | 1 |
| arc | front | 0.113 | 0.172 | 0.47 | 1 |
| brake | front | 0.141 | 0.242 | 0.12 | 1 |
| close pair | front | 0.123 | 0.281 | 0.17 | 1 |
| close parked, we turn | front | 0.106 | 0.179 | 0.50 | 1 |
| cross | front | 0.136 | 0.304 | 0.30 | 1 |
| five robots | front | 0.109 | 0.259 | 0.20 | 1 |
| camera handoff | front + rear | 0.130 | 0.216 | 0.15 | 1 (was 2) |
| occlusion | front | 0.092 | 0.157 | 0.02 | 1 (was 2) |
| parked, we turn | front | 0.085 | 0.146 | 0.28 | 1 |
| reverse | front | 0.144 | 0.221 | 0.29 | 1 |

The footprint model beats face-as-centre in every scenario.

Prediction error by horizon (footprint centres, constant-velocity model):

| horizon | p50 steady motion | p50 after abrupt change | uncertainty coverage | legacy coverage |
|---|---|---|---|---|
| 0.25 s | 0.17 m | 0.19 m | 93.8% | 28.5% |
| 0.5 s | 0.20 m | 0.45 m | 95.0% | 34% |
| 1.0 s | 0.36 m | 0.90 m | 97.6% | 26% |
| 1.5 s | 0.54 m | 1.65 m | 98.8% | 23% |

A constant-turn-rate model (ctrv) was tested and is worse beyond 0.5 s, so
constant velocity stays the default. Uncertainty radius
`r(t) = 1.5·sqrt(σp² + (σv·t)²) + ½·a·t²` (σp 0.12 m, σv ≥ 0.2 m/s,
a 1.0 m/s²), capped at 2 s.

How fast predictions adapt: the "after abrupt change" column measures it.
At 0.5 s the error after a brake or reversal is 0.45 m against 0.20 m for
steady motion, so for roughly half a second after a manoeuvre the
prediction should be treated as only as good as its (wider) uncertainty
circle.

### 3.1 Why the centre targets were missed, and the box_fit estimator

Investigation (§3.2 of the brief). Our own pose is exact in this bench, so
capture-time pose is not the cause here. With box noise off, a parked robot
seen while we only turn in place still moved 0.1–0.3 m in the estimate. The
footprint model ranges the box's bottom-CENTRE pixel. The lowest row of a
bumper box belongs to the nearest corner, but its centre column does not, so
off the image centre that pixel is not a point on the robot. The tracker
reads the drift as velocity: 0.28 m/s for a parked robot (parked, we turn)
and 0.50 m/s (close parked, we turn).

`robot_center_model = "box_fit"` (`frc_perception/robot_box_fit.py`) fits a
square bumper band to all four box edges (Gauss-Newton, 12 yaw starts,
vectorized, desktop well under 4 ms per detection). It keeps the footprint
estimate for clipped boxes, for fits with an RMS edge residual above 6 px or
a move of more than 0.5 m, and when the bumper top height is unknown. The
occupancy radius is unchanged (still every orientation). The fitted yaw is
not reported: a square looks the same every 90°.

Same bench, same 5 seeds:

| scenario | centre p50 footprint → box_fit | velocity p50 footprint → box_fit |
|---|---|---|
| approach | 0.128 → 0.033 m | 0.07 → 0.05 m/s |
| arc | 0.113 → 0.045 | 0.47 → 0.44 |
| brake | 0.141 → 0.037 | 0.12 → 0.10 |
| close pair | 0.123 → 0.049 | 0.17 → 0.13 |
| close parked, we turn | 0.106 → 0.008 | 0.50 → 0.03 |
| cross | 0.136 → 0.035 | 0.30 → 0.08 |
| five robots | 0.109 → 0.032 | 0.20 → 0.19 |
| camera handoff | 0.176 → 0.176 | 0.15 → 0.15 |
| occlusion | 0.092 → 0.007 | 0.02 → 0.02 |
| parked, we turn | 0.085 → 0.016 | 0.28 → 0.06 |
| reverse | 0.144 → 0.039 | 0.29 → 0.10 |

| horizon | p50 steady, footprint → box_fit | p50 abrupt, footprint → box_fit | coverage box_fit |
|---|---|---|---|
| 0.25 s | 0.18 → 0.09 m | 0.19 → 0.10 m | 96.5% |
| 0.5 s | 0.23 → 0.11 m | 0.48 → 0.24 m | 97.9% |
| 1.0 s | 0.37 → 0.30 m | 0.89 → 0.63 m | 98.5% |
| 1.5 s | 0.58 → 0.40 m | 1.70 → 1.81 m | 100% |

Two caveats. First, the five-robot scenario showed 2 IDs for one robot in 2
of 5 seeds. That is a fixture artifact: the scripted circling robot drives
through the parked robot (centres 0.26 m apart, which cannot happen
physically), so the bench's nearest-track scoring credits it with the parked
robot's track. The tracks themselves did not swap. The fixture is left
unchanged. Second, this is exact only for the simulated square band. Real
labels, bumper shapes, lens calibration and box noise make the gain smaller;
it must be re-measured on recordings. **Default stays `footprint`** until a
live closed-loop run confirms it (section 6). Without a measured
`ranging.robot_bumper_top_m` (MUST INPUT), box_fit behaves exactly like
footprint.

**Live closed-loop check (10 seeds each, simulation, all timing-qualified).**
Same build (6063641), box_fit against footprint:

| fixture | arm | fuel total | contacts | started by us | worst overlap / clearance | other |
|---|---|---|---|---|---|---|
| parked | footprint | 0 (unreachable) | 0 | 0 | worst clearance 0.157 m | moved p50 0.12 m |
| parked | box_fit | 0 (unreachable) | 0 | 0 | worst clearance 0.232 m | moved p50 3.3 m |
| crossing | footprint (b6a1d43) | 44 | 164 | 14 | −0.049 m | vetoes 591 |
| crossing | box_fit | 50 | 59 | 16 | −0.069 m | vetoes 295 |
| crowd | footprint (b6a1d43, repeat) | 177 | 136 | 33 | −0.019 m | 2 trials froze (section 6b) |
| crowd | box_fit | 166 | 215 | 34 | −0.041 m | vetoes 2636 |

With the footprint estimator the parked robot's centre sits close enough to
the rover's start that the planner barely moves it (0.03–0.12 m in every
parked run since parked_v7); with box_fit it searches the open side (3.3 m)
and still keeps at least 0.23 m. Crossing has a third of the contacts but a
worse worst overlap; the crowd is within run-to-run noise. Because one
safety measure got worse in crossing and the bumper top height is a MUST
INPUT, **box_fit stays opt-in**; it is the leading candidate for the default
once more crossing trials and a measured bumper height are available.

Velocity in the arc scenario (0.44 m/s) is still poor. It is the
constant-velocity filter lagging a turning robot, not a centre bias; ctrv
did not help beyond 0.5 s. A Kalman/IMM filter was not implemented: with the
centre bias removed, the remaining velocity errors are concentrated in
turning and the first 0.5 s after a manoeuvre, and the measured gain from
ctrv was negative, so there is no measured case for it yet.

Blind zones (bearing only; there is also about 0.4–0.6 m of near-range
blind zone below the camera):

| cameras | total blind | largest gap |
|---|---|---|
| front 70° | 290° | 290° |
| front 70° + rear 70° | 219° | 110° |
| front 70° + rear 120° | 169° | 84° |
| front 120° + rear 120° | 119° | 60° |
| front 150° + rear 150° | 59° | 30° |

## 4. Parked robot (the original Phase 1 collision)

Ten seeds, motion-reference execution:

| run | code | trials with contact | worst clearance |
|---|---|---|---|
| Phase 1 motion | 11b152d | 4/10 (1.5–2.5 m/s impacts) | −0.112 m |
| parked_v5 | before turn guard | 0/10 | 0.004 m (escape graze) |
| parked_v6 | 7a3fc35 + Java accel 0.3 | 0/10 | 0.161 m |
| parked_v7 | 93e3df5 | 0/10 | 0.264 m |
| parked_v9 | **da8e49a (final)** | 0/10 | 0.024 m; moves up to 1.2 m and fails the fixture's stay-put check in 10/10 (§6b) |

Fuel in this fixture is unreachable by design, so collected = 0 is expected.
The rover now backs out of the parked robot's margin while searching. It is
limited to 0.35 m/s because it moves sideways into space it has not
observed.

## 5. Robot crossing ahead (10 seeds, 15 s)

| arm | fuel total | contacts | contacts we started | worst overlap | unnecessary / necessary / missed vetoes |
|---|---|---|---|---|---|
| Phase 1 motion (11b152d) | 50 | 219 | 44 | −0.107 m | 351 / 13 / 620 |
| Phase 2, legacy veto, before fixes | 35 | 70 | 27 | −0.063 m | 1625 / 195 / 375 |
| Phase 2, tracks veto, before fixes | 40 | 147 | 35 | −0.103 m | 574 / 13 / 696 |
| Phase 2, legacy veto, 93e3df5 | 33 | 102 | 18 | −0.021 m | 1598 / 206 / 556 |
| Phase 2, tracks veto, 93e3df5 | 47 | 72 | 22 | −0.061 m | 108 / 6 / 691 |
| **Phase 2, tracks veto, b6a1d43 (turn guard)** | **44** | **164** | **14** | **−0.049 m** | **134 / 8 / 728** |

Missed-veto counts are now deduplicated: the Java side re-evaluates the same
request (heartbeat and stamp) several times, and earlier drafts counted each
copy, which gave 967 for 93e3df5 instead of 691.

With the turn guard, total contacts rose (72 to 164), but contacts we
started fell (22 to 14). Fuel paired against 93e3df5: 6 seeds better, 2
worse. The extra contacts are robots driving into a rover that now holds
its heading instead of turning away; the rover started fewer of them, and
the worst overlap is smaller. In the crowd the guard reduced both totals
(section 6), so the guard stays.

### What the missed conflicts are (deduplicated, 1 s horizon)

| category | Phase 1 motion | 93e3df5 | b6a1d43 |
|---|---|---|---|
| missed total | 451 | 691 | 728 |
| already touching and pushing (closing > 0.1 m/s) | 161 | 147 | 307 |
| already touching, sliding | 7 | 11 | 17 |
| constant-velocity artifact (no conflict with the true future) | 99 | 189 | 181 |
| no contact followed within 1 s | 35 | 175 | 97 |
| a contact followed that we started | 66 | 133 | 25 |
| a contact followed that the other robot started | 83 | 36 | 101 |

Joining the pushing requests with the decision log (`scripts/sim/push_analysis.py`)
shows the cause. In the crowd, 453 of 486 pushing requests had the touching robot
outside the front camera's view, and 434 were against a robot that had never been
tracked in the previous 3 s. The Java veto checks the tracks the Jetson sends, so
it cannot veto a robot no camera has seen. The fix is coverage (rear or wider
cameras, Phase 4 hardware) and a drivetrain stall or contact detector on the Java
side (Phase 3/4). It is not a veto-logic bug, and shrinking or loosening the veto
would not change it.

"Necessary", "unnecessary" and "missed" are judged against truth over a
1 s horizon (`scripts/sim/veto_classify.py`). They depend on that horizon.
The tracks veto is now permissive: 967 requests that truth says conflicted
were not vetoed. Contacts still fell by half, because the Jetson planner,
not the Java veto, does most of the avoiding. Every trial still has at
least one brief contact. The actors ignore us and drive into a stopped
rover. Some of those contacts can only be avoided by moving away, and the
hold guard now does that.

## 6. Crowded field (10 seeds, 30 s, defender + chasers + partner)

| arm | fuel median / total | contacts we started | worst overlap | time in "no route" |
|---|---|---|---|---|
| Phase 1 endpoint | 35 / 349 | 250 | — | — |
| Phase 1 motion | 16 / 181 | 383 | −0.18 m | — |
| Phase 2, legacy veto | 26 / 289 | 184 | −0.087 m | — |
| Phase 2, tracks veto, accel 0.3 (sweep run) | 20.5 / 260 | 72 | −0.028 m | — |
| Phase 2, tracks veto, accel 0.3 (confirmation run, 7a3fc35) | 21.5 / 212 | 120 | −0.039 m | 72% |
| Phase 2, 93e3df5, single camera | 16 / 192 | 178 | −0.043 m | 53% |
| Phase 2, 93e3df5, front + rear | 18 / 228 | 178 | −0.052 m | 38% |
| Phase 2, 93e3df5, single camera, repeat | 20 / 247 | 120 | −0.037 m | 49% |
| **Phase 2, b6a1d43 (turn guard), single camera** | **16.5 / 167** | **47** | **−0.035 m** | 6% (+37% hold) |
| **Phase 2, b6a1d43 (turn guard), single camera, repeat** | **18 / 177** | **33** | **−0.019 m** | 1% (+44% hold) |
| **Phase 2, da8e49a (final), single camera** | **14.5 / 177** | **29** | **−0.039 m** | route selected in 37% of cycles (turn guard repeat: 6%) |

Turn guard, pooled over both repeats (20 trials each side, all timing-qualified):

| | before guard (93e3df5) | with guard (b6a1d43) |
|---|---|---|
| all contacts | 1212 + 1122 = 2334 | 168 + 136 = 304 (−87%) |
| contacts we started | 178 + 120 = 298 | 47 + 33 = 80 (−73%) |
| worst overlap | −0.043 / −0.037 m | −0.035 / −0.019 m |
| fuel total | 192 + 247 = 439 | 167 + 177 = 344 (−22%) |
| time share: making room / hold / no route | 30% / 0% / 49% | 52% / 44% / 1% (repeat) |

Decision: **keep the guard.** It removes most contacts, including the
rotations into robots during "no feasible route" that caused the extra
contacts we started before it. The cost is real: 22% less fuel. With the
guard, the rover spends about 95% of crowd time making room or holding, so
crowd throughput is now limited by decision-making (when to wait, sidestep
or retarget), not by safety or tracking. That work moves to Phase 3.

The same code at accel 0.3 gave 72 and then 120 contacts we started on
two runs of the same 10 seeds. Run-to-run variation in this scenario is
large: the sim is not deterministic, because Java and Python run on
separate clocks. Treat differences under about 40% as noise.

Why the crowd is still worse than the endpoint architecture: in every
Phase 2 arm the rover spends 38–72% of cycles with **no feasible route**.
The defender holds a point just ahead of the rover, and the other robots'
inflated, swept margins close every gap. The endpoint architecture "wins"
by pushing through. It started 250 contacts at higher speed, which is not
acceptable on a real field. Fixing this needs Phase 3 work: wait, sidestep
or retarget instead of a binary route/no-route decision. It is not a
tracking problem.

## 6a. Uncrowded collection against Phase 1 (5 seeds, 71–75, motion)

Same seeds and fixtures as the Phase 1 report, collection pieces per trial
(physical pickups in the sim):

| fixture | Phase 1 (11b152d) | Phase 2 (c67e50d) | median paired Δ | seeds better / worse |
|---|---|---|---|---|
| line | 5, 6, 6, 6, 6 | 6, 6, 6, 6, 6 | +0 | 1 / 0 |
| adjacent | 24, 24, 24, 24, 24 | 24, 23, 24, 24, 24 | +0 | 0 / 1 |
| wide | 17, 15, 18, 17, 18 | 17, 14, 18, 15, 11 | −1 | 0 / 3 |
| dense | 40, 40, 36, 42, 37 | 34, 35, 37, 13, 40 | −5 | 2 / 3 |

All 20 trials were timing-qualified. Phase 2 is unchanged on line and
adjacent and worse on wide and dense. The cause is the Phase 2 unseen-space
speed cap, through two separate effects. Counts are replay frames (about
30 per second) in which the cap lowered the sent motion; trials are 8 s:

| trial | frames | capped | at start (from rest) | later | later, travel >35° off the nose |
|---|---|---|---|---|---|
| dense 71 | 237 | 70 | 52 | 18 | 0 |
| dense 72 | 239 | 29 | 28 | 1 | 4 |
| dense 73 | 239 | 61 | 32 | 29 | 15 |
| dense 74 | 238 | 106 | 0 | 106 | 41 |
| dense 75 | 239 | 52 | 35 | 17 | 0 |
| wide 71 | 238 | 41 | 22 | 19 | 12 |
| wide 72 | 239 | 50 | 26 | 24 | 14 |
| wide 73 | 238 | 51 | 28 | 23 | 23 |
| wide 74 | 239 | 71 | 58 | 13 | 5 |
| wide 75 | 239 | 119 | 26 | 93 | 63 |

1. **Start from rest (every trial, 0.7–1.9 s).** Standing still, the
   space beside the front bumper corners has never been inside the camera's
   view, and a robot could hide there with a corner in our forward
   corridor. The cap holds the rover at 0.35 m/s until it has driven about
   0.4 m forward (reproduced offline). This is the cap working as designed;
   it costs a large share of an 8 s trial but little in a full match.
2. **Travel outside the camera's view (the two worst trials).** When a
   sweep starts, the rover translates toward the pass while still facing its
   old heading, up to about 66° off the nose; the heading turns toward the
   pass heading, not toward the travel direction. Dense 74 (13 pieces) and
   wide 75 (11 pieces) spent most of their capped frames this way. Dense 74
   also started with a stale robot track from a robot visible before the
   fixture's pose reset (harness start-up).

An earlier draft attributed all of the loss to sideways and backward
travel; the start-from-rest effect was found afterwards from the replays
(`scripts/sim/visibility_cap_split.py TRIAL_DIR...`).

The cap is correct for safety: moving fast into unobserved space is how the
Phase 1 rover reversed into a parked robot. Phase 3 work: make the
collection policy look where it is going during transitions, report the
start-from-rest period separately, and use longer trials so it does not
dominate the comparison. Camera coverage (rear camera) is Phase 4.

## 6b. Late Phase 2 fixes, clean reruns only

All rows are 10 seeds, simulation, and come from benches with one Jetson
publisher (section 9 explains the withdrawn ones). "Started" counts contact
onsets where our rover closed faster than the other robot; "worst" is the
deepest bumper overlap (negative) or the smallest gap (positive). Repeating
an unchanged build moves contacts by up to ±50% (crowd `turn` vs
`turn_r2`: 168 vs 136 contacts, 47 vs 33 started), so only large or
consistent differences are read as effects.

Fixes, in order:

1. **Stale duplicate track kept out of collision checks** (adf6f02): a
   robot observed under a new ID left its old, unobserved track as a circle
   over our position, freezing the rover.
2. **Robot against our bumper observed** (b9464fb, corrected by 7d30e94): a
   robot box cut by the image bottom is bounded by the ground point under
   the bottom row; the robot's near face lies between our bumper and that
   bound (`tests/test_close_range_robot.py`).
3. **Moving-search rotation held near a robot** (7dde639): spinning while
   edging past the parked robot swept our corners to 0.008 m of it.
4. **Start refusal judged on physical evidence** (7afbb29, da8e49a): a
   predicted sweep over our position is escaped, not refused; a robot seen
   only cut by the image edge is judged by its measured visible surface,
   not its 1.22 m partial bound. Without this, fix 3 froze the parked rover
   at its start in 8 of 10 seeds.
5. **Optional decisive escape** (d51b737, off by default): each step out of
   a robot's margin must gain clearance at half its length. Benchmarked as
   an arm; see the table note.

| scenario | build | fuel | contacts | started | worst | travel / note |
|---|---|---|---|---|---|---|
| parked | boxfit (before 1) | 0 | 0 | 0 | 0.232 m | moves past (median 3.3 m) |
| parked | c3f32e3 (1+2) | 0 | 0 | 0 | 0.008 m | spins past the robot |
| parked | 7dde639 (+3) | 0 | 0 | 0 | 0.271 m | **frozen at start** (median 0.1 m) |
| parked | **da8e49a (+4)** | 0 | 0 | 0 | 0.024 m | moves (median 1.2 m); slides past it; **fails the fixture check 10/10** |
| parked | d51b737, escape ratio 0.5 (arm) | 0 | 0 | 0 | 0.296 m | stays put (9 of 10 seeds 0.0 m); passes the fixture check 9/10 |
| crossing | boxfit | 50 | 59 | 16 | −0.069 m | |
| crossing | adf6f02 (1 only) | 38 | 223 | 54 | −0.083 m | |
| crossing | c3f32e3 | 50 | 115 | 26 | −0.068 m | |
| crossing | 7dde639 | 40 | 282 | 58 | −0.055 m | |
| crossing | **da8e49a** | 48 | 214 | 17 | −0.063 m | |
| crowd | turn guard (b6a1d43), two runs | 167 / 177 | 168 / 136 | 47 / 33 | −0.035 / −0.019 m | |
| crowd | boxfit | 166 | 215 | 34 | −0.041 m | |
| crowd | c3f32e3 | 162 | 187 | 44 | −0.025 m | |
| crowd | 7dde639 | 156 | 159 | 43 | −0.047 m | |
| crowd | **da8e49a** | 177 | 288 | 29 | −0.039 m | seed 7 alone: 49 fuel, 137 contacts |

Decisions:
- **Fixes 1–4 are kept.** Each removes a reproduced failure with a test
  that failed first. Fix 4 is what makes fix 3 usable. On the
  benchmarks, da8e49a has the fewest contacts started by us in the crowd
  (29) and close to the fewest in crossing (17), no parked contact and no
  freeze. Its total contacts are high in crossing and crowd. Most of those
  are other robots driving into a rover that is holding or escaping. That
  is a Phase 3 decision problem (see below), not a perception defect.
- **The close-range fix's effect on contacts is not established.** The
  earlier "contacts we started fall to 3–6" came from the contaminated
  window, where a crawling rover started almost nothing. A clean crossing
  rerun of the build just before it (adf6f02) started 54 contacts against
  26 for c3f32e3 (fix 1+2) and 17 for da8e49a, with a deeper worst overlap
  (−0.083 m). That is consistent with the fix helping, but boxfit (before
  fix 1) started only 16, so the spread between builds is close to the
  run-to-run noise. Its justification remains the reproduced observation
  defect (offline: every frame of the 2 s before contact was refused).
- **Parked: the final build fails the fixture's own acceptance check.**
  The parked fixture's smoke test (`closed_loop_smoke.py`) fails a trial
  that moves the rover more than 0.2 m, because the fuel is unreachable by
  design. 93e3df5 passed 10/10, 7dde639 6/10, da8e49a **0/10**, the escape
  arm 9/10. An earlier draft of this section called the escape arm's
  stillness a freeze and da8e49a's movement progress; that was wrong. What
  drives the movement (traced in seed 6 and reproduced offline):
  1. **Circle model.** Both robots are circumscribing circles. At the
     start (centres 1.3 m apart) the model already reports contact while
     the real gap is 0.44 m. The escape rule only forbids getting worse in
     the model, so the rover can drive diagonally along the robot's face,
     holding model clearance near zero while the real gap shrinks to
     0.024 m. It does this on its way to a neutral-zone search point.
  2. **False velocity while we rotate.** With the footprint estimator the
     parked robot's centre drifts as our camera turns: 0.47 m in four
     frames live, giving 2.3 m/s; offline (`close_parked_turn`) −0.38 m/s,
     after which the track coasts 0.25 m along that velocity. The hold guard
     then "makes room" from a robot that never moved. box_fit removes most
     of this offline (§3.1) but needs the bumper-top height, a MUST INPUT.
  The escape arm (each escape step must gain clearance at half its
  length) keeps the rover still here, but it breaks
  `tests/test_unseen_guard.py::test_robot_lost_beside_our_route_stops_translation_and_turns_to_look`
  and has no crossing or crowd results yet. It stays off. **This behaviour
  (escaping and searching next to a parked robot) is not promoted.** The
  fix belongs in Phase 3: an oriented-footprint collision model, an
  escape that must leave the margin, and no velocity from centre drift
  while we rotate.
- **Remaining crowd behaviour is a decision problem, moved to Phase 3:**
  31–45% of crowd time is "making room" and 24–30% holding. The rover
  starts beside robots, the defender keeps it pinned, and the planner
  offers hold, escape or nothing; it never weighs a different region.

## 6c. Final build against Phase 1, matched seeds

Same fixtures, seeds and actor scripts; Phase 1 is motion-reference
execution at 11b152d with its own team patches (0001–0016), Phase 2 is
da8e49a with 0001–0019. Simulation only. Every trial is timing-qualified.

| scenario (seeds) | build | fuel | contacts | we started | worst | contact time |
|---|---|---|---|---|---|---|
| parked (1–3) | Phase 1 | 0 | 10 | 9 | −0.074 m, 2.3 m/s impact | 0.8 s |
| parked (1–10) | Phase 2 | 0 | 0 | 0 | +0.024 m | 0 s |
| crossing (1–10, 15 s) | Phase 1 | 50 | 219 | 44 | −0.107 m | 6.4 s |
| crossing (1–10, 15 s) | Phase 2 | 48 | 214 | 17 | −0.063 m | 2.9 s |
| crowd (1–10, 30 s) | Phase 1 | 181 | 797 | 383 | −0.180 m | 77.1 s |
| crowd (1–10, 30 s) | Phase 2 | 177 | 288 | 29 | −0.039 m | 4.8 s |
| crowd 60 s (seed 2) | Phase 1 | 21 | 211 | 118 | −0.090 m | 8.6 s |
| crowd 60 s (seed 2) | Phase 2 | 19 | 4 | 0 | −0.003 m | 0.0 s |

Reading:
- In the crowd, Phase 2 collects about the same fuel as Phase 1 (−2%)
  with 92% fewer contacts started by us and 94% less time in contact.
  The crowd collection loss reported earlier came from intermediate
  builds; the final build has recovered it against Phase 1 motion, but
  not against the endpoint architecture (349).
- Crossing: the same fuel, contacts we started down 61%, shallower worst
  overlap. Total contacts are unchanged, because other robots still drive
  into a rover that holds; that is a Phase 3 decision problem.
- Parked: no contact, but Phase 2 slides along the robot to 0.024 m and
  fails the fixture's stay-put check (section 6b).
- The 60 s run is one seed. It shows sustained behaviour, not a
  statistical result.

### Recordings and replays

Side-by-side replays (left Phase 1, right Phase 2) on one MapleSim clock,
and 1× recordings of the Field and Drive views, for these seeds:

| name | scenario | seed | what to look for |
|---|---|---|---|
| `parked` | parked robot ahead | 2 | Phase 1 drives into the parked robot at 2.3 m/s; Phase 2 keeps it as an obstacle while it is out of view |
| `crossing` | robot crossing ahead | 10 | Phase 1 starts 31 contacts; Phase 2 two |
| `crowd` | defender, chasers, partner, 30 s | 2 | dense moving traffic with five other robots |
| `demo60` | the same crowd, 60 s uninterrupted | 2 | sustained crowded collection |

Not recorded live: backwards blind approach, sudden direction change,
temporary occlusion and camera handoff. Those are covered by the offline
tracking bench (section 3), which has no MapleSim scene to record.

Browser check (`tools/inspector/phase2_check.js`, Chromium at 1366×768),
on the generated pages, all four pairs pass:
- both panes land on the requested MapleSim time, within one decision
  cycle of each run (offsets ≤ 0.07 s);
- the drawn route equals the follower path of the selected cycle (19
  cycles per run, 0 mismatches);
- every robot track carries its ID;
- no page errors.

The 60 s Phase 2 run has one 0.2 s gap between decision cycles near a
probe time, a missed deadline that is visible in the replay.

## 7. Jetson processing budget (desktop only)

Crowd runs, 10 seeds, about 10 000 cycles each, same desktop:

| stage | Phase 1 p50 / p95 / p99 | Phase 2 p50 / p95 / p99 |
|---|---|---|
| tracking | 0.12 / 7.4 / 13.6 ms | 1.17 / 7.5 / 13.3 ms |
| navigation | 4.8 / 25.9 / 52.8 ms | 5.1 / 18.6 / 39.2 ms |
| deadline misses | 4.0% | 1.8% |

The extra cost is about 1 ms median tracking (footprint and prediction
math). Inference here is the synthetic camera, not YOLO, and two cameras
double the YOLO work on a Jetson. **Jetson timing is not measured.**

## 8. Changed test expectation

`tests/test_robot_tracking.py::test_robot_out_of_view_stays_a_collision_obstacle_until_its_track_expires`
now sets `hold_parked_robot_s=0.0`. The test checks expiry. A parked robot
is now deliberately held for 30 s (§2.2), so the test pins the old timing
to keep checking what it was written for.

## 9. Incidents during benchmarking

- During `parked_v3` I edited the team working copy that the bench was
  rebuilding from. Trials 8–10 did not compile and have no metrics. The work
  moved to a separate working copy, and later runs are unaffected.
- The first dual-camera crowd run passed `--extra --rear`, which argparse
  rejects. It was rerun as `--extra=--rear` (crowd_fix_rear).
- **Contaminated benches (12-16, 05:48–06:27).** Stopping a bench queue
  left one perception process running. It kept publishing `Jetson/*` on
  the simulator's NT server through every later trial, so each trial had
  two publishers: heartbeats went backwards and the goal alternated between
  the two processes' choices. Java restarted the motion stream from rest
  every few cycles, and the rover crawled (crossing: 0 fuel in all 10
  trials of two builds). All nine benches from that window
  (`crowd_noxclose`, `crowd_close`, `parked_close`, `cross_close`,
  `crowd_close2` and their Phase 3 twins) are withdrawn and rerun; their
  earlier conclusions in section 6b are replaced. Two guards now prevent a
  repeat: a trial whose heartbeat goes backwards is unqualified
  (`scripts/sim/trial_clock.py`, `tests/test_phase3_measure.py`), and the
  bench runner stops everything a job leaves behind before the next job.

## 10. Team patches

`team_patches/0001–0019` applied to `ronin7447/2026-rebuilt` c2ba38a
reproduce the integration tree exactly (tree 6375cb5…). New in Phase 2:
- 0017: versioned robot tracks and the time-indexed veto.
- 0018: a simulation-only acceleration override.
- 0019: the 0.3 m/s² unmodelled-acceleration term.

Java tests: 159, with only the 3 known baseline failures (FieldTargetsTest,
RobustShotModelTest, ShotEvaluatorFixtureParityTest). Nothing was pushed to
the team repository. `ENABLE_MOTION_REFERENCE` and `ENABLE_JETSON_DRIVE`
stay false.

## 11. Needs physical calibration

- Robot footprint depth and width of opponents (the 0.86 m square is the
  sim value).
- Camera mount, pitch, field of view and range for both cameras. The rear
  camera mirrors the front placeholder and is not yet bought.
- Braking (2 m/s²) and reaction (0.2 s) used by the Java veto. Simulation
  achieves more; do not raise them without measurements on carpet.
- Detection range and accuracy of the real YOLO model on real bumpers.
- Prediction constants (σp, σv, unmodelled acceleration 0.3 m/s²) were
  tuned on scripted robots.
- Jetson cycle time with two cameras and real inference.

## 12. Readiness

- **Simulation, promote:** robot centre estimation (M8), partial-aware
  tracking, reacquisition, calibrated prediction, the versioned robot-track
  message and time-indexed Java veto, the start-refusal and search-turn
  guards. Against Phase 1 on matched seeds they cut contacts we start by
  61% (crossing) and 92% (crowd) at about the same fuel.
- **Simulation, blocked:** escaping and searching next to a parked robot.
  The final build fails the parked fixture's stay-put check in 10 of 10
  seeds (slides to 0.024 m); 93e3df5 passed all 10. This is a clearance
  regression without contact, and it blocks promotion of that behaviour
  until the Phase 3 fix in §6b lands.
- **Simulation, not solved:** crowd decision-making. The rover selects a
  route in only 37% of crowd cycles; the rest are blocked goals (fuel
  inside robot margins) and no-route cycles, and other robots still drive
  into it while it holds. This moves to Phase 3.
- **Tracking targets:** centre p50 met in 2 of 11 scenarios, velocity in
  6 of 11, 0.5 s prediction borderline. Coverage of the uncertainty radius
  is 95%, which is what the veto relies on.
- **Hardware:** not started. Every geometry and timing constant above is a
  placeholder.
- **Competition:** not ready. Activation stays disabled.

Phase 3 can start from da8e49a.

## 13. Reproduction

```bash
python -m pytest
python test_decisions.py --scenario all
python scripts/sim/tracking_bench.py --centers footprint --layouts front rear --seeds 1 2 3 4 5
python scripts/sim/execution_bench.py --team ../2026-rebuilt --out out/crowd --live crowd --seeds 1 2 3 4 5 6 7 8 9 10 --seconds 30 --arms motion --variant single:FRC_SIM_ROBOT_CENTER=footprint
python scripts/sim/execution_bench.py --team ../2026-rebuilt --out out/crowd_rear --live crowd --seeds 1 2 3 4 5 6 7 8 9 10 --seconds 30 --arms motion --variant dual:FRC_SIM_ROBOT_CENTER=footprint --extra=--rear
python scripts/sim/execution_bench.py --team ../2026-rebuilt --out out/cross --live cross --seeds 1 2 3 4 5 6 7 8 9 10 --seconds 15 --arms motion --variant final:FRC_SIM_ROBOT_CENTER=footprint --variant legacyveto:FRC_SIM_ROBOT_CENTER=footprint,FRC_SIM_OBSTACLES=legacy
python scripts/sim/execution_bench.py --team ../2026-rebuilt --out out/parked --live parked --seeds 1 2 3 4 5 6 7 8 9 10 --arms motion --variant final:FRC_SIM_ROBOT_CENTER=footprint
python scripts/sim/crowd_summary.py crowd=out/crowd rear=out/crowd_rear
python scripts/sim/parked_summary.py out/parked
python scripts/sim/veto_classify.py out/cross/live-*/motion-final/
python scripts/sim/crowd_seeds.py crowd final=out/crowd
# paired replay and recordings (BEFORE and AFTER are trial folders of the same seed)
python scripts/sim/replay.py AFTER/trial.json --out AFTER/replay.html --compare BEFORE --physics-compare --portable --labels "Phase 1 (11b152d),Phase 2 (da8e49a)"
node tools/inspector/collection_video.js AFTER/comparison.html crowd_field.mp4 field
node tools/inspector/collection_video.js AFTER/comparison.html crowd_drive.mp4 drive
node tools/inspector/phase2_check.js PAIR_DIR   # PAIR_DIR holds before/ and after/
```

`--team` is a copy of `ronin7447/2026-rebuilt` at c2ba38a with
`team_patches/*.patch` applied (`git am`). Each trial writes `replay.html`,
which opens in the inspector (Drive and Field views; the "uncertainty" layer
shows the prediction circles).
