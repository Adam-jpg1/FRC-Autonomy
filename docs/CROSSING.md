# Faster tracker response and timing-aware crossing

Everything on this page was measured in **simulation** with synthetic
detections. Real camera accuracy, real detection noise and Jetson timing are
**UNVERIFIED** until they are measured on hardware (rows 23–25 of
`HARDWARE_BRINGUP.md`).

## 1. Tracker: velocity of another robot

### What changed

`world_model.velocity_estimator` (default `"adaptive"`; `"window"` keeps the
old behaviour).

The old estimator fitted one straight line to every sample in the 0.6 s
window. After a reversal, half the window still held the old motion, so the
estimate lagged: with clean 20 Hz samples and +2 → −2 m/s it still read
**+0.90 m/s 0.20 s later**.

The adaptive estimator fits three models to the same window and keeps the
simplest one the data supports:

| model | meaning |
|---|---|
| line | constant velocity (the old fit) |
| knee | velocity changed at one sample time, position continuous, ≥2 samples after it |
| quadratic | constant acceleration (gentle braking) |

A maneuver model is accepted only when it lowers the residual by more than
`maneuver_threshold` (16) times the measurement variance. The measurement
noise is the configured `measurement_noise_robot_m` (0.05 m, UNVERIFIED) or
an online estimate from the residuals, whichever is larger, so a noisier real
camera does not produce phantom maneuvers. For robots the track position is
the fitted value at the newest sample, which has no lag.

The same-camera robot merge radius is now 0.65 m
(`merge_distance_robot_same_camera_m`). At 0.9 m, two robots passing close
together in one camera image were merged into one detection, which swapped
track IDs. Detections from different cameras still merge at 0.9 m.

### Before / after

`python scripts/tracker_response.py --trials 200`. Noise 0.05 m (σ) on each
axis, 20 Hz, 200 trials. Values are median / p90. "Direction change" is when
the estimate first points the new way along the motion axis. "Settled" is
when the estimate stays within 0.5 m/s of the truth.

| maneuver | metric | before (window) | after (adaptive) |
|---|---|---|---|
| reversal +2 → −2, instant, clean | estimate at +0.20 s | **+0.90 m/s** | **−2.00 m/s** |
| | direction change | 0.30 s | 0.10 s |
| | settled | 0.50 s | 0.10 s |
| same, noisy | settled | 0.50 / 0.50 s | 0.15 / 0.35 s |
| | RMS error over 1 s | 1.91 / 1.95 m/s | 1.22 / 1.28 m/s |
| reversal at 8 m/s² | direction change (clean / noisy) | 0.60 / 0.55 s | 0.40 / 0.35 s |
| | RMS error | 1.39 m/s | 0.74 m/s |
| braking 2 m/s → 0 at 6 m/s² | direction change | 0.50 s | 0.35 s |
| | RMS error | 0.77 m/s | 0.60 m/s |
| braking at 3 m/s² | direction change | 0.65 s | 0.65 s (noisy 0.60) |
| | RMS error | 0.63 m/s | 0.61 m/s |
| stationary and steady 1.5 m/s | RMS error | 0.073 m/s | 0.073 m/s |
| | worst p90 | 0.227 m/s | 0.229 m/s |
| | false maneuver flags | – | 0.06 % of cycles |
| two robots crossing 0.8 m apart, one camera | trials with an ID swap | 170 / 200 | 0 / 200 |
| two robots in opposite lanes 0.8 m apart | trials with an ID swap | 87 / 200 | 0 / 200 |

Limits:
- **Gentle braking barely improves.** At 3 m/s² the change in 0.6 s is about
  the size of the noise, so no estimator can see it much sooner.
- **Noise set too low.** With real noise 0.10 m and the configured value
  0.05 m, stationary RMS stays 0.149 m/s (same as before), phantom flags are
  0.15 %, and a reversal still settles in 0.38 s median (before 0.50 s).
- The ID-swap fix comes from the merge radius, not from the estimator.

## 2. Timing-aware crossing

### What changed

`navigation.crossing_mode` (default `"timed"`; `"swept"` keeps the old
behaviour). Code: `frc_perception/crossing.py`.

The old planner turned every moving robot into a row of circles along its
predicted path ("swept"), whatever the timing. It avoided places the robot
would be **at any time**, so it detoured around paths the robot had already
left, or into the path it was about to use.

The timed check compares positions **at the same instant**:

1. **Our motion.** Simulated along the exact path the follower is using,
   from the current speed, with `max_accel_mps2`, `max_decel_mps2`,
   `max_omega_radps`, a corner speed cap and, for the differential rover,
   stopping to turn in place at sharp corners.
2. **Each moving robot.** Its current estimate at constant velocity, plus an
   uncertainty radius that grows with time (`crossing_uncertainty_mps`,
   capped at `crossing_max_uncertainty_m`). A robot only counts as moving
   when its speed exceeds `crossing_min_robot_speed_mps` and
   `crossing_speed_sigmas` × its velocity uncertainty. Robots that are not
   moving stay ordinary planner obstacles.
3. **Margin.** At every 0.05 s step out to 4 s: distance − (our radius +
   their radius + `crossing_margin_m` + uncertainty).
4. **Options.**
   - continue
   - yield: speed cap 50 %, 25 % or 0 % of the current speed, for 0.5–3 s,
     then resume
   - detour: A* around where the robot will be, then checked in time
   - hold

   The braking limit applies to every option, so a yield the rover cannot
   brake into is reported as infeasible.
5. **Choice.**
   - Keep the current maneuver while its margin ≥ −`crossing_keep_slack_m`.
   - Leave a yield or hold only when continuing has a margin of at least
     `crossing_resume_margin_m`.
   - Otherwise take the feasible option that reaches the goal soonest,
     penalising stopped time and detours.
   - If nothing is feasible, take the option with the largest margin; hold
     wins ties.
   - Switch at once when the current maneuver becomes infeasible.

The planner uses only the tracks of the current cycle. Every option, its
margin, the chosen one and the reason are recorded in
`navigation.crossing` of each decision snapshot.

### Two scenarios that start identically

`python scripts/crossing_scenarios.py`. Synthetic map
`data/fields/crossing_synthetic.json` (8 × 5 m, no structures), differential
rover profile `rover_mono`, one 70° camera, detection noise 0.05 m.

- **Our rover** drives from (0.8, 2.2) to (7.2, 2.2).
- **The other robot** starts at (5.2, 4.6). From t = 0.5 s it drives at
  0.45 m/s in −y, across our lane.
  - *clears*: keeps going and parks at y = 0.45, out of the lane.
  - *brakes*: brakes at 2 m/s² at t = 5.61 s and stops at y ≈ 2.25, in the
    lane.

The two runs are identical, cycle for cycle, until the braking shows up in
the observations. The first different decision is at t = 5.96 s (cycle 299):

- **clears:** continue, "continuing clears robot #1 by 0.84 m".
- **brakes:** keeps yielding, "continuing would pass robot #1 at 0.45 m". It
  then routes around the now-stationary robot.

### Comparison with the existing (swept) planner

Seed 11:

| scenario | planner | min clearance | stopped (unnecessary) | route switches (new plans) | time to goal |
|---|---|---|---|---|---|
| clears | timed | 0.79 m | 1.16 s | 0 (0) | 14.02 s |
| clears | swept | **0.06 m** | 0 s | 0 (91) | 11.06 s |
| brakes | timed | 0.83 m | 0 s | 1 (4) | 15.32 s |
| brakes | swept | 0.50 m | 0 s | 0 (91) | 11.06 s |

Clearance is edge to edge (centre distance minus both radii). In *clears*,
the swept planner detoured below the lane, into the robot's future path,
came within 0.05 m, and replanned almost every cycle. The timed planner gives
up about 3 s of time to goal for that clearance (1 s before the out-of-view
guard was added; see below).

10 noise seeds per case (`--seeds 10`), min / median / max:

| scenario | planner | min clearance (m) | stopped (s) | time to goal (s) | reached |
|---|---|---|---|---|---|
| clears | timed | 0.68 / 0.77 / 0.86 | 1.10 / 1.16 / 3.94 | 13.70 / 13.94 / 14.20 | 10/10 |
| clears | swept | 0.05 / 0.54 / 0.65 | 0.00 / 4.04 / 4.92 | 10.94 / 14.94 / 16.48 | 10/10 |
| brakes | timed | 0.70 / 0.73 / 0.82 | 0.00 / 0.00 / 2.80 | 14.54 / 14.84 / 15.34 | 10/10 |
| brakes | swept | 0.28 / 0.49 / 0.62 | 0.00 / 2.64 / 5.70 | 10.94 / 14.24 / 16.96 | 10/10 |

These numbers were re-measured after the stress-suite fixes (see
`docs/STRESS_TESTS.md`). Before those fixes (`a5251f2`) the timed *clears*
row was 0.65 / 0.73 / 0.81 m, 0.00 / 0.00 / 2.80 s stopped, 11.78 / 12.00 /
12.22 s to goal.

- **The ~1.1 s stop now present in every *clears* seed** is the
  out-of-view guard: the crossing robot leaves the 70° camera view while still
  moving, so the rover stops and turns to look before driving past where it
  could be. That guard is what prevents the reversal contact in the stress
  suite (`three_futures:reverses`). It costs about 1.9 s of time to goal here.
- **The 2.80 s stops (seed 4 only, both scenarios).** At t = 2.52 s the
  noisy velocity estimate makes "continue" marginal and the rover yields. The two
  scenarios are identical until the robot brakes at t = 5.5 s, so this choice was
  made on the same evidence in both futures. In *brakes*, waiting was correct
  (0.00 s unnecessary). In *clears*, 2.40 s of the 3.94 s was unnecessary in
  hindsight; the evidence at the time could not have told the two futures apart.

### Known limits (simulation only)

- **Narrow camera.** A robot approaching from more than about 35° to the
  side is outside the single 70° camera's view. In an early version of this
  scenario, both planners drove into such a robot. Mitigations:
  - the rover profile keeps out-of-view robots for 6 s
    (`expire_timeout_robot_s`);
  - a robot whose predicted position is in view but unseen for 0.5 s is
    cleared (`clear_in_view_after_s`, within `view_clear_range_m`);
  - the stale-track growth is capped so it never covers our own position.

  None of this replaces seeing to the side.
- **Constant-velocity prediction.** A robot that turns sharply is caught by
  the next cycle's re-evaluation, not predicted.
- **Planning time.** Timed crossing planning was 0.6–4.8 ms per cycle on the
  x86_64 CI container (4 CPUs, Python 3.13). **Jetson timing is UNVERIFIED.**

## How to view the replays

```bash
python scripts/crossing_scenarios.py --open
```

This regenerates both scenarios and opens
`crossing_output/clears_timed/replay.html` and
`crossing_output/brakes_timed/replay.html` in the browser. The swept-planner
replays are in `crossing_output/*_swept/replay.html`.

In the white Drive view:
- **Measured position:** the ringed dot on a pole above the robot.
- **Predicted motion:** the dark dashed line with ticks every 0.5 s and
  "+1 s" / "+2 s" labels.
- **Our predicted positions:** the white-and-blue rings on the route, at the
  same instants.
- **Chosen action:** the status line, e.g. "Yielding · robot #1 crossing
  ahead".

"Decision details" lists every option with its margin. In the event selector,
"Crossing decisions" jumps between maneuver changes.

Screenshots from these replays:
- `images/crossing_clears_t5.98.png`: *clears* at t = 5.98 s, continuing.
- `images/crossing_brakes_t5.98_details.png`: *brakes* at the same moment,
  yielding, with the options table open.
- `images/crossing_brakes_reroute.png`: *brakes* rerouting around the
  stopped robot.
