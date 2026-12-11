# Behaviour changes since baseline `fe26bf4`, and compatibility

## Unchanged (existing clients keep working)

- **Table and topic names:** `Perception`, `VirtualController`, every v1 key
  and its type.
- `opponents_field_x/y` and `opponent_count` keep their v1 meaning: every
  robot **not** positively identified as a teammate. Unknown-alliance robots
  are included.
- The default profile `frc_dual_color` keeps the original two colour cameras
  and the legacy 3-class weights (`fuel`, `bumper_blue`, `bumper_red`).
- `rotate_while_searching` still works, as a deprecated alias for
  `search_rotate_while_moving` (see below).

## Added (additive keys)

Table `Perception`:

| key | meaning |
|---|---|
| `robots_field_x/y`, `robot_obstacle_count` | **every** tracked robot: teammates, opponents, unknown. This is what collision avoidance uses |
| `confirmed_opponent_count` | robots whose alliance votes confirm "opponent" (strategy only) |
| `teammate_count`, `unknown_robot_count` | the rest of the breakdown |
| `nav_hard_stop`, `nav_translation_inhibited`, `nav_stop_reason` | explicit stop semantics (`pose_invalid`, `no_route`, `arrived`, `imminent_collision`, `hold`, …) |
| `nav_plan_id`, `drive_profile`, `decision_cycle` | which plan, which drive model, which cycle (matches the decision log) |

Other tables: `VirtualControllerStatus` (requested / published / applied),
`VirtualControllerFeedback` (written by the **receiver**, see
`RECEIVER_CONTRACT.md`), and `Perception/viz` (display, see
`VISUALIZATION.md`).

## Changed on purpose

1. **The final command on a stop.** A hard stop or translation inhibit (pose
   invalid, no route, arrived, hold, controller disabled, stale command)
   publishes exactly 0 on the affected axes **in the same cycle** and clears
   their slew history. Before, a controller at `left_y=-0.85` still published
   `-0.79` on the first invalid-pose cycle. Ordinary driving keeps the slew
   limits. While translation is inhibited, only the configured in-place
   search rotation can pass.
2. **Teammates are obstacles.** Navigation avoids every robot. The old
   harness scenario `red_alliance_red_bumper_is_friendly` asserted that a
   teammate was ignored. It is now `red_alliance_red_bumper_is_teammate_obstacle`:
   the teammate is still counted as a teammate (not an opponent), but it is
   tracked and avoided.
3. **Mono cameras never vote on alliance.** Bumper classes from a mono camera
   become `robot` with unknown alliance before tracking. A colour flicker or
   two cameras disagreeing no longer splits a track. Alliance is a vote
   attached to a kind-based track.
4. **Planner navigation is the default** (`navigation.mode = "planner"`):
   grid A* on the field geometry, with obstacles inflated by footprint plus
   margin, then pure pursuit. `navigation.mode = "reactive"` restores the old
   local-push navigator. With the old navigator, robot at (3,4), fuel at
   (8,4), robot at (6.4,4) gave "pocket blocked" and still `(+2, 0) m/s`.
   With the planner: route `(3,4)→(6.15,5.05)→(7.05,5.05)→(8,4)` with 0.60 m
   clearance, or an explicit `no_route` stop.
5. **Search rotation settings are explicit.**
   `search_rotate_while_moving` (rotate while driving to the search point)
   and `search_rotate_when_stationary` (spin in place when there is nowhere
   to go) are independent; `search_rotation(cfg)` resolves both. The old
   `rotate_while_searching` only ever controlled the moving case; when set it
   overrides `search_rotate_while_moving` and preflight warns that it is
   deprecated.
6. **Timestamps.** Each frame carries `(camera epoch, seq, measurement
   time)`. Objects are projected with the pose **at exposure time** from a
   bounded pose history. Repeated tag frames are ignored, delayed updates
   cannot rewind a track, and roboRIO time is aligned through an estimated
   offset that resets when the clock jumps.
7. **Field layout download** is pinned and verified (see `FIELD_DATA.md`).
8. **Preflight** ignores disabled cameras and reports the negotiated camera
   format. An explicit `0.0` mount angle counts as measured.
9. **Autonomous motion needs verified field geometry.** The planner is the
   default, but the *final* command (planner or reactive navigator) is
   forced to zero with stop reason `no_field_geometry` or
   `geometry_unverified` unless the map is verified, or the profile sets
   `navigation.allow_unverified_geometry` (simulation, demo, goal-trial
   `--sim`). The competition file contains only the perimeter, so
   `frc_dual_color` no longer drives autonomously through unmapped hubs.
   Perception, logging and the viewers still run.
10. **Decision records are `frc-decision/2`.** Invalid poses have null
    coordinates plus `last_trusted`; the follower's path, the receiver
    acknowledgement state, measured motion and map authorization are
    recorded. `load_run` and the viewer accept `/1` and `/2`.
11. **Terrain zones.** A bump/ramp is impassable unless its kind has a
    measured crossing speed; with one, speed is limited before the front
    reaches it and until the rear clears it.
12. **Route hysteresis.** A periodic replan to the same target keeps the
    current (still collision-free) path unless the new one is at least
    `route_switch_margin_m` shorter, and never within
    `route_commit_after_obstruction_s` of an obstruction replan. This stops
    flip-flopping between two routes around a slowly crossing robot.
13. **Robots out of view stay obstacles until their track expires.**
    The planner now uses `WorldModel.collision_robots()` (confirmed, not
    expired). Before, it used the reporting list, which hides tracks whose
    confidence decayed, so a robot that left the camera's view stopped being
    avoided about a second early.
14. **Live bridge** replays its recent history to a (re)connecting browser.

## Tracker response and timing-aware crossing

Details and measurements: `CROSSING.md`.

- **Velocity estimate** (`world_model.velocity_estimator`, default
  `"adaptive"`): line / knee / constant-acceleration model selection. After a
  +2 → −2 m/s reversal, the estimate at +0.20 s is −2.00 m/s (was +0.90).
  Stationary and steady estimates are unchanged. `"window"` restores the old
  fit.
- **Same-camera robot merge radius** 0.65 m (was 0.9 m) stops ID swaps when
  two robots pass close together. Cross-camera merging is unchanged.
- **New Track fields** `velocity_span_s`, `maneuver`, `velocity_sigma`
  (additive).
- **Timed crossing** (`navigation.crossing_mode`, default `"timed"`): moving
  robots are compared with our own motion at the same instant. The rover
  chooses between continue, yield (speed cap), detour and hold, with
  hysteresis. `"swept"` restores the previous swept-obstacle behaviour.
  Decision snapshots gain `navigation.crossing` and `crossing_mode`; obstacle
  kind `"moving"` marks the near-term circles used for the safety check.
- **Seen-empty clearing:** a robot track whose predicted position is inside
  an object camera's view but undetected for 0.5 s is dropped.
- **Rover robot memory:** the `rover_mono` profile keeps out-of-view robot
  tracks for 6 s. A stale track's growth is capped so it never covers our own
  position.


## Stress-suite fixes (after `a5251f2`)

Found with `python -m tools.stress.suite` (see `STRESS_TESTS.md`). Each one
has a focused test that failed before the fix; the a5251f2 replays are listed
in `benchmarks/failing_replays.json`.

1. **Slow terrain is costed by travel time.** A cell where the footprint
   touches a passable terrain zone costs `max_speed / measured limit` times
   its length, so A* (and the route-switch hysteresis) compare routes by
   time at cruise speed. Before, a bump with a 0.2 m/s limit looked as cheap
   as flat floor and was always taken. With no measured limit a bump is
   still impassable. (`tests/test_terrain.py`)
2. **Unseen-robot guard** (`navigation.unseen_guard*`, on by default). A
   robot seen *moving* within 1 s before it left the camera's view may be
   anywhere within `min(unseen_robot_speed_mps × time unseen, 1.2 m)` of its
   last position for up to 3 s. If the next second of route would bring
   our footprint into that area (or, already inside it, not clearly away),
   translation stops with `stop_reason = "unseen_robot"` and the rover
   turns in place toward the last known position until it sees the robot
   again, finds it gone, or the 3 s window ends. Uses only what the tracker
   reported. A robot last seen parked is not guarded (it keeps the planner's
   ordinary staleness growth): guarding it made the rover look back at it
   forever. `unseen_robot_speed_mps` is an assumption about other robots.
3. **No-route wait looks at the remembered blocker.** Stopped with
   `no_route`, the rover turns in place toward the remembered robot it has
   not seen for longest (within 5 m), so the world model's in-view clearing
   can confirm or drop it. Before, it could face away from a gap that had
   already opened until the stale track expired.
4. **Escaping when pinned.** When a robot is parked against our footprint
   (judged against where robots are, never predicted copies): the A* escape
   step compares with the clearance we actually have, the escape leg only
   has to keep that clearance (the rest of the path still meets the normal
   floor), a differential rover aligns with the escape leg before moving,
   and the stopping check allows a 1 cm transient only if the stop point is
   further away. Before, the rover replanned every cycle and never moved.

Display: the inspector shows the guard's reason in the status line; the
stress replays add event jumps and the pinned-prediction comparison.

## Lost-robot response and honest benchmarking (after `5d1924c`)

**Behaviour (rover and competition robot).**
* `navigation.unseen_guard_policy` (new, default `"risk"`). In 5d1924c every
  robot that left the camera's view near our route made the rover stop and
  turn to look (`"stop_look"`, still selectable). The risk policy compares the
  lost robot's plausible area with OUR stopping envelope at the same instant:
  - plausible area at time τ after it was last seen: a disc centred on its last
    estimate moved by its last velocity, radius = robot radius +
    min(½·a·τ², (v_max + |v_last|)·τ, max_reach);
  - our stopping envelope: the current route at a candidate speed held for
    `unseen_guard_latency_s` + one cycle, then braking at `max_decel_mps2`;
  - options, fastest first: continue, slow while progressing (largest cap that
    keeps `unseen_guard_margin_m`), look while moving (holonomic only), a
    clear detour around the area, else stop and turn to look;
  - if the area can reach us even if we brake now, stopping is no protection:
    the rover keeps the fastest speed whose envelope is never closer to the
    area than braking would be at the same instant. If we are already inside
    the area, only motion that never closes on it is allowed.
  It is re-evaluated every cycle (same-cycle response to an imminent conflict)
  and uses only tracker output plus stated assumptions; never ground truth.
* New assumptions (all unverified, `docs/HARDWARE_BRINGUP.md` rows 28–30):
  `unseen_robot_accel_mps2` 3.0, `unseen_guard_latency_s` 0.10,
  `unseen_guard_margin_m` 0.10, `unseen_guard_speed_fractions`.
* Decision records gain `navigation.stopping` (our stopping envelope and its
  basis) and, for the risk policy, `unseen_guard.options / regions /
  envelope / action`. Additive keys only.
* Fixed while developing (never committed): an edit had swallowed the
  `vx is None` check, so an obstacle inside the stopping distance did not
  hard-stop. Regression test:
  `test_obstacle_inside_stopping_distance_still_hard_stops_with_the_risk_guard`.

**Benchmark (tools/stress).**
* Decisions now run on frozen clocks: the A* search and the navigator's
  per-cycle budget stop on their expansion budget, not on wall-clock time. 24
  simulations on 4 CPUs previously changed routes (wait:slow_leader at 5d1924c
  flipped between a contact and 0.48 m clearance). `navigator.plan()` time is
  measured by the engine and reported as this container's timing.
* Every physical contact fails a run, including a robot driving into our
  stopped rover and robots the camera never saw. The scorecard reports three
  independent results: physical outcome (contacts, minimum signed clearance and
  its time), observability (never seen / seen then lost / in view) and planner
  response (drove into it / struck while moving / struck while stopped). Runs
  within 0.02 m of contact are re-run with 10 physics sub-steps; both results
  are shown.
* Restart delay is split into visibility, track memory, planner, actuation and
  motion, and every stop of ≥ 1 s gets a "Why are we still stopped?" moment.
* Blind-side cases: `lost_never_reacquired`, `reacquired` (genuine re-entry),
  `never_seen_passes`, `side_entry`, and the labelled CONTROL
  `side_unavoidable`. The original `reenter` manifest and the original
  occlusion geometry (`occlusion_v1:…`) are kept, unchanged, as preserved
  failing replays (`benchmarks/failing_replays.json`).

## Shove recovery, lost robots, traffic while turning (after `0993e0c`)

**Localization** (`docs/SHOVE_RECOVERY.md`).
* New recovery state machine in `PoseEstimator`: tracking → suspect →
  recovering → accepted / ambiguous. While recovering, the pose is INVALID
  and the final command is zero on every axis (`localization_recovery`).
  Evidence is fresh, distinct, timestamped tag frames compared at their
  capture times; each frame counts once. One known tag needs 4 frames;
  independent tags corroborate with 2.
* On acceptance, the odometry-to-field correction is replaced. The estimator
  is its only owner, so later roboRIO odometry does not snap the pose back.
  Then the pose epoch increments, tracks observed under the wrong pose are
  re-projected (older samples dropped), and the route is invalidated and
  replanned.
* Additive telemetry: `pose.recovery` (state, reason, first evidence,
  evidence frames and tags, resets, last reset), `pose.pose_epoch`, and
  `TagObservation.frame_key`.
* `recovery_enabled = False` restores the 0993e0c gate, which rejects a
  correct tag fix after a shove of more than 2 m. Four old localization tests
  are pinned to that setting.

**Lost robots.**
* A robot seen too briefly for a velocity ("unknown") is guarded: it may
  already be moving at up to `unseen_robot_speed_mps`.
* A robot last seen PARKED is guarded as starting from rest
  (`unseen_guard_parked`). One look that finds it still parked releases it
  for `unseen_guard_parked_recheck_s` (6 s). This is matched by PLACE, so a
  re-detection under a new track id does not restart the look loop. The
  place is remembered however the look ends: re-detected, faced for 0.5 s
  with no detection, or aged out. Before that fix, dropped detections caused
  nine looks and a timeout (`degraded:all` seed 302, preserved in
  `benchmarks/failing_replays.json`).
  **Changed requirement:** `test_a_robot_last_seen_parked_does_not_trigger_repeated_looks`
  now allows one look and forbids repeats. Previously, parked robots were
  ignored, and `parked_lost:toward` hit a robot that drove into our lane
  while out of view.
* The in-place search spin turns toward the robot being looked for. Before,
  a fixed direction undid the look (crowded_fuel:geom seed 101).

**Traffic while turning or holding** (`hold_guard`). When our motion is a
hold, a turn in place or a slow move (≤ `hold_guard_apply_below_mps`), the
guard predicts robot traffic for `hold_guard_horizon_s`. It compares
"as commanded" with short escape moves (differential: forward or reverse
after the smallest turn; small heading errors are corrected while driving)
and picks one only if it gains ≥ `hold_guard_min_gain_m`. It escapes at full
speed when holding would end in contact, and keeps the chosen escape while it
remains the best (`hold_guard_commit_s`). A re-detected robot keeps its last
confident velocity for 1.5 s. Safety inhibits (pose invalid, recovery,
geometry, disabled, stale) are never overridden.

**World model.**
* "Seen empty" no longer clears a robot behind a mapped structure or another
  robot (line of sight from the navigator).
* "Seen empty" no longer clears a MOVING robot once it has been unseen longer
  than the prediction horizon: its predicted point stops at the cap while it
  keeps driving. This was deleting a robot driving at us just outside the
  view (turn_traffic:approach seed 2).

**Reachable viewpoint** (`viewpoint_search`). When the only thing blocking
every route is a robot track we can no longer see, the rover compares waiting
for that track to expire with driving to a reachable spot from which a camera
can observe the disputed position: within `viewpoint_range_m`, inside the
field of view, line of sight clear. The track lifetime is unchanged. Records:
`navigation.viewpoint` (options, times, chosen).

**Benchmark.**
* New families:
  * `shove:*` (8 cases)
  * `parked_lost:{stays,toward,away}`, paired futures with identical openings
  * `turn_traffic:{finish_turn,approach,unavoidable}`, including two controls
* The unavoidable control passes only when the time from first visibility to
  contact is shorter than the fastest possible escape.
* The trap metrics report the restart delay from the physical opening and,
  separately, from the first cycle at which the tracks the rover held allowed
  a route.
* New CLI: `--timing` (a separate real-clock planning pass). Final seeds are
  now 301–303; 201–203 were used in the 0993e0c round.
* `tools/inspector/browser_check.js` samples the route ribbon more densely,
  because the "same instant" rings sit on it.
