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
