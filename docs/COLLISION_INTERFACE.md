# Collision interface: Jetson robot tracks and the roboRIO veto

Phase 2E. Applies to the simulation integration (team patch 0017). On the
real robot Jetson drive stays off (`ENABLE_JETSON_DRIVE = false`), so none
of this runs on hardware until the team turns it on.

## Topics

Both are published every perception cycle with the same NT timestamp as
`/Jetson/Heartbeat`. The receiver uses a packet only if its timestamp equals
the heartbeat it accepted.

| Topic | Type | Status |
|---|---|---|
| `/Jetson/Robots` | `double[]` `[x0, y0, r0, x1, ...]` | Legacy, unchanged. Still published. |
| `/Jetson/RobotTracks` | `double[]`, versioned (below) | New. Used for the local veto when present and valid. |

Python: `JetsonOutputConfig.publish_robot_tracks` (default on) and
`topic_robot_tracks`. Java: `Constants.Jetson.USE_ROBOT_TRACKS` (default on)
and `ROBOT_TRACKS_TOPIC`. In simulation `FRC_SIM_OBSTACLES=legacy` selects
the old veto for A/B runs.

## `/Jetson/RobotTracks` layout (version 1)

```
[0] version = 1   [1] stride = 9   [2] count
then `count` rows of:
  id        Jetson track id (stable across cycles while the track lives)
  x, y      field-frame centre, blue origin, metres, at the LAST observation
  vx, vy    field-frame velocity, m/s; 0 when the velocity flag is clear
  radius    physical occupancy radius around the centre, m (> 0)
  age_s     seconds from the last observation to this publication (Jetson clock)
  sigma_m   prediction uncertainty radius at age_s, m (NOT the robot size)
  flags     bit 0 = velocity valid, bit 1 = partial (box clipped by the image edge)
```

The receiver rejects a packet (and falls back to `/Jetson/Robots`) when:
the length is wrong, any value is non-finite, the version or stride differs,
a radius is ≤ 0, an age or sigma is negative, or flags has an undefined bit.
Rejection reasons appear in simulation as `JetsonDrive/TracksRejected`.

Ages never cross clock domains: `age_s` is a Jetson duration, and the
receiver adds its own duration since the heartbeat stamp
(`NetworkTablesJNI.now()` minus the packet timestamp).

`sigma_m` comes from `frc_perception/prediction.py`:
`r(t) = k·sqrt(σp² + (σv·t)²) + ½·a·t²`. Its constants are in
`PredictionConfig` and were calibrated in simulation only.

## Which robots are included

All confirmed robot tracks, of every alliance (`WorldModel.collision_robots`).
That includes robots no longer in view until their track expires.

- **Moving robots** expire `expire_timeout_robot_s` (4 s) after the last
  sighting.
- **Parked robots** (confirmed, with a valid velocity of at most
  `view_clear_moving_mps`) are held for up to `hold_parked_robot_s` (30 s).
  They are deleted earlier as soon as a camera views their spot and does
  not see them (`clear_in_view_after_s`).

Why parked robots are held: in the parked-blocker benchmark, a 4 s expiry
during a search turn made the planner forget a parked robot, and the rover
drove into it at 1.7 m/s.

## The roboRIO veto (`RobotTracks.blocked`)

For each requested field-frame translation direction `u` and speed `s`
(the larger of the request and the measured speed), the veto compares two
of our futures:

- **go:** keep moving for `OBSTACLE_REACTION_S` (0.2 s), then brake at
  `OBSTACLE_BRAKE_MPS2` (2 m/s²);
- **stop:** brake at the same rate starting now.

Each robot is predicted forward at constant velocity from its last
observation. Its total age is capped at `OBSTACLE_MAX_PREDICTION_S`, and its
radius grows by the published sigma plus `½·OBSTACLE_ACCEL_MPS2·t²`.

`OBSTACLE_ACCEL_MPS2` (unmodelled acceleration of the other robot) is 0.3
m/s². The value comes from the 10-seed crowd study (accel 0, 0.3 and 1.0 m/s²;
results in `docs/PHASE2_REPORT.md`): 0.3 had the fewest contacts that we
started. It is a simulation-tuned placeholder. In simulation only, the
environment variable `FRC_SIM_OBSTACLE_ACCEL` overrides it for parameter
studies; it has no effect on a real robot.

Contact means the distance between centres is at most our circle
(`OWN_RADIUS_M + OBSTACLE_MARGIN_M`) plus the robot radius plus the
uncertainty. The veto stops translation when:

1. "go" makes contact earlier than "stop" (or "stop" avoids contact
   altogether); or
2. we already overlap (contact at t = 0 either way) and "go" closes the
   distance faster than "stop". This keeps backing or sliding away allowed.

Effect compared with the legacy veto (`blockedDirection`, stationary
robots only, along-path test):

| Situation | Legacy | Tracks |
|---|---|---|
| Parked robot ahead within reach | veto | veto |
| Moving sideways or away from a parked robot | allowed | allowed |
| Robot crossing into our path, not yet in it | allowed | **veto** |
| Robot in our lane now but leaving fast | veto | **allowed** |
| Robot driving into us from behind | allowed | allowed (braking would not help; the Jetson planner must move us) |
| Oncoming robot beyond our stopping reach | allowed | **veto** if it closes into reach |

Unit tests: `RobotTracksTest` (Java) and `tests/test_robot_tracks_message.py`
(Python).

## Assumptions that need hardware

- **Braking:** 2 m/s² braking and a 0.2 s reaction are conservative
  placeholders. Simulation achieves more (see `docs/PHASE1_REPORT.md`, the
  acceleration characterization). Do not raise them until stopping distance
  is measured on carpet.
- **Own footprint:** modeled as a circle around the 0.84 × 0.86 m frame.
  This is pessimistic sideways. An oriented box is future work.
- **Prediction constants:** calibrated against simulated robots only,
  including `OBSTACLE_ACCEL_MPS2` = 0.3.
- **Detection range and field of view:** they set how early a robot appears
  at all, and must be measured with the real camera.
