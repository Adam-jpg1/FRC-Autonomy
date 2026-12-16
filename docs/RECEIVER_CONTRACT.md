# Receiver contract: what the roboRIO must do with the Jetson's commands

The Jetson **requests** and **publishes**; only the roboRIO **applies**. This
repository does not contain the robot project. This document plus
`frc_perception/receiver_sim.py` (an executable reference model, tested in
`tests/test_command_semantics.py`) define the receiver so it can be ported
to the separate WPILib project.

> Nothing on the Jetson side is a safety gate. If the receiver below is not
> implemented, the Jetson's commands must not reach motors.

## Topics (unchanged names; v2 additions are additive)

| Table | Direction | Keys | Meaning |
|---|---|---|---|
| `VirtualController` (v1, unchanged) | Jetson → RIO | `enabled`, `heartbeat`, `left_x`, `left_y`, `right_x`, `right_y`, triggers, buttons, `pov` | The **published** gamepad. |
| `VirtualControllerStatus` (new) | Jetson → RIO/dashboard | `cycle`, `semantic` (`drive`/`translation_inhibited`/`hard_stop`/`disabled`/`no_command`), `reason`, `requested_vx/vy/omega`, `published_left_x/left_y/right_x`, `cleared_axes`, `command_age_s`, `applied_known`, `receiver_gate`, and `applied_*` only when known | **Requested** vs **published**, plus the Jetson's view of **applied**. |
| `VirtualControllerFeedback` (new) | RIO → Jetson | `gate`, `source`, `applied_left_x`, `applied_left_y`, `applied_right_x`, `applied_heartbeat`, `rio_time` | What the RIO **actually applied** this loop. |
| `Perception` (v1 keys unchanged) | Jetson → RIO | `opponents_field_*`/`opponent_count` keep the v1 meaning (non-friendly robots). New: `robots_field_x/y`, `robot_obstacle_count`, `confirmed_opponent_count`, `teammate_count`, `unknown_robot_count`, `nav_hard_stop`, `nav_translation_inhibited`, `nav_stop_reason`, `nav_plan_id`, `drive_profile`, `decision_cycle` | |

Team 7447 Jetson-drive topics (`/Jetson/*`, all stamped with the heartbeat):
`/Jetson/Robots` keeps its `[x, y, r, ...]` layout. `/Jetson/RobotTracks`
(Phase 2E) adds a versioned per-robot message with id, velocity, age and
prediction uncertainty, used by the roboRIO's local collision veto. See
[COLLISION_INTERFACE.md](COLLISION_INTERFACE.md).

The Jetson marks a command as applied (`applied_known=true`) only while
`VirtualControllerFeedback/applied_heartbeat` echoes one of its own recent
heartbeats (within `max_command_age_s` worth of cycles). It never compares a
RIO timestamp with a Jetson timestamp.

## The gate, evaluated every robot loop (first match wins)

1. **`robot_disabled`**: robot disabled or e-stopped. Apply nothing.
2. **`driver_override`**: any driver stick axis beyond `override_threshold`
   (0.15). Apply the **driver's** axes, never the Jetson's.
3. **`mode_blocked`**: the robot mode is not one you allowed (for example
   only `autonomous` and a dedicated `teleop_assist` mode).
4. **`deadman_released`**: the driver's deadman button is not held.
5. **`jetson_disabled`**: `VirtualController/enabled` is false.
6. **`heartbeat_expired`**: `VirtualController/heartbeat` has not **changed**
   for `heartbeat_timeout_s` (0.15 s) **measured on the RIO clock**. Apply
   zero. The heartbeat value is compared with its own previous value, never
   with a time from another clock.
7. **`jetson`**: apply `left_x`, `left_y`, `right_x` through your normal
   teleop drive mapping.

Publish `VirtualControllerFeedback` every loop with what was applied.

Jetson-side semantics the receiver can rely on:

* `semantic=hard_stop`: the published axes are exactly 0.0 this cycle (no
  slew tail). Used for planner failure, no route, arrival, stale command.
* `semantic=translation_inhibited`: `left_x`/`left_y` are exactly 0.0 this
  cycle. `right_x` may carry a configured in-place search rotation. Used when
  the pose is invalid.
* The Jetson's own slew limit applies only to ordinary driving.

## Minimal Java integration example (WPILib 2026, NT4)

This is a sketch for the separate robot project. It has not been compiled or
run on a roboRIO from this repository. Port it, then test it with the robot
on blocks first.

```java
// VirtualControllerReceiver.java -- call update() from robotPeriodic().
import edu.wpi.first.networktables.*;
import edu.wpi.first.wpilibj.DriverStation;
import edu.wpi.first.wpilibj.Timer;
import edu.wpi.first.wpilibj.XboxController;

public class VirtualControllerReceiver {
  private static final double HEARTBEAT_TIMEOUT_S = 0.15;
  private static final double OVERRIDE = 0.15;

  private final XboxController driver;
  private final int deadmanButton;          // MUST INPUT: your deadman button
  private final BooleanSubscriber enabled;
  private final IntegerSubscriber heartbeat;
  private final DoubleSubscriber lx, ly, rx;
  private final StringPublisher gatePub, sourcePub;
  private final DoublePublisher alx, aly, arx, rioTime;
  private final IntegerPublisher aHeartbeat;
  private long lastHeartbeat = Long.MIN_VALUE;
  private double heartbeatChangedAt = -1e9;

  public double outLx, outLy, outRx;        // feed these to your drive mapping

  public VirtualControllerReceiver(XboxController driver, int deadmanButton) {
    this.driver = driver;
    this.deadmanButton = deadmanButton;
    NetworkTableInstance nt = NetworkTableInstance.getDefault();
    NetworkTable vc = nt.getTable("VirtualController");
    enabled = vc.getBooleanTopic("enabled").subscribe(false);
    heartbeat = vc.getIntegerTopic("heartbeat").subscribe(-1);
    lx = vc.getDoubleTopic("left_x").subscribe(0.0);
    ly = vc.getDoubleTopic("left_y").subscribe(0.0);
    rx = vc.getDoubleTopic("right_x").subscribe(0.0);
    NetworkTable fb = nt.getTable("VirtualControllerFeedback");
    gatePub = fb.getStringTopic("gate").publish();
    sourcePub = fb.getStringTopic("source").publish();
    alx = fb.getDoubleTopic("applied_left_x").publish();
    aly = fb.getDoubleTopic("applied_left_y").publish();
    arx = fb.getDoubleTopic("applied_right_x").publish();
    aHeartbeat = fb.getIntegerTopic("applied_heartbeat").publish();
    rioTime = fb.getDoubleTopic("rio_time").publish();
  }

  public void update(boolean assistModeAllowed) {
    double now = Timer.getFPGATimestamp();           // RIO clock only
    long hb = heartbeat.get();
    if (hb != lastHeartbeat) { lastHeartbeat = hb; heartbeatChangedAt = now; }

    double dLx = driver.getLeftX(), dLy = driver.getLeftY(), dRx = driver.getRightX();
    String gate, source = "none";
    outLx = outLy = outRx = 0.0;
    long appliedHb = -1;

    if (DriverStation.isDisabled() || DriverStation.isEStopped()) {
      gate = "robot_disabled";
    } else if (Math.abs(dLx) > OVERRIDE || Math.abs(dLy) > OVERRIDE || Math.abs(dRx) > OVERRIDE) {
      gate = "driver_override"; source = "driver";
      outLx = dLx; outLy = dLy; outRx = dRx;
    } else if (!assistModeAllowed) {
      gate = "mode_blocked";
    } else if (!driver.getRawButton(deadmanButton)) {
      gate = "deadman_released";
    } else if (!enabled.get()) {
      gate = "jetson_disabled";
    } else if (now - heartbeatChangedAt > HEARTBEAT_TIMEOUT_S) {
      gate = "heartbeat_expired";
    } else {
      gate = "jetson"; source = "jetson";
      outLx = lx.get(); outLy = ly.get(); outRx = rx.get();
      appliedHb = hb;
    }
    gatePub.set(gate); sourcePub.set(source);
    alx.set(outLx); aly.set(outLy); arx.set(outRx);
    aHeartbeat.set(appliedHb); rioTime.set(now);
  }
}
```

The `applied_*` values are what the receiver passed to the drive mapping.
They are not a measurement of wheel motion. To prove the rover physically
moved you need encoders or an external measurement, such as the taped-goal
trial in `docs/HARDWARE_BRINGUP.md`.

## Team 7447 endpoint assist

The team profile uses the fused CTRE pose and a held Java Autopilot command.
The independent VirtualController receiver in this document is disabled for
that profile. See [Team 7447 integration](TEAM_INTEGRATION_PROPOSAL.md) for
the NT types, 200 ms decision expiry, SpeedLimit and coherent publication rules.

### Phase 1 simulator execution extension

The physical receiver contract is unchanged. Patches 0012 and 0013 are opt-in experiments. The simulation launcher sets FRC_SIM_EXECUTION=rolling for persistent short alignment and FRC_SIM_ALIGN_RESET=1 for disabled gyro synchronization. Normal team binding stays unbound. The existing pose, validity, speed limit, robot triples and heartbeat must still share one NT timestamp. Speed limit is a ceiling on translation. Only the existing PathPlanner or short-align controller produces the actuation request.

The rolling receiver rejects an older timestamp, a changed sequence at the same timestamp, a repeated sequence with a newer timestamp, and a decision stamped at or before relinquishing control. Re-polling an identical sample within the ordinary freshness interval is allowed. A fresh sequence with an unchanged pose is a valid refresh. After interruption an advancing heartbeat and a newly stamped coherent packet are required. This is a local session freshness check, not an authenticated network epoch.

While the short-align child is active, a changed goal within 0.15 m and 15° of its setpoint and at most 0.75 m from the robot can update in place. Alignment dwell resets. Controller state persists. Other changes use the previous reconstruction path. Releasing assist still calls end, zeros the request and clears the speed limit. The new lifecycle code 8 means retarget, with no new start.

With --trace-execution, two read-only NT double-array topics correlate observations. Field coordinates are blue-origin SI with positive CCW yaw. The harness polls at about 20 ms with 64-entry queues. Use only within one recorded session and join on heartbeat. The diagnostic arrays are never input to actuation.

* /Sim/DecisionStages contains heartbeat, payload creation, bridge dequeue (zero if direct), post-NT-set time, requested vx, vy, omega, field-relative flag, cycle time and time immediately before the output call. Time values are local monotonic seconds on the desktop. A controlled stimulus bypasses perception and has no such stage packet.
* /SmartDashboard/JetsonDrive/Reference contains heartbeat, publication timestamp, validation timestamp, request construction timestamp, child start count, alignment flag, accepted goal x/y/yaw, requested field vx/vy/omega, applied translation scale, collision veto flag, measured field vx/vy/omega, CTRE sample time, then four module groups of target speed/angle and measured speed/angle. The three NT times are microseconds in the Java server clock. CTRE time is a separate domain. The measured state is sampled before submitting the request. It cannot demonstrate an instantaneous response. Late telemetry is possible.

See [Phase 1 measurements](EXECUTION_PHASE1.md) for what these observations can establish.

### Bounded holonomic motion reference (patch 0015, opt-in)

`Constants.Jetson.ENABLE_MOTION_REFERENCE` defaults to `false`; in simulation
`FRC_SIM_EXECUTION=motion` enables it. Nothing else in the team code changes.
When enabled, the held Jetson-drive command no longer constructs Autopilot or
PathPlanner children. It tracks a short, expiring reference instead.

`/Jetson/MotionReference` is a `double[13]`, published with the **same NT
timestamp** as `/Jetson/Heartbeat` (heartbeat last), blue-origin field frame,
SI units:

| Index | Field | Rule enforced by Java (`MotionReference.rejection`) |
|---|---|---|
| 0 | version | must be 1 |
| 1 | sequence | must equal the heartbeat value |
| 2 | frame | 0 = blue-origin field (only value accepted) |
| 3, 4 | vx, vy (m/s) | finite; speed ≤ packet max and ≤ 3.5 m/s (+5%) |
| 5 | omega (rad/s) | finite; ≤ 540°/s |
| 6, 7, 8 | x, y, theta | pose the decision was made from; on the field |
| 9 | horizon (s) | 0 < horizon ≤ 0.2 s (the heartbeat expiry) |
| 10, 11 | max speed, max accel | positive, finite |
| 12 | flags | bit 0 = translation inhibited (rotation only) |

Each robot loop, the accepted reference is the constant-velocity segment
`p(t) = (x, y) + (vx, vy)·age`, `θ(t) = theta + omega·age`, where `age` is NT
server time since the packet stamp. Java commands
`v = v_ref + clamp(Kp·(p(t) − p_measured), 0.5 m/s)` and
`ω = ω_ref + Kθ·(θ(t) − θ_measured)`, limited locally to 3.5 m/s, 4.5 m/s²,
540°/s and 720°/s² (Autopilot.DEFAULT_CONSTRAINTS), then applies the existing
`jetsonTranslationScale` (speed limit and collision veto) and sends
`SwerveRequest.FieldCentric` with blue-alliance perspective.

Stopping rules, each effective on the same robot loop:

* no accepted reference, `age < 0` or `age > horizon` → zero chassis request;
* any gate in `usable()` fails (coherence, heartbeat advance, 200 ms expiry,
  goal validity, packet rejection, out-of-order or pre-release stamp) → the
  `whileTrue` binding cancels the command, `end()` zeroes the request;
* releasing the button or leaving teleop-enabled cancels the command the
  same way; the driver's default command resumes on the next loop.

`Kp = 2.0`, `Kθ = 4.0` and the 0.5 m/s correction bound were chosen in
simulation and are not validated on hardware.

