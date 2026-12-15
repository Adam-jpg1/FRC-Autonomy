"""Scripted local execution stimuli, using the team's regular validated receiver.

Two families:
* the original endpoint cases (``CASES``), which publish a slow moving goal;
* time-parameterized trajectories (``traj:<name>``, see trajectory_fixtures),
  which emulate the Jetson follower (feedforward + correction toward r(t))
  and publish the same intent to every execution arm: a goal 0.5 s ahead on
  r(t) with the follower speed as the cap (what the endpoint interface can
  carry), plus the bounded motion reference when FRC_SIM_EXECUTION=motion.
  Tracking is scored against r(t), so every arm is judged on the same intent.
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import trajectory_fixtures  # noqa: E402

#: Goal lookahead on r(t) for the endpoint interface (seconds of reference time).
TRAJ_GOAL_LOOKAHEAD_S = 0.5

CASES = (
    "forward",
    "reverse",
    "left",
    "right",
    "diagonal",
    "yaw90",
    "yaw180",
    "rolling",
    "heading",
    "position",
    "moving",
    "curve",
    "invalid",
    "resume",
    "reverse_step",
    "lateral",
    "adjacent",
    "hold_heading",
) + tuple("traj:" + name for name in trajectory_fixtures.CASES)


def reference(case, t):
    """Blue-origin meters, radians. t is elapsed physics time from hold."""
    q = min(t / 2, 1.0)
    x, y, h = 8.0, 4.0, 0.0
    if case in ("rolling", "heading", "position", "moving", "invalid", "resume"):
        x += 0.45 if case == "heading" else 0.24 + 0.24 * min(t, 3)
        if case != "position":
            h = q * math.pi / 2
        if case == "moving":
            y += 0.2 * math.sin(2 * t)
    elif case in ("curve", "lateral", "adjacent"):
        x += 0.35 * min(t, 3)
        y += 0.25 * math.sin(t * 2) if case == "curve" else (0.4 if t >= 1 else 0)
        if case == "adjacent" and t >= 2:
            x = 8.7 - 0.35 * (t - 2)
    elif case in ("left", "right"):
        y += 1 if case == "left" else -1
    else:
        x += -1 if case == "reverse" or (case == "reverse_step" and t > 1) else 1
        y += 0.6 if case in ("diagonal", "hold_heading") else 0
        if case in ("yaw90", "yaw180"):
            h = math.pi if case == "yaw180" else math.pi / 2
    valid = not ((case == "invalid" and t >= 1) or (case == "resume" and 1 <= t < 1.5))
    return [x, y, h], valid


def endpoint_follower(case, t, measured, kp=2.0, k_theta=3.0, max_speed=1.5,
                      max_omega=math.radians(540), dt=0.02):
    """Motion-arm intent for an endpoint case: the goal's own rate plus a
    proportional correction toward it, capped at the endpoint arm's 1.5 m/s."""
    (x, y, h), _ = reference(case, t)
    (x1, y1, h1), _ = reference(case, t + dt)
    mx, my, mh = measured
    vx = (x1 - x) / dt + kp * (x - mx)
    vy = (y1 - y) / dt + kp * (y - my)
    speed = math.hypot(vx, vy)
    if speed > max_speed:
        vx, vy = vx * max_speed / speed, vy * max_speed / speed
    dh = math.atan2(math.sin(h1 - h), math.cos(h1 - h)) / dt
    eh = math.atan2(math.sin(h - mh), math.cos(h - mh))
    return vx, vy, max(-max_omega, min(max_omega, dh + k_theta * eh))


def main(case):
    import ntcore

    from frc_perception.config import JetsonOutputConfig, NetworkTablesConfig
    from frc_perception.goal_output import motion_reference_packet
    from frc_perception.nt_io import NetworkTablesIO
    from frc_perception.nt_structs import decode_pose2d
    from frc_perception.types import DesiredMotion, Pose2d

    token = os.environ["FRC_SIM_SESSION"]
    if not token or case not in CASES:
        raise ValueError("local simulation session required")
    nt = ntcore.NetworkTableInstance.create()
    nt.setServer("127.0.0.1", 5810)
    nt.startClient4("controlled-endpoints")
    sim = nt.getTable("Sim")
    session = sim.getStringTopic("Session").subscribe("")
    fast = ntcore.PubSubOptions(periodic=0.01)
    ticks = sim.getIntegerTopic("PhysicsTicks").subscribe(0, fast)
    held = sim.getBooleanTopic("HoldJetsonDrive").subscribe(False, fast)
    pose = nt.getRawTopic("/DriveState/Pose").subscribe("struct:Pose2d", b"", fast)
    io = NetworkTablesIO(NetworkTablesConfig())
    io._instance = nt
    cfg = JetsonOutputConfig()
    traj = case[5:] if case.startswith("traj:") else None
    cfg.motion_reference = os.environ.get("FRC_SIM_EXECUTION") == "motion"
    log_path = os.environ.get("FRC_SIM_FIXTURE_LOG")
    log = open(log_path, "w") if log_path else None
    origin = None
    beat = 0
    while True:
        time.sleep(0.02)
        if session.get() != token or not nt.isConnected():
            if beat:
                return
            continue
        sample = ticks.getAtomic()
        if held.get() and origin is None:
            origin = sample.value
        t = 0.004 * (sample.value - origin) if origin is not None else 0.0
        fresh = held.get() and all(
            0 <= ntcore._now() - stamp < 100000
            for stamp in (sample.time, pose.getLastChange())
        )
        beat += 1
        if traj is None:
            goal, valid = reference(case, t)
            valid &= fresh
            payload = dict(goal=goal, goal_valid=valid, speed_limit_mps=1.5 if valid else 0.0,
                           goal_reason=case, heartbeat=beat, robots=[])
            if cfg.motion_reference:
                raw = pose.get()
                measured = decode_pose2d(raw) if len(raw) == 24 else tuple(goal)
                vx, vy, w = endpoint_follower(case, t, measured)
                payload["motion"] = motion_reference_packet(
                    DesiredMotion(vx_mps=vx, vy_mps=vy, omega_radps=w, field_relative=True),
                    Pose2d(*measured), beat, valid, cfg, max_speed=1.5, max_accel=4.5)
            if log and origin is not None:
                log.write(json.dumps(dict(beat=beat, tick=sample.value, origin=origin, t=t,
                                          goal=goal, valid=valid)) + "\n")
        else:
            raw = pose.get()
            measured = decode_pose2d(raw) if len(raw) == 24 else trajectory_fixtures.START
            valid = fresh and origin is not None
            vx, vy, w = trajectory_fixtures.follower(traj, t, measured)
            goal = list(trajectory_fixtures.pose(traj, t + TRAJ_GOAL_LOOKAHEAD_S))
            payload = dict(goal=goal, goal_valid=valid,
                           speed_limit_mps=math.hypot(vx, vy) if valid else 0.0,
                           goal_reason=case, heartbeat=beat, robots=[])
            if cfg.motion_reference:
                payload["motion"] = motion_reference_packet(
                    DesiredMotion(vx_mps=vx, vy_mps=vy, omega_radps=w, field_relative=True),
                    Pose2d(*measured), beat, valid, cfg, max_speed=3.5, max_accel=4.5)
                payload["speed_limit_mps"] = 3.5 if valid else 0.0
            if log and origin is not None:
                log.write(json.dumps(dict(beat=beat, tick=sample.value, origin=origin, t=t,
                                          measured=measured, intent=[vx, vy, w], goal=goal,
                                          valid=valid)) + "\n")
        io.publish_jetson_outputs(payload, cfg)
        io.flush()


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
