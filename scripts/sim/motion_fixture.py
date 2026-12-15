"""Scripted local endpoint stimuli, using the team's regular validated receiver."""

import math
import os
import time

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
)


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


def main(case):
    import ntcore

    from frc_perception.config import JetsonOutputConfig, NetworkTablesConfig
    from frc_perception.nt_io import NetworkTablesIO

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
        goal, valid = reference(case, t)
        valid &= held.get() and all(
            0 <= ntcore._now() - stamp < 100000
            for stamp in (sample.time, pose.getLastChange())
        )
        beat += 1
        io.publish_jetson_outputs(
            dict(
                goal=goal,
                goal_valid=valid,
                speed_limit_mps=1.5 if valid else 0.0,
                goal_reason=case,
                heartbeat=beat,
                robots=[],
            ),
            cfg,
        )
        io.flush()


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
