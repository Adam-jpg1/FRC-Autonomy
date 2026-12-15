"""Phase 1: the Jetson's holonomic intent survives transmission as a bounded motion reference.

The endpoint channel (Jetson/Goal + SpeedLimit) carries a pose and a scalar
speed only.  The motion reference carries the follower's field vx, vy, omega,
the reference pose at the decision stamp and the limits Java must enforce, on
one double array published with the heartbeat's timestamp.
"""

import math

import pytest

from frc_perception.config import JetsonOutputConfig
from frc_perception.types import Pose2d
from frc_perception.goal_output import MOTION_REFERENCE_LENGTH, motion_reference_packet
from frc_perception.nt_io import jetson_output_topics, jetson_outputs_message
from frc_perception.types import DesiredMotion


def _packet(motion, pose=Pose2d(8.0, 4.0, 0.3), valid=True, beat=42, **kw):
    cfg = JetsonOutputConfig(**kw)
    return motion_reference_packet(motion, pose, beat, valid, cfg, max_speed=3.5, max_accel=4.5)


def test_field_relative_intent_is_carried_unchanged():
    p = _packet(DesiredMotion(1.2, -0.7, 0.4, field_relative=True))
    assert len(p) == MOTION_REFERENCE_LENGTH
    assert p[:3] == [1, 42, 0]
    assert p[3:6] == pytest.approx([1.2, -0.7, 0.4])
    assert p[6:9] == pytest.approx([8.0, 4.0, 0.3])
    assert p[10:12] == [3.5, 4.5] and p[12] == 0


def test_robot_relative_intent_is_rotated_into_the_field_frame():
    p = _packet(DesiredMotion(1.0, 0.0, 0.0, field_relative=False), pose=Pose2d(8, 4, math.pi / 2))
    assert p[3:5] == pytest.approx([0.0, 1.0], abs=1e-12)


def test_lateral_motion_and_independent_heading_survive():
    p = _packet(DesiredMotion(0.0, 2.0, 1.5, field_relative=True), pose=Pose2d(8, 4, 0.0))
    assert p[3] == 0.0 and p[4] == pytest.approx(2.0) and p[5] == pytest.approx(1.5)


def test_invalid_or_stopped_decisions_carry_zero_motion():
    p = _packet(DesiredMotion(1.0, 1.0, 1.0, field_relative=True), valid=False)
    assert p[3:6] == [0.0, 0.0, 0.0]
    stop = DesiredMotion.stopped("no route")
    assert _packet(stop)[3:6] == [0.0, 0.0, 0.0]


def test_translation_inhibited_sets_the_flag_and_keeps_rotation():
    m = DesiredMotion(0.0, 0.0, 0.8, field_relative=True)
    m.translation_inhibited = True
    p = _packet(m)
    assert p[12] == 1 and p[3:5] == [0.0, 0.0] and p[5] == pytest.approx(0.8)


def test_packet_never_exceeds_the_limits_java_validates():
    p = _packet(DesiredMotion(5.0, 5.0, 20.0, field_relative=True))
    assert math.hypot(p[3], p[4]) <= 3.5 + 1e-9
    assert abs(p[5]) <= math.radians(540) + 1e-9
    assert 0 < p[9] <= 0.2


def test_bridge_message_carries_the_packet_and_topic():
    cfg = JetsonOutputConfig(motion_reference=True)
    packet = _packet(DesiredMotion(1.0, 0.0, 0.0, field_relative=True))
    msg = jetson_outputs_message({"goal": [8, 4, 0], "goal_valid": True, "heartbeat": 42,
                                  "motion": packet}, cfg)
    assert msg["motion"] == packet
    assert jetson_output_topics(cfg)["motion"] == "/Jetson/MotionReference"


def test_no_motion_topic_unless_enabled():
    cfg = JetsonOutputConfig()
    assert not cfg.motion_reference
    msg = jetson_outputs_message({"goal": [8, 4, 0], "goal_valid": True, "heartbeat": 1}, cfg)
    assert "motion" not in msg


def test_app_publishes_the_follower_intent_with_the_goal():
    from tests.test_goal_output import _Active, _Target, _app
    from frc_perception.types import LocalizationSource, PoseEstimate

    app = _app()
    app.cfg.jetson_outputs.motion_reference = True
    app.navigator.active = _Active(_Target(10.0, 4.0), [(8.0, 4.0), (10.0, 4.0)])
    est = PoseEstimate(pose=Pose2d(8.0, 4.0, 0.0), valid=True, source=LocalizationSource.EXTERNAL,
                       timestamp=1.0)
    app._publish_goal(est, DesiredMotion(1.5, 0.6, -0.3, field_relative=True, reason="sweep"), 1.0)
    packet = app.nt.jetson_outputs["/Jetson/MotionReference"]
    assert packet[1] == app.nt.jetson_outputs["/Jetson/Heartbeat"]
    assert packet[3:6] == pytest.approx([1.5, 0.6, -0.3])
    # With a motion reference the speed limit is the envelope, not |intent|,
    # so Java's correction term is not clipped back to the feedforward speed.
    assert app.nt.jetson_outputs["/Jetson/SpeedLimit"] == pytest.approx(3.5)
