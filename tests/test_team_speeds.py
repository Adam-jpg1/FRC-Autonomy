"""K7: DriveState/Speeds (ChassisSpeeds, ROBOT-relative) -> own motion model."""

import math

import pytest

from frc_perception.config import LocalizationConfig, NetworkTablesConfig
from frc_perception.localization import PoseEstimator, robot_to_field_velocity
from frc_perception.nt_structs import encode_chassis_speeds, encode_pose2d
from frc_perception.nt_time import ClockOffsetTracker
from frc_perception.team_topics import TeamPoseReader
from frc_perception.types import Pose2d, PoseSample

from tests.test_team_topics import FakeInstance, FakeNtcore, Value


@pytest.mark.parametrize("theta,expected", [
    (0.0, (2.0, 0.5)),
    (math.pi / 2, (-0.5, 2.0)),
    (math.pi, (-2.0, -0.5)),
    (-math.pi, (-2.0, -0.5)),
])
def test_robot_relative_speeds_rotate_into_the_field_frame(theta, expected):
    vx, vy = robot_to_field_velocity(2.0, 0.5, theta)
    assert (vx, vy) == pytest.approx(expected, abs=1e-12)


def _reader():
    inst = FakeInstance()
    clock = ClockOffsetTracker()
    clock.update(offset_us=1_000_000.0, gap_us=1.0, now_mono=0.0)
    return TeamPoseReader(FakeNtcore, inst, NetworkTablesConfig(), clock), inst


def test_each_pose_is_paired_with_the_speeds_published_with_it():
    reader, inst = _reader()
    inst.subs["DriveState/Pose"].queue = [
        Value(encode_pose2d(1.0, 2.0, 0.0), 11_000_000),
        Value(encode_pose2d(1.01, 2.0, 0.0), 11_004_000)]
    # CTRE's telemeterize sets pose then speeds: microseconds apart.
    inst.subs["DriveState/Speeds"].queue = [
        Value(encode_chassis_speeds(2.5, 0.0, 0.1), 11_000_020),
        Value(encode_chassis_speeds(2.6, 0.0, 0.1), 11_004_015)]
    a, b = reader.drain(now_mono=10.01)
    assert a.speeds_robot == (2.5, 0.0, 0.1)
    assert b.speeds_robot == (2.6, 0.0, 0.1)


def test_speeds_too_far_from_a_pose_are_not_attached():
    reader, inst = _reader()
    inst.subs["DriveState/Pose"].queue = [Value(encode_pose2d(1.0, 2.0, 0.0), 11_000_000)]
    inst.subs["DriveState/Speeds"].queue = [Value(encode_chassis_speeds(2.5, 0.0, 0.0), 11_050_000)]
    (sample,) = reader.drain(now_mono=10.01)
    assert sample.speeds_robot is None


def _live_speeds_stream(reader, inst):
    inst.subs["DriveState/Pose"].queue = [Value(encode_pose2d(0.9, 2.0, 0.0), 10_996_000)]
    inst.subs["DriveState/Speeds"].queue = [Value(encode_chassis_speeds(2.4, 0.0, 0.0), 10_996_010)]
    (first,) = reader.drain(now_mono=9.997)
    assert first.speeds_robot == (2.4, 0.0, 0.0)


def test_speeds_arriving_a_cycle_after_their_pose_still_pair():
    reader, inst = _reader()
    _live_speeds_stream(reader, inst)
    inst.subs["DriveState/Pose"].queue = [Value(encode_pose2d(1.0, 2.0, 0.0), 11_000_000)]
    assert reader.drain(now_mono=10.001) == []  # held back until its speeds can arrive
    inst.subs["DriveState/Speeds"].queue = [Value(encode_chassis_speeds(2.5, 0.0, 0.0), 11_000_020)]
    (sample,) = reader.drain(now_mono=10.005)
    assert sample.speeds_robot == (2.5, 0.0, 0.0)


def test_unchanged_speeds_are_held_from_the_last_value():
    # ntcore suppresses a repeated identical value: no new speeds value for
    # a call means the speeds did not change.
    reader, inst = _reader()
    _live_speeds_stream(reader, inst)
    inst.subs["DriveState/Pose"].queue = [Value(encode_pose2d(1.0, 2.0, 0.0), 11_000_000)]
    assert reader.drain(now_mono=10.001) == []
    (sample,) = reader.drain(now_mono=10.02)
    assert sample.speeds_robot == (2.4, 0.0, 0.0)


def test_without_a_speeds_stream_poses_are_not_delayed():
    reader, inst = _reader()
    inst.subs["DriveState/Pose"].queue = [Value(encode_pose2d(1.0, 2.0, 0.0), 11_000_000)]
    (sample,) = reader.drain(now_mono=10.001)
    assert sample.speeds_robot is None


def test_estimate_carries_measured_field_velocity_while_fresh():
    est = PoseEstimator(LocalizationConfig(mode="external"), None)
    for i in range(10):
        est.add_pose_sample(PoseSample(10.0 + 0.004 * i, Pose2d(2.0, 3.0, math.pi / 2),
                                       (1.5, 0.0, 0.2)), 10.0 + 0.004 * i)
    e = est.update(10.04)
    assert e.speeds_robot == (1.5, 0.0, 0.2)
    assert e.velocity_field == pytest.approx((0.0, 1.5), abs=1e-12)
    assert est.update(10.5).velocity_field is None  # stale: no current measurement


def test_navigator_uses_the_measured_speed_when_it_exceeds_its_last_command():
    from frc_perception.config import NavigationConfig
    from frc_perception.field_geometry import bounds_only
    from frc_perception.planning_navigator import PlanningNavigator
    from frc_perception.types import LocalizationSource, PoseEstimate

    nav = PlanningNavigator(NavigationConfig(), bounds_only(16.54, 8.07))
    est = PoseEstimate(pose=Pose2d(3.0, 4.0, 0.0), valid=True, source=LocalizationSource.EXTERNAL,
                       timestamp=1.0, velocity_field=(3.0, 0.0))
    nav.plan(est, [], [], 1.0)
    # Option A: PathPlanner drives, so the Jetson's own command is not the
    # robot's speed; braking envelopes must use what was measured.
    assert nav.own_speed() == pytest.approx(3.0)
