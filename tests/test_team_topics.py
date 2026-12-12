"""K1/K5/K7: reading the team's pose stream (``DriveState/*``).

The team's robot code publishes ``DriveState/Pose`` (WPILib Pose2d struct)
and ``DriveState/Speeds`` (ChassisSpeeds struct, ROBOT-relative) from
CTRE's odometry thread.  These tests use a fake ntcore so they run on
Python 3.10; ``test_team_topics_ntcore`` repeats the round trip through a
real ntcore server when pyntcore is installed.
"""

import math
import struct

import pytest

from frc_perception.config import NetworkTablesConfig
from frc_perception.nt_structs import (
    StructDecodeError, decode_chassis_speeds, decode_pose2d, encode_chassis_speeds, encode_pose2d,
)
from frc_perception.nt_time import ClockOffsetTracker
from frc_perception.team_topics import TeamPoseReader


# -- K1: struct decoding -----------------------------------------------------


def test_pose2d_struct_decodes_a_known_payload():
    # Pose2d = Translation2d(x, y) + Rotation2d(value): three little-endian doubles.
    raw = bytes.fromhex("000000000000f83f" "0000000000000440" "182d4454fb21f93f")
    x, y, theta = decode_pose2d(raw)
    assert (x, y) == (1.5, 2.5)
    assert theta == pytest.approx(math.pi / 2)
    assert encode_pose2d(1.5, 2.5, math.pi / 2) == raw


@pytest.mark.parametrize("raw", [b"", b"\x00" * 16, b"\x00" * 25, b"\x00" * 48])
def test_pose2d_struct_rejects_a_wrong_length(raw):
    with pytest.raises(StructDecodeError, match="24"):
        decode_pose2d(raw)


def test_pose2d_struct_rejects_non_finite_values():
    with pytest.raises(StructDecodeError, match="finite"):
        decode_pose2d(struct.pack("<ddd", 1.0, float("nan"), 0.0))


def test_chassis_speeds_struct_decodes_robot_relative_values():
    raw = struct.pack("<ddd", 1.25, -0.5, 0.75)
    assert decode_chassis_speeds(raw) == (1.25, -0.5, 0.75)
    assert encode_chassis_speeds(1.25, -0.5, 0.75) == raw


# -- a fake ntcore -------------------------------------------------------------


class Value:
    def __init__(self, value, time_us):
        self.value, self.time, self.serverTime = value, time_us, time_us


class FakeSub:
    def __init__(self, type_string, options):
        self.type_string, self.options = type_string, options
        self.queue = []

    def readQueue(self):
        out, self.queue = self.queue, []
        return out

    def close(self):
        pass


class FakeTopic:
    def __init__(self, inst, name):
        self.inst, self.name = inst, name

    def subscribe(self, type_string, default, options=None):
        sub = FakeSub(type_string, options)
        self.inst.subs[self.name] = sub
        return sub


class _TopicDict(dict):
    """Real ntcore names topics absolutely ("/DriveState/Pose"); tests may
    look them up with or without the slash."""

    def __setitem__(self, key, value):
        super().__setitem__("/" + key.lstrip("/"), value)

    def __getitem__(self, key):
        return super().__getitem__("/" + key.lstrip("/"))

    def __contains__(self, key):
        return super().__contains__("/" + str(key).lstrip("/"))


class FakeInstance:
    def __init__(self):
        self.subs = _TopicDict()

    def getRawTopic(self, name):
        return FakeTopic(self, name)


class FakeOptions:
    def __init__(self, **kw):
        self.kw = kw


class FakeNtcore:
    PubSubOptions = FakeOptions


def _reader(**cfg_kw):
    cfg = NetworkTablesConfig(**cfg_kw)
    inst = FakeInstance()
    clock = ClockOffsetTracker()
    clock.update(offset_us=1_000_000.0, gap_us=1.0, now_mono=0.0)  # nt = mono*1e6 + 1 s
    reader = TeamPoseReader(FakeNtcore, inst, cfg, clock)
    return reader, inst


def test_reader_subscribes_to_configured_topics_with_their_struct_types():
    reader, inst = _reader(topic_pose="Custom/Pose", topic_speeds="Custom/Speeds")
    assert inst.subs["Custom/Pose"].type_string == "struct:Pose2d"
    assert inst.subs["Custom/Speeds"].type_string == "struct:ChassisSpeeds"


def test_reader_turns_queued_pose_values_into_monotonic_samples():
    reader, inst = _reader()
    pose = inst.subs["DriveState/Pose"]
    pose.queue = [Value(encode_pose2d(1.0, 2.0, 0.1), 11_000_000),
                  Value(encode_pose2d(1.1, 2.0, 0.1), 11_004_000)]
    samples = reader.drain(now_mono=10.01)
    assert [s.pose.x for s in samples] == [1.0, 1.1]
    # value time (ntcore us) minus the 1 s offset == Jetson monotonic
    assert [s.t for s in samples] == pytest.approx([10.0, 10.004])
    assert reader.drain(now_mono=10.02) == []  # drained


def test_reader_counts_and_skips_malformed_payloads():
    reader, inst = _reader()
    inst.subs["DriveState/Pose"].queue = [Value(b"\x00" * 10, 11_000_000),
                                          Value(encode_pose2d(3.0, 4.0, 0.0), 11_004_000)]
    samples = reader.drain(now_mono=10.01)
    assert [s.pose.x for s in samples] == [3.0]
    assert reader.decode_errors == 1


def test_reader_without_a_clock_offset_delivers_nothing():
    cfg = NetworkTablesConfig()
    inst = FakeInstance()
    reader = TeamPoseReader(FakeNtcore, inst, cfg, ClockOffsetTracker())
    inst.subs["DriveState/Pose"].queue = [Value(encode_pose2d(1.0, 2.0, 0.0), 5)]
    # Never stamp a sample in an unknown time base.
    assert reader.drain(now_mono=1.0) == []
    assert reader.unaligned_dropped == 1


# -- the estimator takes samples already in monotonic time -------------------


def test_pose_samples_go_straight_into_the_history_without_clock_alignment():
    from frc_perception.config import LocalizationConfig
    from frc_perception.localization import PoseEstimator
    from frc_perception.types import Pose2d, PoseSample

    est = PoseEstimator(LocalizationConfig(), None)
    for i in range(5):
        est.add_pose_sample(PoseSample(10.0 + 0.004 * i, Pose2d(1.0 + 0.01 * i, 2.0, 0.0)), now=10.05)
    pose, why = est.odom_history.sample(10.008)
    assert why == "" and pose.x == pytest.approx(1.02)
    assert est.last_odom_time.domain == "nt_value_time"
    # The same value seen twice is not a new sample.
    est.add_pose_sample(PoseSample(10.016, Pose2d(9.0, 9.0, 0.0)), now=10.06)
    assert est.odom_history.sample(10.016)[0].x == pytest.approx(1.04)


def test_profiles_keep_their_odometry_source():
    from frc_perception.config import load_config

    for name in ("frc_dual_color", "frc_single_color", "rover_mono"):
        assert load_config(name).networktables.legacy_odometry_topics is True
    assert NetworkTablesConfig().legacy_odometry_topics is False


def test_simulated_backend_can_play_the_team_pose_stream():
    from frc_perception.nt_io import SimulatedNT

    nt = SimulatedNT(pose_stream=True, start_pose=(1.0, 2.0, 0.0), velocity=(1.0, 0.0, 0.0))
    assert nt.delivers_pose_samples
    import time
    time.sleep(0.01)
    samples = nt.read_pose_samples()
    assert len(samples) == 1 and samples[0].pose.x > 1.0
    nt.freeze_odometry = True
    time.sleep(0.01)
    assert nt.read_pose_samples() == []


# -- K5: subscription options ---------------------------------------------------


def test_pose_and_speeds_subscriptions_ask_for_every_value_every_10_ms():
    reader, inst = _reader()
    for name in ("DriveState/Pose", "DriveState/Speeds"):
        kw = inst.subs[name].options.kw
        # NT's default is periodic=0.1 s and latest-value-only: 10 Hz, samples lost.
        assert kw == {"periodic": 0.01, "sendAll": True, "pollStorage": 64}


def test_three_queued_samples_become_three_history_entries():
    from frc_perception.config import LocalizationConfig
    from frc_perception.localization import PoseEstimator

    reader, inst = _reader()
    inst.subs["DriveState/Pose"].queue = [
        Value(encode_pose2d(1.0 + 0.1 * i, 2.0, 0.0), 11_000_000 + 4_000 * i) for i in range(3)]
    est = PoseEstimator(LocalizationConfig(), None)
    for sample in reader.drain(now_mono=10.02):
        est.add_pose_sample(sample, now=10.02)
    assert len(est.odom_history) == 3


def test_received_pose_rate_is_reported():
    reader, inst = _reader()
    for k in range(5):
        inst.subs["DriveState/Pose"].queue = [
            Value(encode_pose2d(1.0, 2.0, 0.0), 11_000_000 + 4_000 * (5 * k + i)) for i in range(5)]
        reader.drain(now_mono=10.0 + 0.02 * k)
    # 25 samples whose value times span 96 ms -> ~250 Hz
    assert reader.rate_hz() == pytest.approx(250.0, rel=0.05)


class FakeDoubleTopic:
    def __init__(self, inst, name):
        self.inst, self.name = inst, name

    def subscribe(self, default, options=None):
        sub = FakeSub("double", options)
        self.inst.subs[self.name] = sub
        return sub


def _reader_with_ticks():
    inst = FakeInstance()
    inst.getDoubleTopic = lambda name: FakeDoubleTopic(inst, name)
    clock = ClockOffsetTracker()
    clock.update(offset_us=1_000_000.0, gap_us=1.0, now_mono=0.0)
    return TeamPoseReader(FakeNtcore, inst, NetworkTablesConfig(), clock), inst


def test_ctre_timestamp_is_read_as_a_diagnostic_only():
    reader, inst = _reader_with_ticks()
    inst.subs["DriveState/Pose"].queue = [Value(encode_pose2d(1.0, 2.0, 0.0), 11_000_000)]
    inst.subs["DriveState/Timestamp"].queue = [Value(123.456, 11_000_030)]
    (sample,) = reader.drain(now_mono=10.01)
    assert reader.ctre_timestamp() == 123.456
    assert sample.t == pytest.approx(10.0)  # the NT value time, NOT 123.456


def test_a_stationary_robot_keeps_a_fresh_continuous_stream():
    """ntcore suppresses an unchanged pose; each telemeterize tick still
    arrives (DriveState/Timestamp changes every call), so the last pose is
    repeated at each tick instead of the stream looking dead."""
    reader, inst = _reader_with_ticks()
    inst.subs["DriveState/Pose"].queue = [Value(encode_pose2d(1.0, 2.0, 0.5), 11_000_000)]
    inst.subs["DriveState/Timestamp"].queue = [Value(100.0 + 0.004 * i, 11_000_030 + 4_000 * i)
                                               for i in range(5)]
    samples = reader.drain(now_mono=10.02)
    assert [round(s.t, 6) for s in samples] == pytest.approx([10.0, 10.004030, 10.008030, 10.012030, 10.016030])
    assert all((s.pose.x, s.pose.y, s.pose.theta) == (1.0, 2.0, 0.5) for s in samples)
    assert reader.held_samples == 4


def test_a_pose_waits_for_the_tick_of_its_own_call():
    reader, inst = _reader_with_ticks()
    inst.subs["DriveState/Pose"].queue = [Value(encode_pose2d(1.0, 2.0, 0.0), 11_000_000)]
    inst.subs["DriveState/Timestamp"].queue = [Value(1.0, 10_996_030)]  # previous call's tick
    inst.subs["DriveState/Pose"].queue.insert(0, Value(encode_pose2d(0.9, 2.0, 0.0), 10_996_000))
    out = reader.drain(now_mono=10.001)
    assert [s.pose.x for s in out] == [0.9]  # 1.0's call has not finished
    inst.subs["DriveState/Speeds"].queue = [Value(encode_chassis_speeds(2.5, 0.0, 0.0), 11_000_010)]
    inst.subs["DriveState/Timestamp"].queue = [Value(1.004, 11_000_030)]
    (sample,) = reader.drain(now_mono=10.002)
    assert sample.pose.x == 1.0 and sample.speeds_robot == (2.5, 0.0, 0.0)


def test_topic_names_are_absolute_like_the_team_tables():
    """The team publishes through ``inst.getTable("DriveState")``, which names
    the topic "/DriveState/Pose".  NT4 topic names are literal: subscribing
    to "DriveState/Pose" (no slash) is a DIFFERENT topic and never receives
    anything.  Config may be written with or without the slash."""
    from frc_perception.nt_io import nt_topic_name

    assert nt_topic_name("DriveState/Pose") == "/DriveState/Pose"
    assert nt_topic_name("/DriveState/Pose") == "/DriveState/Pose"
    assert nt_topic_name("Jetson/Goal") == "/Jetson/Goal"


def test_team_assist_requires_pose_even_when_timestamp_ticks_continue():
    reader, inst = _reader_with_ticks()
    reader.cfg.require_pose_publication = True
    inst.subs["DriveState/Pose"].queue = [Value(encode_pose2d(1, 2, 0), 11_000_000)]
    inst.subs["DriveState/Timestamp"].queue = [Value(i, 11_000_030 + 4_000*i) for i in range(50)]
    assert [s.t for s in reader.drain(10.2)] == [10.0]
