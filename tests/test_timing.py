"""Time alignment: measurements are fused at the time they were TAKEN.

Covers requirement 4: a stationary object viewed during a turn, delayed
and repeated frames, +/-pi heading wrap, clock resets, and conflicting or
out-of-window tag fixes.
"""

import math

import pytest

from frc_perception.app import PerceptionApp
from frc_perception.apriltag_locator import aggregate_tag_poses
from frc_perception.config import AppConfig, CameraConfig, LocalizationConfig, NetworkTablesConfig
from frc_perception.geometry import robot_to_field, wrap_angle
from frc_perception.localization import PoseEstimator
from frc_perception.sim import ScriptedNT
from frc_perception.timing import ClockAligner, PoseHistory, interpolate_pose
from frc_perception.types import (
    FieldObservation, ObjectRole, Pose2d, RobotObservation, TagObservation, TagPoseEstimate,
)
from frc_perception.world_model import WorldModel
from frc_perception.config import WorldModelConfig

RIO_OFFSET = 1000.0  # the RIO clock's origin is NOT the Jetson's


# -- primitives ---------------------------------------------------------------

def test_heading_interpolation_wraps_across_pi():
    a = Pose2d(0.0, 0.0, math.pi - 0.1)
    b = Pose2d(0.0, 0.0, -math.pi + 0.1)
    mid = interpolate_pose(a, b, 0.5)
    # The short way round is through +/-pi, never through 0.
    assert abs(abs(mid.theta) - math.pi) < 1e-9
    quarter = interpolate_pose(a, b, 0.25)
    assert quarter.theta == pytest.approx(math.pi - 0.05)


def test_pose_history_bounds_and_refuses_outside_window():
    history = PoseHistory(max_age_s=1.0, max_extrapolation_s=0.05)
    for i in range(300):
        history.add(i * 0.01, Pose2d(i * 0.01, 0.0, 0.0))
    assert history.oldest_time >= history.newest_time - 1.0 - 1e-9  # bounded
    pose, why = history.sample(2.985)
    assert why == "" and pose.x == pytest.approx(2.985)
    assert history.sample(0.5)[1] == "before_history"
    assert history.sample(3.2)[1] == "after_history"
    # Inside the extrapolation limit the newest sample is held.
    assert history.sample(history.newest_time + 0.03)[0] is not None


def test_clock_aligner_takes_the_minimum_offset_and_detects_resets():
    aligner = ClockAligner(window=20, reset_threshold_s=0.25, latency_limit_s=0.05, min_samples=5)
    first = aligner.observe(5.0, 5.0 + RIO_OFFSET + 0.004)
    assert first.domain == "receive_time"  # not converged: explicit approximation
    assert first.uncertainty_s == 0.05
    for i, latency in enumerate([0.009, 0.002, 0.015, 0.003, 0.002, 0.020]):
        t = aligner.observe(5.02 * (i + 2), 5.02 * (i + 2) + RIO_OFFSET + latency)
    assert t.domain == "rio_aligned"
    assert aligner.offset == pytest.approx(RIO_OFFSET + 0.002)
    reset = aligner.observe(0.5, 40.0 + RIO_OFFSET)  # RIO rebooted: time went backwards
    assert reset.reset and aligner.resets == 1
    assert reset.domain == "receive_time"


# -- estimator ------------------------------------------------------------------

def odometry_only(**overrides) -> LocalizationConfig:
    cfg = LocalizationConfig(require_tag_initialization=False)
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def feed_turn(estimator, t0, t1, omega=2.0, latency=0.004, dt=0.02):
    """Robot at (2, 3) spinning in place; RIO stamps in its own clock."""
    t = t0
    while t <= t1 + 1e-9:
        theta = wrap_angle(omega * t)
        estimator.update_odometry(Pose2d(2.0, 3.0, theta), t - RIO_OFFSET, t + latency)
        t += dt
    return estimator.update(t1 + latency)


def test_stationary_object_seen_during_a_turn_stays_put():
    estimator = PoseEstimator(odometry_only())
    estimate = feed_turn(estimator, 0.0, 1.0)
    assert estimate.valid
    truth = (5.0, 4.0)
    exposure = 0.70  # the frame was exposed 300 ms ago, mid-turn
    theta_then = 2.0 * exposure
    # What the camera measured, in the robot frame AT EXPOSURE:
    dx, dy = truth[0] - 2.0, truth[1] - 3.0
    xr = math.cos(-theta_then) * dx - math.sin(-theta_then) * dy
    yr = math.sin(-theta_then) * dx + math.cos(-theta_then) * dy

    pose_then, why = estimator.pose_at(exposure)
    assert why == ""
    fx, fy = robot_to_field(xr, yr, pose_then.x, pose_then.y, pose_then.theta)
    # The constant part of the network latency (4 ms here) is unobservable
    # by any clock-offset filter; it leaves omega * latency * range =
    # 2 rad/s * 4 ms * 3.2 m = 2.5 cm.  Bounded, explicit, and documented.
    assert math.hypot(fx - truth[0], fy - truth[1]) < 0.03

    # The v1 behaviour (latest pose) puts it somewhere else entirely.
    latest = estimate.pose
    wx, wy = robot_to_field(xr, yr, latest.x, latest.y, latest.theta)
    assert math.hypot(wx - truth[0], wy - truth[1]) > 1.0


def test_pose_at_refuses_samples_outside_the_history_window():
    estimator = PoseEstimator(odometry_only(pose_history_s=0.5))
    feed_turn(estimator, 0.0, 2.0)
    assert estimator.pose_at(0.2)[1] == "before_history"
    assert estimator.pose_at(2.5)[1] == "after_history"


def test_clock_reset_clears_history_and_recovers():
    estimator = PoseEstimator(odometry_only())
    feed_turn(estimator, 0.0, 1.0)
    assert estimator.pose_at(0.9)[0] is not None
    # The RIO restarts: its clock starts again from ~0 while ours keeps going.
    now = 1.5
    estimator.update_odometry(Pose2d(2.0, 3.0, 0.0), 0.05, now)
    assert estimator.clock_resets == 1
    # Nothing from before the reset survives (history was cleared).
    assert estimator.pose_at(0.9)[0] is None
    for i in range(1, 30):
        estimator.update_odometry(Pose2d(2.0 + 0.01 * i, 3.0, 0.0), 0.05 + 0.02 * i, now + 0.02 * i)
    estimate = estimator.update(now + 0.58)
    assert estimate.valid
    pose, why = estimator.pose_at(now + 0.3)
    assert why == "" and pose.x == pytest.approx(2.15, abs=0.02)
    assert estimator.clock.converged


def make_fix(x, y, theta, t, tags=(1, 2)):
    return TagPoseEstimate(pose=Pose2d(x, y, theta), timestamp=t, tag_ids=list(tags),
                           mean_distance_m=2.0, quality=0.9)


def test_tag_fix_is_compared_with_odometry_at_exposure_not_now():
    estimator = PoseEstimator(odometry_only())
    feed_turn(estimator, 0.0, 1.0)
    exposure = 0.80
    pose_then, _ = estimator.pose_at(exposure)
    fix = make_fix(pose_then.x, pose_then.y, pose_then.theta, exposure)
    assert estimator.add_tag_estimate(fix, now=1.0, measurement_time=exposure)
    # Against the LATEST odometry (v1), the same fix would look 23 deg wrong.
    assert estimator.heading_disagreement_rad < math.radians(1.0)


def test_tag_fix_too_old_or_from_the_future_is_rejected():
    estimator = PoseEstimator(odometry_only())
    feed_turn(estimator, 0.0, 1.0)
    assert not estimator.add_tag_estimate(make_fix(2, 3, 0, 0.1), now=1.0, measurement_time=0.1)
    assert estimator.tag_rejections.get("too_old") == 1
    assert not estimator.add_tag_estimate(make_fix(2, 3, 0, 1.5), now=1.0, measurement_time=1.5)
    assert estimator.tag_rejections.get("from_the_future") == 1


def tag(tag_id, x, y, theta=0.0):
    return TagObservation("cam0", 1.0, tag_id, Pose2d(x, y, theta), 2.0, 50.0, 0)


def test_conflicting_tags_without_consensus_are_rejected():
    rejection = {}
    # Two tags, 1.5 m apart: no median can arbitrate. Refuse.
    assert aggregate_tag_poses([tag(1, 2.0, 3.0), tag(2, 3.5, 3.0)], 1.0, 0.5, 6.0,
                               consensus_m=0.5, consensus_rad=math.radians(10),
                               rejection=rejection) is None
    assert rejection.get("no_consensus") == 1
    # Agreeing tags pass.
    good = aggregate_tag_poses([tag(1, 2.0, 3.0), tag(2, 2.1, 3.05)], 1.0, 0.5, 6.0,
                               consensus_m=0.5, consensus_rad=math.radians(10))
    assert good is not None and good.tag_count == 2


# -- world model --------------------------------------------------------------

def obs(t, x, y, seq, camera="cam0"):
    return FieldObservation(camera_id=camera, timestamp=t, class_name="fuel",
                            role=ObjectRole.GAME_PIECE, confidence=0.9, x_field_m=x,
                            y_field_m=y, range_m=2.0, quality=1.0, frame_sequence=seq)


def test_delayed_frame_never_rewinds_a_track():
    world = WorldModel(WorldModelConfig(min_hits_to_confirm=1))
    world.update([obs(1.00, 5.0, 4.0, 10)], 1.00)
    world.update([obs(1.10, 5.2, 4.0, 11)], 1.10)
    track = world.all_tracks[0]
    x_before, last_seen = track.x, track.last_seen
    # A frame exposed at 1.05 arrives late, after the 1.10 one was fused.
    world.update([obs(1.05, 5.1, 4.0, 9, camera="cam1")], 1.12)
    assert world.late_observations == 1
    assert track.last_seen == last_seen and track.x == x_before
    assert len(world.all_tracks) == 1  # and it did not spawn a duplicate


# -- app wiring -----------------------------------------------------------------

def timing_app():
    cfg = AppConfig(networktables=NetworkTablesConfig(server_override="127.0.0.1"))
    cfg.cameras = [CameraConfig(name="cam0", enabled=False)]
    cfg.localization.require_tag_initialization = False
    cfg.world_model.min_hits_to_confirm = 1
    cfg.logging.decision_log_enabled = False
    return PerceptionApp(cfg, nt=ScriptedNT())


def test_app_projects_each_observation_with_the_pose_at_its_exposure():
    app = timing_app()
    estimate = feed_turn(app.estimator, 0.0, 1.0)
    truth = (5.0, 4.0)
    observations = []
    for exposure in (0.60, 0.70, 0.80):
        theta = 2.0 * exposure
        dx, dy = truth[0] - 2.0, truth[1] - 3.0
        xr = math.cos(-theta) * dx - math.sin(-theta) * dy
        yr = math.sin(-theta) * dx + math.cos(-theta) * dy
        observations.append(RobotObservation(
            camera_id="cam0", timestamp=exposure, class_name="fuel", role=ObjectRole.GAME_PIECE,
            confidence=0.9, x_robot_m=xr, y_robot_m=yr, range_m=3.2, bearing_rad=0.0,
            quality=1.0, frame_sequence=int(exposure * 100)))
    for o in observations:
        app._update_world([o], estimate, 1.004)
    tracks = app.world.all_tracks
    assert len(tracks) == 1, "a stationary object seen while turning must stay ONE track"
    assert math.hypot(tracks[0].x - truth[0], tracks[0].y - truth[1]) < 0.03
    # An observation from before the pose history is dropped, with a reason.
    stale = RobotObservation(camera_id="cam0", timestamp=-5.0, class_name="fuel",
                             role=ObjectRole.GAME_PIECE, confidence=0.9, x_robot_m=1, y_robot_m=0,
                             range_m=1, bearing_rad=0, quality=1.0)
    app._update_world([stale], estimate, 1.004)
    assert app.projection_drops.get("before_history") == 1


class _FakeTags:
    available = True

    def __init__(self):
        self.calls = 0

    def detect_frame(self, gray, cam, timestamp):
        self.calls += 1
        return []


def test_repeated_tag_frames_are_not_fused_twice():
    import numpy as np
    from frc_perception.types import Frame

    app = timing_app()
    app.cfg.cameras[0].use_for_apriltags = True
    app.cfg.localization.apriltag.detect_every_n_frames = 1
    fake = _FakeTags()
    app.apriltags = fake
    frame = Frame(camera_id="cam0", image=np.zeros((8, 8), np.uint8), timestamp=1.0, seq=7)
    app._detect_tags({"cam0": frame}, 1.0)
    app._detect_tags({"cam0": frame}, 1.02)  # same frame again (camera slower than loop)
    assert fake.calls == 1 and app.repeated_tag_frames == 1
    newer = Frame(camera_id="cam0", image=np.zeros((8, 8), np.uint8), timestamp=1.03, seq=8)
    app._detect_tags({"cam0": newer}, 1.04)
    assert fake.calls == 2
