"""C5: detections are projected with the pose at their capture time.

Round-1 finding: ``_update_world`` projected every observation with the
cycle's pose instead of the pose when the frame was exposed.  This now has
to hold with the team's pose as the truth (``localization.mode="external"``,
K2): a stationary ball seen while the robot turns must stay put on the map,
and an observation with no pose at its capture time is dropped, not
projected with a guess.
"""

import math

import pytest

from frc_perception.app import PerceptionApp
from frc_perception.config import AppConfig, CameraConfig, NetworkTablesConfig
from frc_perception.geometry import field_to_robot
from frc_perception.nt_io import SimulatedNT
from frc_perception.types import ObjectRole, Pose2d, PoseSample, RobotObservation

BALL = (7.0, 3.0)
LATENCY_S = 0.060   # frame exposed 60 ms before the cycle that ranges it
OMEGA = 2.5         # rad/s: a quick turn in place


def _app():
    cfg = AppConfig(networktables=NetworkTablesConfig(server_override="127.0.0.1"))
    cfg.cameras = [CameraConfig(name="cam0", enabled=False)]
    cfg.localization.mode = "external"
    cfg.world_model.min_hits_to_confirm = 1
    return PerceptionApp(cfg, nt=SimulatedNT())


def _pose(t):
    return Pose2d(5.0, 3.0, math.atan2(math.sin(OMEGA * t), math.cos(OMEGA * t)))


def _observation(t_capture):
    p = _pose(t_capture)
    x_r, y_r = field_to_robot(BALL[0], BALL[1], p.x, p.y, p.theta)
    return RobotObservation(
        camera_id="cam0", timestamp=t_capture, class_name="fuel",
        role=ObjectRole.GAME_PIECE, confidence=0.9, x_robot_m=x_r, y_robot_m=y_r,
        range_m=math.hypot(x_r, y_r), bearing_rad=math.atan2(y_r, x_r))


def _run(app, cycles=40, dt=0.02, t0=10.0):
    sample_t = t0 - 0.2
    projected = []
    for k in range(cycles):
        now = t0 + k * dt
        while sample_t <= now:   # the team's pose stream at 250 Hz
            app.estimator.add_pose_sample(PoseSample(sample_t, _pose(sample_t)), sample_t + 0.002)
            sample_t += 0.004
        estimate = app.estimator.update(now)
        assert estimate.valid, estimate.invalid_reason
        before = len(app.world.all_tracks)
        app._update_world([_observation(now - LATENCY_S)], estimate, now)
        projected.append(app.world.all_tracks)
        assert len(app.world.all_tracks) >= before
    return projected


def test_stationary_ball_stays_put_while_turning_in_external_mode():
    app = _app()
    _run(app)
    tracks = app.world.all_tracks
    assert len(tracks) == 1, "one physical ball must stay one track"
    track = tracks[0]
    assert track.x == pytest.approx(BALL[0], abs=0.02)
    assert track.y == pytest.approx(BALL[1], abs=0.02)


def test_using_the_cycle_pose_would_have_smeared_it():
    """Sanity check of the test itself: at 2.5 rad/s and 60 ms latency the
    cycle pose is 8.6 degrees off, which puts a ball 2 m away ~0.3 m wrong."""
    p_capture, p_cycle = _pose(1.0 - LATENCY_S), _pose(1.0)
    x_r, y_r = field_to_robot(BALL[0], BALL[1], p_capture.x, p_capture.y, p_capture.theta)
    c, s = math.cos(p_cycle.theta), math.sin(p_cycle.theta)
    wrong = (p_cycle.x + c * x_r - s * y_r, p_cycle.y + s * x_r + c * y_r)
    assert math.dist(wrong, BALL) > 0.25


def test_observation_without_a_pose_at_capture_time_is_dropped():
    app = _app()
    _run(app, cycles=5)
    estimate = app.estimator.update(10.08)
    n = len(app.world.all_tracks)
    # Captured 5 s before the oldest buffered pose sample:
    app._update_world([_observation(5.0)], estimate, 10.08)
    assert len(app.world.all_tracks) == n
    assert sum(app.projection_drops.values()) == 1
