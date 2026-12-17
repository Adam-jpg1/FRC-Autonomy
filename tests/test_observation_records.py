"""Per-observation diagnostic records (evidence for perception debugging)."""

import math

from frc_perception.types import ObjectRole, RobotObservation

from test_timing import feed_turn, timing_app


def _obs(t, xr, yr, seq, cls="robot", box=None):
    return RobotObservation(camera_id="cam0", timestamp=t, class_name=cls,
                            role=ObjectRole.UNKNOWN if cls == "robot" else ObjectRole.GAME_PIECE,
                            confidence=0.8, x_robot_m=xr, y_robot_m=yr, range_m=math.hypot(xr, yr),
                            bearing_rad=math.atan2(yr, xr), quality=1.0, frame_sequence=seq,
                            visible_x_robot_m=xr - 0.4, visible_y_robot_m=yr, box=box)


def test_records_carry_box_times_and_projection_pose():
    app = timing_app()
    estimate = feed_turn(app.estimator, 0.0, 1.0)
    app._update_world([_obs(0.6, 2.0, 0.0, 60, box=(10.0, 20.0, 110.0, 80.0))], estimate, 1.0)
    recs = app.observation_records
    assert len(recs) == 1
    r = recs[0]
    assert r["camera"] == "cam0" and r["seq"] == 60 and r["class"] == "robot"
    assert r["timestamp"] == 0.6 and r["confidence"] == 0.8
    assert r["box"] == [10.0, 20.0, 110.0, 80.0]
    assert r["robot_xy"] == [2.0, 0.0] and r["visible_robot_xy"] == [1.6, 0.0]
    pose, _ = app.estimator.pose_at(0.6)
    assert r["projection_pose"] == [pose.x, pose.y, pose.theta]
    assert r["drop_reason"] == ""
    assert r["field_xy"] is not None
    # No track existed before this observation.
    assert r["prior_track"] is None


def test_second_observation_reports_residual_to_its_prior_track():
    app = timing_app()
    estimate = feed_turn(app.estimator, 0.0, 1.0)
    app._update_world([_obs(0.6, 2.0, 0.0, 60)], estimate, 1.0)
    first = app.observation_records[0]["field_xy"]
    pose6, _ = app.estimator.pose_at(0.6)
    pose7, _ = app.estimator.pose_at(0.7)
    # Same field point, re-expressed in the robot frame at 0.7.
    dx, dy = first[0] - pose7.x, first[1] - pose7.y
    c, s = math.cos(-pose7.theta), math.sin(-pose7.theta)
    app._update_world([_obs(0.7, c * dx - s * dy, s * dx + c * dy, 70)], estimate, 1.0)
    r = app.observation_records[0]
    assert r["prior_track"] is not None
    assert r["prior_track"]["residual_m"] < 1e-6
    assert "id" in r["prior_track"]


def test_dropped_observation_is_recorded_with_its_reason():
    app = timing_app()
    estimate = feed_turn(app.estimator, 0.0, 1.0)
    app._update_world([_obs(-5.0, 1.0, 0.0, 1)], estimate, 1.0)
    r = app.observation_records[0]
    assert r["drop_reason"] == "before_history" and r["field_xy"] is None


def test_records_are_bounded_and_can_be_disabled():
    app = timing_app()
    app.cfg.logging.observation_records_max = 2
    estimate = feed_turn(app.estimator, 0.0, 1.0)
    app._update_world([_obs(0.6, 2.0, float(k), 60 + k, cls="fuel") for k in range(5)], estimate, 1.0)
    assert len(app.observation_records) == 2
    app.cfg.logging.observation_records_max = 0
    app._update_world([_obs(0.7, 2.0, 0.0, 70)], estimate, 1.0)
    assert app.observation_records == []
