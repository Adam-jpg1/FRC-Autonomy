"""Jetson/RobotTracks: versioned obstacle message for the roboRIO (Phase 2E)."""

import math

from frc_perception.config import AppConfig, JetsonOutputConfig
from frc_perception.types import Pose2d
from frc_perception.goal_output import (
    ROBOT_TRACKS_STRIDE, ROBOT_TRACKS_VERSION, GoalOutputBuilder, GoalRequest,
    RobotTrackRow, decode_robot_tracks, encode_robot_tracks)
from frc_perception.nt_io import jetson_output_topics, jetson_outputs_message


def _row(i=7, **kw):
    base = dict(track_id=i, x=5.0, y=3.0, vx=1.0, vy=-0.5, radius_m=0.7, age_s=0.12,
                sigma_m=0.2, velocity_valid=True, partial=False)
    base.update(kw)
    return RobotTrackRow(**base)


def test_layout_header_and_roundtrip():
    flat = encode_robot_tracks([_row(1), _row(2, x=6.0, velocity_valid=False, partial=True)])
    assert flat[:3] == [ROBOT_TRACKS_VERSION, ROBOT_TRACKS_STRIDE, 2]
    assert len(flat) == 3 + 2 * ROBOT_TRACKS_STRIDE
    rows = decode_robot_tracks(flat)
    assert [r.track_id for r in rows] == [1, 2]
    assert rows[1].x == 6.0 and not rows[1].velocity_valid and rows[1].partial
    # Invalid velocity is published as zero so a reader that ignores flags is safe.
    assert rows[1].vx == 0.0 and rows[1].vy == 0.0


def test_non_finite_rows_are_dropped_and_count_matches():
    flat = encode_robot_tracks([_row(1), _row(2, x=math.nan), _row(3, radius_m=0.0)])
    assert flat[2] == 1 and len(flat) == 3 + ROBOT_TRACKS_STRIDE


def test_decode_rejects_bad_header():
    assert decode_robot_tracks([2, ROBOT_TRACKS_STRIDE, 0]) is None
    assert decode_robot_tracks([1, ROBOT_TRACKS_STRIDE, 2]) is None  # truncated
    assert decode_robot_tracks([]) is None


def test_builder_publishes_tracks_with_heartbeat():
    b = GoalOutputBuilder(JetsonOutputConfig(), field_size=(16.54, 8.07))
    req = GoalRequest(pose_valid=False, robot=Pose2d(1, 1, 0), target=None,
                      robots=[(5.0, 3.0, 0.7)], tracks=[_row(4)])
    payload = b.update(req, 0.0).as_payload()
    assert payload["robots"] == [5.0, 3.0, 0.7]  # legacy array unchanged
    assert decode_robot_tracks(payload["robot_tracks"])[0].track_id == 4


def test_topics_and_message_carry_tracks():
    cfg = JetsonOutputConfig()
    assert cfg.publish_robot_tracks
    topics = jetson_output_topics(cfg)
    assert topics["robot_tracks"] == "/Jetson/RobotTracks"
    msg = jetson_outputs_message({"heartbeat": 3, "robot_tracks": encode_robot_tracks([_row()])}, cfg)
    assert msg["robot_tracks"][:3] == [1, ROBOT_TRACKS_STRIDE, 1]
    cfg.publish_robot_tracks = False
    assert "robot_tracks" not in jetson_output_topics(cfg)
    assert "robot_tracks" not in jetson_outputs_message({"robot_tracks": [1, 9, 0]}, cfg)


def test_app_rows_use_track_age_and_prediction_sigma():
    from frc_perception.app import robot_track_rows
    from frc_perception.prediction import prediction_radius
    from frc_perception.types import ObjectRole, Track

    cfg = AppConfig()
    t = Track(track_id=9, class_name="robot", role=ObjectRole.UNKNOWN, x=4.0, y=2.0,
              vx=0.5, vy=0.0, last_seen=10.0, velocity_valid=True, kind="robot")
    t.radius_m = 0.66
    t.velocity_sigma = 0.3
    rows = robot_track_rows([t], 10.25, cfg, default_radius=0.6)
    assert len(rows) == 1
    r = rows[0]
    assert r.track_id == 9 and abs(r.age_s - 0.25) < 1e-9 and r.radius_m == 0.66
    # Position is the LAST OBSERVED centre; the reader extrapolates with age.
    assert r.x == 4.0
    assert abs(r.sigma_m - prediction_radius(0.25, 0.3, cfg.prediction)) < 1e-9


def test_decision_snapshot_records_what_the_roborio_receives(tmp_path):
    """Inspector layer: robot uncertainty and held state, per cycle."""
    from frc_perception.app import PerceptionApp
    from frc_perception.config import CameraConfig, NetworkTablesConfig
    from frc_perception.prediction import predict
    from frc_perception.sim import ScriptedNT
    from frc_perception.types import DesiredMotion, FieldObservation, LocalizationSource, ObjectRole, PoseEstimate

    cfg = AppConfig(networktables=NetworkTablesConfig(server_override="127.0.0.1"))
    cfg.cameras = [CameraConfig(name="cam0", enabled=False)]
    cfg.logging.decision_log_enabled = False
    cfg.field_data.field_geometry_path = str(tmp_path / "none.json")
    app = PerceptionApp(cfg, nt=ScriptedNT())
    t = 0.0
    while t < 1.0:
        app.world.update([FieldObservation("cam0", t, "robot", ObjectRole.UNKNOWN, 0.9, 7.3, 3.8, 2.0,
                                           extent_radius_m=0.66)], t)
        t += 1 / 30
    later = t + cfg.world_model.expire_timeout_robot_s + 1.0
    app.world.update([], later)
    pose = PoseEstimate(Pose2d(5, 4, 0), True, LocalizationSource.EXTERNAL, later)
    snap = app.snapshot({}, pose, DesiredMotion(), later)
    robot, = [tr for tr in snap["tracks"] if tr["kind"] == "robot"]
    assert robot["held"] is True
    track, = app.world.collision_robots(later)
    for h, x, y, r in robot["uncertainty"]:
        q = predict(track, later + h, cfg.prediction)
        assert (x, y, r) == (q.x, q.y, q.radius_m)
