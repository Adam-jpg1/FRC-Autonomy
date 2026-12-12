"""K10/K11: the Jetson's goal output for the team's Autopilot (Option A).

Topics (all names from config):
  Jetson/Goal       Pose2d struct (blue-origin field frame)
  Jetson/GoalValid  bool
  Jetson/GoalReason string
  Jetson/Heartbeat  int, every cycle
  Jetson/Robots     double[] [x0, y0, r0, x1, y1, r1, ...]

K11: Autopilot stops precisely when within 0.75 m, so a fuel goal is
published ``drive_through_m`` PAST the pocket along the approach, clamped to
the field and out of navgrid-blocked cells, and only re-published when it
moves more than ``goal_update_threshold_m`` or becomes invalid.
"""

import math
import struct

import pytest

from frc_perception.config import JetsonOutputConfig
from frc_perception.goal_output import GoalOutputBuilder, GoalRequest
from frc_perception.navgrid import NavGrid
from frc_perception.nt_structs import decode_pose2d, encode_pose2d
from frc_perception.types import Pose2d

FIELD = (16.54, 8.07)


def _builder(**kw):
    return GoalOutputBuilder(JetsonOutputConfig(**kw), field_size=FIELD, robot_radius_m=0.6)


def _req(target, approach_from, valid=True, **kw):
    return GoalRequest(pose_valid=valid, robot=Pose2d(*approach_from, 0.0),
                       target=target, approach_from=approach_from, kind="fuel_pocket", **kw)


def test_config_defaults_and_topic_names():
    cfg = JetsonOutputConfig()
    assert cfg.topic_goal == "Jetson/Goal"
    assert cfg.topic_goal_valid == "Jetson/GoalValid"
    assert cfg.topic_goal_reason == "Jetson/GoalReason"
    assert cfg.topic_heartbeat == "Jetson/Heartbeat"
    assert cfg.topic_robots == "Jetson/Robots"
    assert cfg.drive_through_m == 0.5
    assert cfg.goal_update_threshold_m == 0.5
    for name in (cfg.topic_goal, cfg.topic_robots):
        assert not name.startswith("Vision/")  # the team owns no root Vision table


def test_goal_is_driven_through_past_the_pocket_and_faces_the_approach():
    b = _builder()
    out = b.update(_req((8.0, 4.0), (5.0, 4.0)), now=1.0)
    assert out.valid and out.changed
    assert out.goal.x == pytest.approx(8.5) and out.goal.y == pytest.approx(4.0)
    assert out.goal.theta == pytest.approx(0.0)  # front intake faces the fuel
    # diagonal approach
    b = _builder()
    out = b.update(_req((8.0, 4.0), (5.0, 1.0)), now=1.0)
    d = 0.5 / math.sqrt(2)
    assert (out.goal.x, out.goal.y) == pytest.approx((8.0 + d, 4.0 + d))
    assert out.goal.theta == pytest.approx(math.pi / 4)


def test_goal_is_clamped_inside_the_field():
    b = _builder()
    out = b.update(_req((16.2, 4.0), (12.0, 4.0)), now=1.0)
    assert out.valid
    assert out.goal.x <= FIELD[0] - 0.6 + 1e-9  # bumper stays on the carpet


def test_goal_is_pulled_back_out_of_a_blocked_navgrid_cell():
    grid = NavGrid.from_dict({
        "field_size": {"x": 16.54, "y": 8.07}, "nodeSizeMeters": 0.5,
        "grid": [[c in (17, 18) for c in range(34)] for _ in range(17)],
    })
    b = GoalOutputBuilder(JetsonOutputConfig(), field_size=FIELD, robot_radius_m=0.6, navgrid=grid)
    # pocket at x=8.4 (free); 0.5 m past it is x=8.9 -> cell 17 (blocked: 8.5..9.0)
    out = b.update(_req((8.4, 4.0), (5.0, 4.0)), now=1.0)
    assert out.valid
    assert not grid.blocked_at(out.goal.x, out.goal.y)
    assert 8.4 <= out.goal.x < 8.5
    # pocket itself inside a blocked cell -> invalid, says why
    b2 = GoalOutputBuilder(JetsonOutputConfig(), field_size=FIELD, robot_radius_m=0.6, navgrid=grid)
    out = b2.update(_req((8.7, 4.0), (5.0, 4.0)), now=1.0)
    assert not out.valid and "blocked" in out.reason


def test_goal_is_republished_only_when_it_moves_more_than_the_threshold():
    b = _builder()
    first = b.update(_req((8.0, 4.0), (5.0, 4.0)), now=1.0)
    assert first.changed
    # robot drives closer; the pocket estimate wobbles 0.2 m
    again = b.update(_req((8.2, 4.1), (6.0, 4.0)), now=1.1)
    assert not again.changed
    assert (again.goal.x, again.goal.y) == (first.goal.x, first.goal.y)
    # a different pocket 2 m away
    moved = b.update(_req((8.0, 6.0), (6.0, 4.0)), now=1.2)
    assert moved.changed and moved.goal.y > 6.0


def test_invalid_then_valid_republishes_even_at_the_same_spot():
    b = _builder()
    b.update(_req((8.0, 4.0), (5.0, 4.0)), now=1.0)
    lost = b.update(_req((8.0, 4.0), (5.0, 4.0), valid=False), now=1.1)
    assert not lost.valid and lost.changed and "pose" in lost.reason
    back = b.update(_req((8.0, 4.0), (5.0, 4.0)), now=1.2)
    assert back.valid and back.changed


def test_no_target_is_invalid_with_the_navigator_reason():
    b = _builder()
    out = b.update(GoalRequest(pose_valid=True, robot=Pose2d(3, 3, 0), target=None,
                               reason="no fuel seen"), now=1.0)
    assert not out.valid and out.reason == "no fuel seen"


def test_explicit_goal_pose_is_published_as_is_with_its_heading():
    b = _builder()
    out = b.update(GoalRequest(pose_valid=True, robot=Pose2d(3, 3, 0), target=(5.0, 5.0),
                               kind="goal", final_heading=1.2, reason="drive to score"), now=1.0)
    assert out.valid and (out.goal.x, out.goal.y, out.goal.theta) == pytest.approx((5.0, 5.0, 1.2))


def test_heartbeat_advances_every_cycle_and_robots_are_flattened():
    b = _builder()
    beats = [b.update(GoalRequest(pose_valid=False, robot=Pose2d(), target=None,
                                  robots=[(1.0, 2.0, 0.55), (3.0, 4.0, 0.6)]), now=i).heartbeat
             for i in range(3)]
    assert beats == [1, 2, 3]
    out = b.update(GoalRequest(pose_valid=False, robot=Pose2d(), target=None,
                               robots=[(1.0, 2.0, 0.55), (3.0, 4.0, 0.6)]), now=4)
    assert out.robots == [1.0, 2.0, 0.55, 3.0, 4.0, 0.6]


def test_payload_goal_is_a_pose2d_struct():
    b = _builder()
    out = b.update(_req((8.0, 4.0), (5.0, 4.0)), now=1.0)
    p = out.as_payload()
    raw = p["goal_struct"]
    assert isinstance(raw, (bytes, bytearray)) and len(raw) == 24
    assert struct.unpack("<ddd", raw) == pytest.approx((8.5, 4.0, 0.0))
    assert decode_pose2d(raw) == decode_pose2d(encode_pose2d(8.5, 4.0, 0.0))
    assert p["goal_valid"] is True and isinstance(p["heartbeat"], int)
    assert p["goal"] == pytest.approx([8.5, 4.0, 0.0])


def test_simulated_backend_records_the_outputs():
    from frc_perception.nt_io import SimulatedNT

    nt = SimulatedNT()
    b = _builder()
    out = b.update(_req((8.0, 4.0), (5.0, 4.0)), now=1.0)
    nt.publish_jetson_outputs(out.as_payload(), JetsonOutputConfig())
    rec = nt.jetson_outputs
    assert rec["/Jetson/GoalValid"] is True
    assert rec["/Jetson/Heartbeat"] == 1
    assert struct.unpack("<ddd", rec["/Jetson/Goal"]) == pytest.approx((8.5, 4.0, 0.0))


def test_bridge_message_carries_topics_and_the_goal_without_bytes():
    from frc_perception.nt_io import jetson_outputs_message

    out = _builder().update(_req((8.0, 4.0), (5.0, 4.0)), now=1.0)
    msg = jetson_outputs_message(out.as_payload(), JetsonOutputConfig())
    import json

    json.dumps(msg)  # JSON-safe: no raw bytes on the wire
    assert msg["topics"]["goal"] == "/Jetson/Goal"
    assert msg["goal"] == pytest.approx([8.5, 4.0, 0.0])


def _app(profile="frc_7447", tmp_dir=None):
    """frc_7447 with a navgrid, built here so the test does not depend on
    the git-ignored copy scripts/sync_navgrid.py writes (CI has none).
    The goal output is authorized by a loaded navgrid (goal_authorization)."""
    import json
    import tempfile
    from frc_perception.app import PerceptionApp
    from frc_perception.config import load_config
    from frc_perception.nt_io import SimulatedNT

    cfg = load_config(profile)
    tmp_dir = tmp_dir or tempfile.mkdtemp()
    path = f"{tmp_dir}/navgrid.json"
    with open(path, "w") as f:   # 56 x 27 open cells of 0.3 m, like the team's file
        json.dump({"field_size": {"x": 16.54, "y": 8.07}, "nodeSizeMeters": 0.3,
                   "grid": [[False] * 56 for _ in range(27)]}, f)
    cfg.navigation.navgrid_path = path
    return PerceptionApp(cfg, nt=SimulatedNT(pose_stream=True))


class _Target:
    def __init__(self, x, y, kind="fuel_pocket", final_heading=None):
        self.x, self.y, self.kind, self.final_heading = x, y, kind, final_heading


class _Active:
    def __init__(self, target, path):
        self.target, self.path = target, path


def test_app_publishes_the_navigator_target_as_a_drive_through_goal():
    from frc_perception.types import DesiredMotion, LocalizationSource, PoseEstimate

    app = _app()
    app.navigator.active = _Active(_Target(8.0, 4.0), [(5.0, 4.0), (7.0, 4.0), (8.0, 4.0)])
    est = PoseEstimate(pose=Pose2d(5.0, 4.0, 0.0), valid=True, source=LocalizationSource.EXTERNAL,
                       timestamp=1.0)
    app._publish_goal(est, DesiredMotion(1.0, 0.0, 0.0, reason="fuel pocket"), 1.0)
    out = app.goal_output
    assert out.valid, out.reason
    assert (out.goal.x, out.goal.y) == pytest.approx((8.5, 4.0))
    assert app.nt.jetson_outputs["/Jetson/GoalValid"] is True
    beat = app.nt.jetson_outputs["/Jetson/Heartbeat"]
    app._publish_goal(est, DesiredMotion(1.0, 0.0, 0.0, reason="fuel pocket"), 1.02)
    assert app.nt.jetson_outputs["/Jetson/Heartbeat"] == beat + 1


def test_app_goal_is_invalid_while_the_pose_is_invalid_or_recovering():
    from frc_perception.types import DesiredMotion, LocalizationSource, PoseEstimate

    app = _app()
    app.navigator.active = _Active(_Target(8.0, 4.0), [(5.0, 4.0), (8.0, 4.0)])
    bad = PoseEstimate(pose=Pose2d(5.0, 4.0, 0.0), valid=False, source=LocalizationSource.NONE,
                       timestamp=1.0, invalid_reason="stale")
    app._publish_goal(bad, DesiredMotion.stopped("pose invalid"), 1.0)
    assert not app.goal_output.valid
    assert app.nt.jetson_outputs["/Jetson/GoalValid"] is False
    rec = PoseEstimate(pose=Pose2d(5.0, 4.0, 0.0), valid=True, source=LocalizationSource.EXTERNAL,
                       timestamp=1.0)
    rec.recovery_state = "recovering"
    app._publish_goal(rec, DesiredMotion.stopped("recovering"), 1.1)
    assert not app.goal_output.valid and "recover" in app.goal_output.reason


def test_goal_authorization_follows_the_team_navgrid():
    """PathPlanner routes with the team's navgrid, so a loaded navgrid
    authorizes the GOAL output even though the Jetson's own perimeter-only
    geometry file is unverified.  Without a navgrid it does not."""
    app = _app()
    if app.geometry is None or app.geometry.navgrid is None:
        pytest.skip("team navgrid not synced (scripts/sync_navgrid.py)")
    assert app.goal_authorization()["authorized"]
    assert not app.motion_authorization()["authorized"]  # the Jetson still never drives on it
    app.geometry.navgrid = None
    auth = app.goal_authorization()
    assert not auth["authorized"] and auth["stop_reason"] == "geometry_unverified"
