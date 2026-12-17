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
    # Requirement changed by the first closed loop (FUEL against a HUB sits
    # in a blocked cell, yet the front intake reaches it): a pocket inside a
    # blocked cell but within intake reach of free floor is approached from
    # that free edge, facing it ...
    b2 = GoalOutputBuilder(JetsonOutputConfig(), field_size=FIELD, robot_radius_m=0.6, navgrid=grid)
    out = b2.update(_req((8.7, 4.0), (5.0, 4.0)), now=1.0)
    assert out.valid, out.reason
    assert not grid.blocked_at(out.goal.x, out.goal.y)
    assert 8.7 - out.goal.x <= JetsonOutputConfig().blocked_target_reach_m + 1e-9
    assert out.goal.theta == pytest.approx(0.0)
    # ... but one deeper than the reach is still invalid, and says why.
    deep = NavGrid.from_dict({
        "field_size": {"x": 16.54, "y": 8.07}, "nodeSizeMeters": 0.5,
        "grid": [[c in (17, 18, 19) for c in range(34)] for _ in range(17)],
    })
    b3 = GoalOutputBuilder(JetsonOutputConfig(), field_size=FIELD, robot_radius_m=0.6, navgrid=deep)
    out = b3.update(_req((9.6, 4.0), (5.0, 4.0)), now=1.0)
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


# -- search: turn in place through Autopilot (found by the first closed loop) --


def _search_req(theta, direction=1, valid=True):
    return GoalRequest(pose_valid=valid, robot=Pose2d(11.0, 0.9, theta), target=None,
                       kind="search_turn", search_direction=direction,
                       reason="no fuel known; rotating in place to search")


def test_search_publishes_a_turn_in_place_goal_at_the_robot():
    b = _builder(search_turn_step_deg=60.0)
    out = b.update(_search_req(0.0, +1), 1.0)
    assert out.valid, out.reason
    assert (out.goal.x, out.goal.y) == pytest.approx((11.0, 0.9))
    assert out.goal.theta == pytest.approx(math.radians(60.0))
    assert "search" in out.reason


def test_search_goal_is_held_until_reached_then_steps_on():
    b = _builder(search_turn_step_deg=60.0, search_turn_reached_deg=10.0)
    first = b.update(_search_req(0.0, -1), 1.0).goal
    assert first.theta == pytest.approx(math.radians(-60.0))
    held = b.update(_search_req(math.radians(-30.0), -1), 1.1)
    assert not held.changed and held.goal.theta == pytest.approx(first.theta)
    stepped = b.update(_search_req(math.radians(-55.0), -1), 1.2)
    assert stepped.changed
    assert stepped.goal.theta == pytest.approx(math.radians(-115.0))


def test_search_goal_wraps_across_pi():
    b = _builder(search_turn_step_deg=60.0)
    out = b.update(_search_req(math.radians(170.0), +1), 1.0)
    assert out.goal.theta == pytest.approx(math.radians(-130.0))


def test_search_is_invalid_while_the_pose_is_invalid():
    b = _builder()
    assert not b.update(_search_req(0.0, +1, valid=False), 1.0).valid


def test_app_turns_a_stationary_search_into_a_turn_goal_with_the_real_reason():
    """Closed-loop finding: with no fuel in view the navigator searches in
    place; the goal used to go invalid (Autopilot idle, robot stuck) and the
    reason was the Jetson's own drive authorization, not the navigator's."""
    from frc_perception.types import DesiredMotion, LocalizationSource, PoseEstimate

    app = _app()
    app.navigator.active = None
    est = PoseEstimate(pose=Pose2d(11.0, 0.9, 0.0), valid=True, source=LocalizationSource.EXTERNAL,
                       timestamp=1.0)
    searching = DesiredMotion(0.0, 0.0, 0.8, reason="no fuel known; rotating in place to search",
                              stop_reason="searching_in_place")
    held = app._authorize(searching)  # the Jetson itself may not drive here
    assert held.hard_stop
    app._publish_goal(est, searching, 1.0)
    out = app.goal_output
    assert out.valid, out.reason
    assert (out.goal.x, out.goal.y) == pytest.approx((11.0, 0.9))
    assert out.goal.theta > 0.5  # turning left, as the navigator asked
    assert "not authorized" not in out.reason and "search" in out.reason


def test_blocked_search_cannot_publish_a_drive_goal():
    from frc_perception.types import DesiredMotion, LocalizationSource, PoseEstimate
    app = _app()
    app.navigator.active = _Active(_Target(8., 4., "search_point"), [(5., 4.), (8., 4.)])
    est = PoseEstimate(pose=Pose2d(5., 4., 0.), valid=True,
                       source=LocalizationSource.EXTERNAL, timestamp=1.)
    motion = DesiredMotion.stopped("search move blocked inside stopping distance",
                                   "imminent_collision")
    assert motion.hard_stop
    app._publish_goal(est, motion, 1.)
    assert app.nt.jetson_outputs["/Jetson/GoalValid"] is False


def test_search_limiter_and_navigation_exception_veto_the_active_plan(monkeypatch):
    from frc_perception.types import LocalizationSource, PoseEstimate
    app = _app()
    est = PoseEstimate(Pose2d(5, 4, 0), True, LocalizationSource.EXTERNAL, 1.)
    monkeypatch.setattr(app.estimator, "update", lambda now: est)
    app.navigator.cfg.search_point_field = (8., 4.)
    monkeypatch.setattr(app.detector, "healthy", lambda: True)
    app._last_object_capture = 1.
    limit = app.navigator._limit
    monkeypatch.setattr(app.navigator, "_limit", lambda *args: (None, None, None))
    app.step(1.)
    assert app.navigator.active.target.kind == "search_point"
    assert not app.nt.jetson_outputs["/Jetson/GoalValid"]
    monkeypatch.setattr(app.navigator, "_limit", limit)
    app.step(1.04)
    assert app.nt.jetson_outputs["/Jetson/GoalValid"]

    app.step(1.6)
    assert not app.nt.jetson_outputs["/Jetson/GoalValid"]
    app._last_object_capture = 1.61

    def fail(*args):
        raise RuntimeError("navigation failure")
    monkeypatch.setattr(app.navigator, "plan", fail)
    app.step(1.64)
    assert not app.nt.jetson_outputs["/Jetson/GoalValid"]


@pytest.mark.parametrize("change", ["heading", "kind", "target_key"])
def test_goal_hold_respects_new_decision_at_same_location(change):
    from dataclasses import replace
    req = GoalRequest(True, Pose2d(3, 2, 0), (4, 2), kind="goal", final_heading=0, target_key="a")
    b = _builder()
    b.update(req, 1.)
    delta = {"heading": {"final_heading": 1.}, "kind": {"kind": "viewpoint"},
             "target_key": {"target_key": "b"}}[change]
    assert b.update(replace(req, **delta), 1.04).changed


def test_viewpoint_and_disappeared_target_cannot_reuse_previous_goal():
    from frc_perception.types import DesiredMotion, PoseEstimate, LocalizationSource
    app = _app()
    est = PoseEstimate(Pose2d(5., 4., 0.), True, LocalizationSource.EXTERNAL, 1.)
    app.navigator.active = _Active(_Target(8., 4., "viewpoint"), [(5., 4.), (8., 4.)])
    app._publish_goal(est, DesiredMotion(1., 0., 0.), 1.)
    assert app.goal_output.valid
    app._publish_goal(est, DesiredMotion.stopped("blocked", "imminent_collision"), 1.03)
    assert not app.goal_output.valid
    app.navigator.active = None
    app._publish_goal(est, DesiredMotion(1., 0., 0.), 1.06)
    assert not app.goal_output.valid


def test_optional_search_anchor_limited_by_java_tolerance():
    from dataclasses import replace
    b = _builder()
    b.cfg.turn_anchor_m = .04
    turn = _search_req(0., 1)
    b.update(turn, 0.)
    moved = replace(turn, robot=Pose2d(11.03,.9,.1))
    assert not b.update(moved, .04).changed
    assert b.update(replace(turn, robot=Pose2d(11.06,.9,.1)), .08).changed
    assert not b.update(replace(turn, pose_valid=False), .09).valid


@pytest.mark.parametrize("why", ["making_room", "repositioning"])
@pytest.mark.parametrize("stale_active", [False, True])
def test_app_publishes_an_escape_or_reposition_move_without_a_route(why, stale_active):
    """Live crowd finding: 'making room' moves were computed while the
    planner had no route, the goal went invalid ('no target') and the motion
    reference was zeroed, so Java stayed IDLE and the rover never moved."""
    from frc_perception.types import DesiredMotion, LocalizationSource, PoseEstimate

    app = _app()
    app.cfg.jetson_outputs.motion_reference = True
    app.navigator.active = (_Active(_Target(12.0, 6.0), [(5.0, 4.0), (12.0, 6.0)])
                            if stale_active else None)
    est = PoseEstimate(pose=Pose2d(5.0, 4.0, 0.0), valid=True, source=LocalizationSource.EXTERNAL,
                       timestamp=1.0)
    move = DesiredMotion(-0.8, 0.8, 0.0, reason=f"{why}: moving 135 deg", stop_reason=why)
    app._publish_goal(est, move, 1.0)
    out = app.goal_output
    assert out.valid, out.reason
    # the goal lies along the commanded direction, not at the stale target
    dx, dy = out.goal.x - 5.0, out.goal.y - 4.0
    assert dx < -0.3 and dy > 0.3
    packet = app.nt.jetson_outputs.get("/Jetson/MotionReference") or app.nt.jetson_outputs.get("motion")
    payload_motion = app._last_goal_payload["motion"]
    assert payload_motion[3] == pytest.approx(-0.8) and payload_motion[4] == pytest.approx(0.8)


def test_reposition_goal_is_never_published_on_a_hard_stop():
    from frc_perception.types import DesiredMotion, LocalizationSource, PoseEstimate

    app = _app()
    app.navigator.active = None
    est = PoseEstimate(pose=Pose2d(5.0, 4.0, 0.0), valid=True, source=LocalizationSource.EXTERNAL,
                       timestamp=1.0)
    app._publish_goal(est, DesiredMotion.stopped("imminent collision", "imminent_collision"), 1.0)
    assert not app.goal_output.valid


def _strip_grid():
    from frc_perception.navgrid import NavGrid
    cols, rows = 56, 27
    grid = [[(c * 0.3 < 5.99 and 2.6 < r * 0.3 < 5.2) for c in range(cols)] for r in range(rows)]
    return NavGrid.from_dict({"field_size": {"x": 16.8, "y": 8.1}, "nodeSizeMeters": 0.3, "grid": grid})


@pytest.mark.parametrize("motion_reference", [False, True])
def test_reposition_may_slide_along_a_buffer_it_starts_in_only_with_velocity_references(motion_reference):
    """Live parked seeds 1, 4, 6, 8: the rover started 3 cm inside the
    team navgrid's hub buffer with the parked robot on the open side.  Every
    escape ended in the buffer, so the goal was refused and it froze.  With
    velocity references a move no deeper than the start is allowed; with
    PathPlanner endpoints it is not (it would plan to a blocked goal)."""
    b = _builder(motion_reference=motion_reference)
    b.navgrid = _strip_grid()
    robot = Pose2d(5.97, 3.8, 0.0)
    along = GoalRequest(True, robot, (5.97, 3.0), kind="reposition")
    deeper = GoalRequest(True, robot, (5.5, 3.8), kind="reposition")
    assert (b._place(along)[0] is not None) is motion_reference
    assert b._place(deeper)[0] is None
