"""Lost robots, traffic while turning or holding, reachable viewpoints.

Each test pins one finding from the stress suite (tools/stress); the case and
seed are named where it came from.  Synthetic tracks only: these test the
decision logic, not a camera.
"""
from __future__ import annotations

import math

from frc_perception.config import WorldModelConfig, load_config
from frc_perception.field_geometry import NamedPose, parse_field_geometry
from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.types import (FieldObservation, LocalizationSource, ObjectRole, Pose2d, PoseEstimate,
                                  Track)
from frc_perception.world_model import WorldModel


def nav(obstacles=(), goal=(9.0, 2.2), length=10.0, width=5.0):
    cfg = load_config("rover_mono").navigation
    cfg.drive_profile = "differential"
    cfg.opponent_radius_m = 0.35
    geometry = parse_field_geometry({"schema": "frc-field-geometry/1", "id": "t", "verified": True,
                                     "field": {"length_m": length, "width_m": width},
                                     "obstacles": list(obstacles)})
    n = PlanningNavigator(cfg, geometry)
    n.set_goal(NamedPose("goal", goal[0], goal[1], None, 0.15))
    n.set_cameras([(0.0, 0.0, 0.0, math.radians(70.0))], 6.0, 0.5)
    return n, cfg


def est(x, y, th, t):
    return PoseEstimate(Pose2d(x, y, th), True, LocalizationSource.ODOMETRY_ONLY, t, odometry_fresh=True, quality=0.5)


def robot(tid, x, y, last_seen, vx=0.0, vy=0.0, valid=True):
    return Track(tid, "robot", ObjectRole.UNKNOWN, x=x, y=y, vx=vx, vy=vy, last_seen=last_seen,
                 velocity_valid=valid, kind="robot", confidence=0.9, hit_count=30, velocity_sigma=0.02)


# ---------------------------------------------------------------------------- hold guard


def test_a_robot_driving_at_a_stopped_rover_makes_it_move_out_of_the_way():
    # crowded_fuel:geom seed 101: struck while stopped by a robot walking straight at us.
    n, cfg = nav(goal=(9.0, 4.5))
    walls = [robot(1, 4.0, 2.2, 0.0, vx=-0.6)]  # 1.9 m ahead, coming at 0.6 m/s
    m = n.plan(est(2.1, 2.2, 0.0, 0.0), [], walls, 0.0)
    g = n.last_decision.get("hold_guard")
    assert g is not None and g["hold_clearance_m"] < 0.0
    assert m.stop_reason == "making_room", m.reason
    # ...and the move it picks keeps more room than holding would.
    chosen = next(o for o in g["options"] if o["name"] == g["action"])
    assert chosen["clearance_m"] >= g["hold_clearance_m"] + cfg.hold_guard_min_gain_m


def test_a_robot_already_inside_our_margin_does_not_veto_every_escape():
    # cross seed 4 (Phase 2 bench): a stationary robot track 1.05 m beside us
    # put our own start point inside its "static" clearance, so every escape
    # direction -- including straight away from both robots -- was rejected
    # as infeasible and we held while a robot drove into us.  An escape is
    # only infeasible if it goes DEEPER into static clearance than we are now.
    for profile in ("holonomic", "differential"):
        n, cfg = nav(goal=(9.0, 4.5))
        n.drive_profile = cfg.drive_profile = profile
        cfg.opponent_radius_m = 0.7   # the radius live robot tracks carry
        tracks = [robot(1, 4.9, 2.2, 0.0, vx=-0.6),   # 1.9 m ahead, coming at us
                  robot(2, 3.0, 3.25, 0.0)]           # parked beside us, inside our margin
        m = n.plan(est(3.0, 2.2, 0.0, 0.0), [], tracks, 0.0)
        g = n.last_decision.get("hold_guard")
        assert g is not None and g["hold_clearance_m"] < 0.0, profile
        assert m.stop_reason == "making_room", (profile, m.reason)
        chosen = next(o for o in g["options"] if o["name"] == g["action"])
        assert chosen["feasible"]
        # it never drives toward the parked robot
        assert not ("90 deg" in chosen["name"] and "270" not in chosen["name"]), chosen


def test_holding_is_kept_when_traffic_passes_clear():
    # turn_traffic:finish_turn: a robot crossing 2 m away must not trigger a move.
    n, cfg = nav()
    passing = [robot(1, 4.1, 4.6, 0.0, vy=-1.2)]
    pose = est(2.0, 2.2, math.pi, 0.0)  # facing away: turning in place first
    m = n.plan(pose, [], passing, 0.0)
    assert m.stop_reason != "making_room", m.reason


def test_the_guard_never_overrides_a_safety_inhibit():
    n, cfg = nav()
    walls = [robot(1, 3.0, 2.2, 0.0, vx=-0.8)]
    bad = PoseEstimate(Pose2d(2.1, 2.2, 0.0), False, LocalizationSource.ODOMETRY_ONLY, 0.0)
    m = n.plan(bad, [], walls, 0.0)
    assert m.vx_mps == 0.0 and m.vy_mps == 0.0
    assert m.stop_reason != "making_room"


def test_a_re_detected_robot_keeps_its_last_velocity_until_a_new_one_is_confident():
    # turn_traffic:approach seed 2: on re-detection the tracker's velocity was
    # reset; the guard forgot the robot was driving at us.
    n, cfg = nav(goal=(9.0, 4.5))
    n.plan(est(2.1, 2.2, 0.0, 0.0), [], [robot(1, 4.0, 2.2, 0.0, vx=-0.6)], 0.0)
    again = robot(1, 3.7, 2.2, 0.5, valid=False)
    n.plan(est(2.1, 2.2, 0.0, 0.5), [], [again], 0.5)
    g = n.last_decision.get("hold_guard")
    assert g is not None and 1 in g["robots"]


# ---------------------------------------------------------------------------- search direction


def test_search_rotation_turns_toward_the_robot_we_are_looking_for():
    # crowded_fuel:geom seed 101: a fixed +omega search spin undid the look turn.
    n, cfg = nav()
    n._look = {"track_id": 7, "facing_since": None}
    n._hold_ctx = (Pose2d(2.0, 2.2, 0.0), [robot(7, 3.0, 1.0, -1.0)], 0.0)
    omega, toward = n._search_direction(Pose2d(2.0, 2.2, 0.0), 1.0, 0.0)
    assert toward == 7 and omega < 0.0  # it is to our right
    n._look = None
    assert n._search_direction(Pose2d(2.0, 2.2, 0.0), 1.0, 0.0) == (1.0, None)


# ---------------------------------------------------------------------------- seen-empty


def _world_with_robot(x, y, vx=0.0):
    model = WorldModel(WorldModelConfig(min_hits_to_confirm=1, expire_timeout_robot_s=6.0))
    for i in range(6):
        t = i * 0.05
        model.update([FieldObservation("cam0", t, "robot", ObjectRole.UNKNOWN, 0.9, x + vx * t, y, 3.0)], t)
    return model


def test_a_robot_behind_a_wall_is_not_cleared_as_seen_empty():
    model = _world_with_robot(5.0, 2.0)
    blocked = lambda cx, cy, px, py, tid: True  # noqa: E731
    assert model.clear_seen_empty([(2.0, 2.0, 0.0, math.radians(70))], 3.0, blocked) == []
    assert model.clear_seen_empty([(2.0, 2.0, 0.0, math.radians(70))], 3.0) != []


def test_a_moving_robot_past_its_prediction_horizon_is_not_cleared():
    # turn_traffic:approach seed 2: the capped prediction stopped while the
    # robot kept driving just outside the view; it was deleted as "seen empty".
    model = _world_with_robot(5.0, 2.0, vx=-0.6)
    track = model.all_tracks[0]
    assert track.velocity_valid
    late = track.last_seen + model.cfg.max_prediction_horizon_s + 0.5
    # Looking straight at where the capped prediction would be.
    px, py = track.predict(late, model.cfg.max_prediction_horizon_s)
    assert model.clear_seen_empty([(px - 2.0, py, 0.0, math.radians(70))], late) == []


# ---------------------------------------------------------------------------- reachable viewpoint

BARRIER = [{"name": "barrier", "type": "rect", "x_min": 5.0, "y_min": 1.85, "x_max": 5.6, "y_max": 4.15}]


def gap_nav():
    return nav(obstacles=BARRIER, goal=(11.0, 0.92), length=12.0, width=6.0)


def test_no_route_because_of_an_unseen_robot_drives_to_a_viewpoint_that_can_see_it():
    # trap:top_opens: waited 4.7 s for a track to expire that the camera
    # could not see from where we waited (6 m away, past the 5 m clear range).
    n, cfg = gap_nav()
    bottom = robot(1, 5.3, 0.92, 9.9)       # visible, parked in the bottom gap
    top = robot(2, 5.3, 5.08, 9.3)          # left view 0.7 s ago, last seen in the top gap
    m = n.plan(est(1.05, 0.95, 0.47, 10.0), [], [bottom, top], 10.0)
    vp = n.last_decision.get("viewpoint")
    assert vp is not None and vp["track_id"] == 2, vp
    assert m.stop_reason == "viewpoint", m.reason
    xy = vp["options"][-1]["xy"]
    # The chosen spot can really observe the disputed position.
    assert math.hypot(xy[0] - 5.3, xy[1] - 5.08) <= cfg.viewpoint_range_m + 1e-6
    assert not n.line_of_sight_blocked(xy[0], xy[1], 5.3, 5.08, 2)


def test_waiting_is_kept_when_the_track_is_about_to_expire_anyway():
    n, cfg = gap_nav()
    bottom = robot(1, 5.3, 0.92, 9.9)
    top = robot(2, 5.3, 5.08, 4.3)          # expires in 0.3 s
    m = n.plan(est(1.05, 0.95, 0.47, 10.0), [], [bottom, top], 10.0)
    assert m.stop_reason == "no_route"
    assert "waiting" in n.last_decision["viewpoint"]["why"]


def test_no_viewpoint_when_the_blockers_are_all_in_view():
    n, cfg = gap_nav()
    m = n.plan(est(1.05, 0.95, 0.47, 10.0), [], [robot(1, 5.3, 0.92, 10.0), robot(2, 5.3, 5.08, 10.0)], 10.0)
    assert m.stop_reason == "no_route"
    assert "viewpoint" not in n.last_decision or n.last_decision["viewpoint"].get("chosen") == "wait"


def test_line_of_sight_through_a_mapped_structure_is_blocked():
    n, cfg = gap_nav()
    assert n.line_of_sight_blocked(4.0, 3.0, 6.5, 3.0)       # through the barrier
    assert not n.line_of_sight_blocked(4.0, 5.0, 6.5, 5.0)   # over the top of it


def test_an_escape_never_goes_deeper_into_a_wall_we_already_touch():
    # Relative feasibility must not let an escape drive further into a wall:
    # rover against the +y wall, robot driving at it along the wall.
    n, cfg = nav(goal=(9.0, 2.0), width=5.0)
    n.drive_profile = cfg.drive_profile = "holonomic"
    m = n.plan(est(3.0, 4.75, 0.0, 0.0), [], [robot(1, 4.9, 4.75, 0.0, vx=-0.6)], 0.0)
    g = n.last_decision.get("hold_guard")
    assert g is not None
    for o in g["options"]:
        if o["name"] in ("move 90 deg", "move 45 deg", "move 135 deg"):
            assert not o["feasible"], o
    if m.stop_reason == "making_room":
        assert m.vy_mps <= 1e-6, m


def test_search_rotation_is_not_started_with_a_robot_inside_turning_reach():
    # Crowd bench: most contacts we started while stopped came from rotating
    # in place to search -- a turning rectangle swings its corners outward
    # into a robot parked alongside.  No search turn while a robot's
    # footprint is within our turning reach; hold the heading instead.
    n, cfg = nav(goal=(9.0, 4.5), obstacles=[{"type": "polygon", "points": [[5.5, 0.0], [6.0, 0.0], [6.0, 5.0], [5.5, 5.0]]}])
    cfg.opponent_radius_m = 0.6
    n.set_goal(None)                             # collecting, no fuel known: search
    beside = [robot(1, 3.0, 3.15, 0.0)]          # parked 0.95 m beside us, not moving
    m = n.plan(est(3.0, 2.2, 0.0, 0.0), [], beside, 0.0)
    assert abs(m.omega_radps) < 1e-9, m.reason
    assert m.vx_mps == 0.0 and m.vy_mps == 0.0
    assert "turning reach" in m.reason


def test_search_rotation_still_runs_with_robots_out_of_reach():
    n, cfg = nav(goal=(9.0, 4.5), obstacles=[{"type": "polygon", "points": [[5.5, 0.0], [6.0, 0.0], [6.0, 5.0], [5.5, 5.0]]}])
    cfg.opponent_radius_m = 0.6
    n.set_goal(None)
    far = [robot(1, 3.0, 4.6, 0.0)]
    m = n.plan(est(3.0, 2.2, 0.0, 0.0), [], far, 0.0)
    assert "turning reach" not in m.reason
    assert abs(m.omega_radps) > 0.0, m.reason
