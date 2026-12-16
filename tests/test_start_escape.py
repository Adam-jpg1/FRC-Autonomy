"""A robot's PREDICTED occupancy over our position is not a collision.

Crowd seed 1 (crowd_turn_r2, simulation): robot #2 was last seen 1.03 s
earlier, 1.30 m from our centre and closing at 0.36 m/s.  The planner brought
it to the present (0.90 m) and swept it 1 s ahead as solid circles, so our own
position looked deeply inside an obstacle.  Every candidate was rejected as
``start_in_collision`` -- 3291 rejections in one 30 s trial -- and the rover
only held or edged sideways.  The deep-overlap refusal is for a real
collision or a sensor error; it must be judged on where robots were actually
seen.  A predicted sweep over us is something to get out of: the A* escape
(strictly increasing clearance) already handles that.
"""

import math

from frc_perception.planner import CircleObstacle
from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.types import ObjectRole, Track

from frc_perception.config import load_config

from tests.test_planner import FRC, pose_est


def SimNav(**kw):
    """The live robot's navigation settings (frc_7447), on the bounds-only map."""
    nav = load_config("frc_7447").navigation
    nav.allow_unverified_geometry = True
    for k, v in kw.items():
        setattr(nav, k, v)
    return nav


def _crowd_seed1_robot(now):
    # Logged values (replay frame of the first start_in_collision).
    return Track(track_id=2, class_name="robot", role=ObjectRole.OPPONENT, x=7.254, y=3.610,
                 vx=-0.364, vy=-0.066, confidence=0.65, last_seen=now - 1.032,
                 hit_count=33, velocity_valid=True, kind="robot", radius_m=0.697)


def test_predicted_sweep_over_our_position_is_escaped_not_refused():
    cfg = SimNav()
    nav = PlanningNavigator(cfg, FRC)
    now = 100.0
    robot = _crowd_seed1_robot(now)
    obstacles = nav.obstacles([robot], now, own=(5.997, 3.963))
    start, goal = (5.997, 3.963), (6.0, 6.5)
    # The swept prediction does reach over our start...
    assert nav.planner.clearance_at(*start, obstacles) < nav.planner.robot_radius * 0.5
    physical = nav.physical_obstacles([robot], now)
    result = nav.planner.plan(start, goal, obstacles, start_obstacles=physical)
    assert result.ok, result.reason
    # ...and the first move increases clearance from it (an escape, not a push through).
    first = result.path[1]
    step = 0.2 / math.dist(start, first)
    probe = (start[0] + (first[0] - start[0]) * step, start[1] + (first[1] - start[1]) * step)
    assert nav.planner.clearance_at(*probe, obstacles) > nav.planner.clearance_at(*start, obstacles)


def test_real_overlap_is_still_refused():
    cfg = SimNav()
    nav = PlanningNavigator(cfg, FRC)
    now = 100.0
    robot = Track(track_id=5, class_name="robot", role=ObjectRole.UNKNOWN, x=6.4, y=4.0,
                  confidence=0.9, last_seen=now, hit_count=30, kind="robot", radius_m=0.697)
    obstacles = nav.obstacles([robot], now)
    physical = nav.physical_obstacles([robot], now)
    result = nav.planner.plan((6.0, 4.0), (6.0, 7.0), obstacles, start_obstacles=physical)
    assert not result.ok and result.reason == "start_in_collision"


def test_navigator_plans_out_of_the_logged_frame():
    cfg = SimNav(search_point_field=(6.0, 6.5))
    nav = PlanningNavigator(cfg, FRC)
    now = 100.0
    m = nav.plan(pose_est(5.997, 3.963, 0.0696, now), [], [_crowd_seed1_robot(now)], now)
    rejected = [c.get("rejected") for c in nav.last_decision.get("candidates", [])]
    assert "no_route:start_in_collision" not in rejected, rejected
    assert math.hypot(m.vx_mps, m.vy_mps) > 0.0, m.reason


def test_default_planner_call_is_unchanged():
    """Without start_obstacles the old check applies (other callers)."""
    cfg = SimNav()
    nav = PlanningNavigator(cfg, FRC)
    obs = [CircleObstacle(6.6, 4.0, 0.7, 1, "predicted")]
    assert nav.planner.plan((6.0, 4.0), (6.0, 7.0), obs).reason == "start_in_collision"
