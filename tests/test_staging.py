"""Staging near fuel that a robot blocks (Phase 3, crowded field).

Crowd bench (9894569, simulation): no target was selected in 73% of planning
cycles; the dominant rejection was goal_blocked.  Simulation truth (evaluation
only) shows these blocks are mostly real: a robot was within the required
clearance of the blocked fuel in 66-80% of them.  So the clearance stays.
What changes is the response: instead of holding where it is, the rover may
drive to the nearest point that IS clear, within stage_near_blocked_fuel_m
of the best blocked fuel, facing it, so it can take the fuel when the robot
leaves.  The planner's clearance and the follower are unchanged.
"""
import math

from frc_perception.config import NavigationConfig
from frc_perception.planner import CircleObstacle
from frc_perception.planning_navigator import Candidate, PlanningNavigator
from frc_perception.types import Pose2d
from tests.test_planner import FRC


def _setup(stage_m):
    cfg = NavigationConfig(allow_unverified_geometry=True)
    cfg.stage_near_blocked_fuel_m = stage_m
    nav = PlanningNavigator(cfg, FRC)
    nav.last_decision = {"candidates": [], "planning_ms": 0.0}
    fuel = Candidate("coverage:1", "fuel_pocket", 9.0, 4.0, count=4, desirability=2.0)
    fuel.rejected = "no_route:goal_blocked"
    robot = [CircleObstacle(9.4, 4.0, 0.65, 7, "observed")]
    return nav, fuel, robot


def test_staging_is_off_by_default():
    assert NavigationConfig().stage_near_blocked_fuel_m == 0.0
    nav, fuel, robot = _setup(0.0)
    assert nav._stage_motion(Pose2d(5.0, 4.0, 0.0), [fuel], robot, 1.0) is None


def test_blocked_fuel_stages_at_a_clear_point_near_it():
    nav, fuel, robot = _setup(1.5)
    pose = Pose2d(5.0, 4.0, 0.0)
    m = nav._stage_motion(pose, [fuel], robot, 1.0)
    assert m is not None and not m.hard_stop
    assert "staging" in m.reason
    assert m.vx_mps > 0.0 and m.vx_mps > abs(m.vy_mps)      # toward the fuel (accel-limited from rest)
    end = nav.active.path[-1]
    assert math.dist(end, (fuel.x, fuel.y)) <= 1.5 + 1e-6
    assert math.dist(end, (fuel.x, fuel.y)) < math.dist((pose.x, pose.y), (fuel.x, fuel.y)) - 0.3
    need = nav.planner.required_clearance
    assert nav.planner.path_clearance(nav.active.path, robot) >= need - 0.06


def test_no_creeping_when_already_at_the_staging_point():
    nav, fuel, robot = _setup(1.5)
    first = nav._stage_motion(Pose2d(5.0, 4.0, 0.0), [fuel], robot, 1.0)
    end = nav.active.path[-1]
    nav.active = None
    again = nav._stage_motion(Pose2d(end[0], end[1], 0.0), [fuel], robot, 2.0)
    assert first is not None and again is None


def test_unblocked_rejections_do_not_stage():
    nav, fuel, robot = _setup(1.5)
    fuel.rejected = "no_route:no_route"
    assert nav._stage_motion(Pose2d(5.0, 4.0, 0.0), [fuel], robot, 1.0) is None
