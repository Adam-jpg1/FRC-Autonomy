"""An escape from inside a robot's safety margin must move away from it.

Parked-robot run (clean rerun of da8e49a, simulation), seed 6: the rover
started inside the parked robot's margin.  Every plan "escaped" with
clearance increasing by a hair per grid step, so the route slid around the
robot almost tangentially toward the goal beyond it; with the heading held
the rover's corner came to 0.024 m of the robot's bumper (seed 1: 0.068 m).
An escape step now has to gain clearance at a configured fraction of its
length (``escape_min_outward_ratio``) until it is out of the margin.
"""

import math

from frc_perception.field_geometry import bounds_only
from frc_perception.planner import CircleObstacle, GridPlanner


def _planner(ratio):
    p = GridPlanner(bounds_only(16.541, 8.069), 0.1, 0.601, 0.35, escape_min_outward_ratio=ratio)
    return p


def _first_leg_ratio(p, start, path, obstacles):
    first = path[1]
    d = math.dist(start, first)
    return (p.clearance_at(*first, obstacles) - p.clearance_at(*start, obstacles)) / d


def test_escape_moves_outward_not_around():
    robot = [CircleObstacle(7.0, 4.0, 0.697, 3, "observed")]
    start, goal = (6.0, 3.9), (7.5, 5.9)     # goal around the robot (seed 6 geometry)
    loose = _planner(0.0).plan(start, goal, robot)
    strict = _planner(0.5).plan(start, goal, robot)
    assert loose.ok and strict.ok and strict.escaped_start
    # The old rule accepted a nearly tangential first leg...
    assert _first_leg_ratio(_planner(0.0), start, loose.path, robot) < 0.5
    # ...the new one leaves the margin at no worse than 60 deg from straight out.
    assert _first_leg_ratio(_planner(0.5), start, strict.path, robot) >= 0.5 - 0.05


def test_escape_ratio_zero_keeps_the_old_behaviour():
    robot = [CircleObstacle(7.0, 4.0, 0.697, 3, "observed")]
    a = _planner(0.0).plan((6.0, 3.6), (9.5, 3.6), robot)
    b = GridPlanner(bounds_only(16.541, 8.069), 0.1, 0.601, 0.35).plan((6.0, 3.6), (9.5, 3.6), robot)
    assert a.path == b.path


def test_navigator_planner_uses_the_configured_ratio():
    from frc_perception.config import NavigationConfig
    from frc_perception.planning_navigator import PlanningNavigator
    from tests.test_planner import FRC
    assert NavigationConfig().escape_min_outward_ratio == 0.0   # off until benchmarked
    nav = PlanningNavigator(NavigationConfig(allow_unverified_geometry=True,
                                             escape_min_outward_ratio=0.5), FRC)
    assert nav.planner.escape_ratio == 0.5


# --- Exploration only: search points escape decisively, real goals as before ---
#
# The global ratio changes how the rover approaches a lost robot while it is
# going for fuel (tests/test_unseen_guard.py stop_look case moves 0.15 m
# closer), so it stays off.  A search point is low-value exploration: it has
# no reason to scrape along a robot's face, and the parked fixture expects
# the rover to stay put rather than slide past (da8e49a: 10/10 trials moved
# more than 0.2 m, corner clearance down to 0.024 m).

def test_a_plan_can_override_the_escape_ratio():
    robot = [CircleObstacle(7.0, 4.0, 0.697, 3, "observed")]
    start, goal = (6.0, 3.9), (7.5, 5.9)
    p = _planner(0.0)
    strict = p.plan(start, goal, robot, escape_ratio=0.5)
    assert strict.ok and strict.escaped_start
    assert _first_leg_ratio(p, start, strict.path, robot) >= 0.5 - 0.05
    assert p.plan(start, goal, robot).path == _planner(0.0).plan(start, goal, robot).path


def test_search_points_escape_decisively_but_fuel_routes_do_not():
    from frc_perception.config import NavigationConfig
    from frc_perception.planning_navigator import Candidate, PlanningNavigator
    from frc_perception.types import Pose2d
    from tests.test_planner import FRC
    cfg = NavigationConfig(allow_unverified_geometry=True)
    assert cfg.search_escape_min_outward_ratio == 0.5
    nav = PlanningNavigator(cfg, FRC)
    robot = [CircleObstacle(7.0, 4.0, 0.697, 3, "observed")]
    pose = Pose2d(6.0, 3.9, 0.0)
    search = nav._plan_to(pose, Candidate("neutral:0", "search_point", 7.5, 5.9), robot, 1.0)
    fuel = nav._plan_to(pose, Candidate("fuel:0", "fuel_pocket", 7.5, 5.9), robot, 1.0)
    p = nav.planner
    assert search.ok and fuel.ok
    assert _first_leg_ratio(p, (6.0, 3.9), search.path, robot) >= 0.5 - 0.05
    assert _first_leg_ratio(p, (6.0, 3.9), fuel.path, robot) < 0.5
