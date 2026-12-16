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
