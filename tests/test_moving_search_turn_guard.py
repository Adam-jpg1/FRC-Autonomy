"""Moving search must not spin our corners into a robot beside us.

Parked-robot run (Phase 2 corrected build, seed 1): the rover started
inside the parked robot's safety margin, and while "searching while
moving" it spun at 0.5-1.3 rad/s and edged diagonally past.  Its square
corners swept to 0.029 m of the robot (every other seed kept 0.27 m or
more).  The stationary search turn already holds its heading when a robot
is within turning reach; the rotation added while translating did not.
"""

import math

import pytest

from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.crossing import robot_radius

from tests.test_planner import FRC, SimNav, pose_est, robot


def _first_moving(nav, tracks, cycles=40):
    for i in range(cycles):
        m = nav.plan(pose_est(3.0, 4.0, 0.0, i * 0.02), [], tracks, i * 0.02)
        if math.hypot(m.vx_mps, m.vy_mps) > 0.05:
            return m
    return None



def test_no_search_rotation_while_moving_beside_a_robot():
    cfg = SimNav(search_point_field=(12.0, 4.0))
    nav = PlanningNavigator(cfg, FRC)
    probe = robot(9, 0.0, 0.0)
    reach = cfg.own_robot_radius_m + robot_radius(probe, cfg) + cfg.search_turn_reach_margin_m
    # Beside us (behind the travel direction, so the route ahead is open),
    # inside turning reach.
    beside = robot(9, 2.6, 4.0 + 0.9 * reach * 0.9)
    assert math.hypot(beside.x - 3.0, beside.y - 4.0) < reach
    m = _first_moving(nav, [beside])
    assert m is not None, "the rover should still move away along its route"
    assert m.omega_radps == 0.0
    assert "turning reach" in m.reason


def test_search_rotation_resumes_without_a_robot_in_reach():
    cfg = SimNav(search_point_field=(12.0, 4.0))
    nav = PlanningNavigator(cfg, FRC)
    far = robot(9, 3.0, 7.5)
    m = _first_moving(nav, [far])
    assert m is not None and m.omega_radps == pytest.approx(cfg.search_rotation_radps)
