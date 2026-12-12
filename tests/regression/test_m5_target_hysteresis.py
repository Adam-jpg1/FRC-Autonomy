"""M5: target hysteresis, end to end to the published goal.

Round-1 finding: with two similar pockets the selected target could flip
every cycle as their measured positions jittered, and each flip would now
send PathPlanner a new goal.  The navigator must hold its target unless a
rival beats it by ``target_switch_margin`` for ``target_min_dwell_s``, and
the goal output must not re-publish while the target holds.
"""

import math
import random

from frc_perception.config import JetsonOutputConfig, NavigationConfig
from frc_perception.field_geometry import bounds_only
from frc_perception.goal_output import GoalOutputBuilder, GoalRequest
from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.types import LocalizationSource, ObjectRole, Pose2d, PoseEstimate, Track

FIELD = bounds_only(16.541, 8.069)


def _pose(x, y):
    return PoseEstimate(pose=Pose2d(x, y, 0.0), valid=True,
                        source=LocalizationSource.EXTERNAL, timestamp=0.0, quality=1.0)


def _fuel(tid, x, y):
    return Track(track_id=tid, class_name="fuel", role=ObjectRole.GAME_PIECE, x=x, y=y,
                 confidence=0.9, last_seen=0.0, hit_count=5)


def _run(nav_cfg, cycles=100, jitter=0.08, seed=7):
    rng = random.Random(seed)
    nav = PlanningNavigator(nav_cfg, FIELD)
    goals = GoalOutputBuilder(JetsonOutputConfig(), field_size=(16.541, 8.069), robot_radius_m=0.6)
    selected, published = [], 0
    for k in range(cycles):
        t = k * 0.02
        # Two pockets the same distance from the robot, mirrored about its
        # heading; each cycle's measurement jitters a few centimetres.
        a = _fuel(1, 6.0 + rng.gauss(0, jitter), 5.0 + rng.gauss(0, jitter))
        b = _fuel(2, 6.0 + rng.gauss(0, jitter), 3.0 + rng.gauss(0, jitter))
        motion = nav.plan(_pose(3.0, 4.0), [a, b], [], t)
        selected.append(nav.last_decision["selected"])
        out = goals.update(GoalRequest(pose_valid=True, robot=Pose2d(3.0, 4.0, 0.0),
                                       target=motion.target, approach_from=(3.0, 4.0)), t)
        published += bool(out.changed)
    switches = sum(1 for p, q in zip(selected, selected[1:]) if p != q)
    return switches, published


import pytest


@pytest.mark.parametrize("seed", range(5))
def test_jittering_twin_pockets_do_not_flip_the_target_or_the_goal(seed):
    switches, published = _run(NavigationConfig(allow_unverified_geometry=True), seed=seed)
    assert switches == 0
    assert published == 1, "the goal is published once and then held"


def test_without_hysteresis_the_same_inputs_do_flip():
    """Shows the test has teeth: with the margin, dwell and replan throttle
    off, the target flips about every other cycle and so does the goal."""
    switches, published = _run(NavigationConfig(
        allow_unverified_geometry=True, target_switch_margin=0.0, target_min_dwell_s=0.0,
        replan_period_s=0.0, min_replan_interval_s=0.0))
    assert switches >= 20
    assert published >= 20
