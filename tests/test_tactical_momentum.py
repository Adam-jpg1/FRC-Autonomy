"""Post-veto momentum fixtures. A velocity request is not measured movement."""
import math

import numpy as np
import pytest

from frc_perception.tactical import RobotState, TacticalLimits, TacticalPlanner


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("heading", [0.0, math.pi / 2])
def test_lateral_momentum_requires_a_different_escape_after_stop_request(side, heading):
    limits = TacticalLimits(3.5, 4.5, 0.5 * math.hypot(0.84, 0.86))
    parked = RobotState(6.2, 4 + side * 2.6, 0, 0, 0.61)

    def choose(initial):
        planner = TacticalPlanner(limits, lambda x, y: np.full_like(x, 4.0))
        return planner.choose((5, 4, heading), initial, [parked], [(10, 4, 1)])

    # From rest a forward pass is clear. Immediately after a veto, a robot
    # still sliding toward the opponent needs a lateral correction as well.
    rested = choose((0, 0))
    assert rested.vx == pytest.approx(3.5)
    moving = choose((0, side * 2))
    forward = next(o for o in moving.options if o.deg == 0 and o.speed == 3.5)
    assert not forward.safe
    assert moving.option.safe and moving.vx > 0 and moving.vy * side < 0


def test_recovery_seeds_from_current_field_measurement_then_forgets_it(monkeypatch):
    from tests.test_keep_moving import est, nav, parked_world

    navigator, cfg = nav()
    cfg.keep_moving_mode = "tactical"
    tactical = navigator._tactical()
    choose = tactical.choose
    seeds = []

    def observe(pose, v0, *args, **kwargs):
        seeds.append(tuple(v0))
        return choose(pose, v0, *args, **kwargs)

    monkeypatch.setattr(tactical, "choose", observe)
    for t, measured in [(0.0, (0.0, -2.0)), (0.05, None)]:
        navigator._last_cmd = (0.0, 0.0, 0.0)
        estimate = est(6.0, 3.8, 0.0, t)
        estimate.velocity_field = measured
        robot, fuel = parked_world(t)
        navigator.plan(estimate, [fuel], [robot], t)
    assert seeds == [(0.0, -2.0), (0.0, 0.0)]
