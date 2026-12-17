"""A second blocker must never mask a violation against the first."""
import numpy as np

from frc_perception.tactical import RobotState, TacticalLimits, TacticalPlanner


def test_escape_preserves_each_robots_margin_in_both_track_orders():
    limits = TacticalLimits(3.5, 4.5, 0.6, parked_margin_m=0.35)
    ahead = RobotState(9.51, 4, 0, 0, 0.6, track_id=1)
    behind = RobotState(6.79, 4, 0, 0, 0.6, track_id=2)
    for robots in ([ahead], [ahead, behind], [behind, ahead]):
        planner = TacticalPlanner(limits, lambda x, y: np.full_like(x, 4.0))
        choice = planner.choose((8, 4, 0), (0, 0), robots, [(12, 4, 1)])
        forward = [o for o in choice.options if o.deg == 0]
        assert len(forward) == len(limits.speed_fracs)
        assert all(not o.safe for o in forward)
        # Lateral escape still gains room against both obstacles.
        assert any(o.safe and o.deg == 90 for o in choice.options)
