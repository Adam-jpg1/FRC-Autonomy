"""Two robot tracks closer than any two robots can stand are one robot.

Crowd seed 4 (crowd_turn_r2, simulation): the defender drove at us, slipped
out of the track gate as it stopped, and was re-detected as a NEW track a
moment later.  The old track kept its last velocity (-0.43 m/s toward us),
so its predicted position sat 0.4 m from the new one -- and inside our
start clearance.  The planner reported start_in_collision and the rover
did not move for the whole 30 s trial.  No pair of bumpered robots can
have centres 0.4 m apart; the stale, unobserved duplicate is left out of
the planner's collision list while it overlaps the observed robot.

It is not deleted: deleting it (the first version of this fix) broke the
older requirement in tests/test_track_reacquire.py that a far reappearance
starts its own track while the old one keeps aging.
"""

from frc_perception.config import WorldModelConfig
from frc_perception.types import FieldObservation, ObjectRole
from frc_perception.world_model import WorldModel


def _obs(t, x, y):
    return FieldObservation("front", t, "robot", ObjectRole.UNKNOWN, 0.9, x, y, 1.2, extent_radius_m=0.7)


def _defender_stops_and_is_redetected(cfg):
    """The crowd seed 4 sequence (decision log, frames 42-60)."""
    wm = WorldModel(cfg)
    t, dt = 0.0, 1 / 30
    # The defender drives toward us at 0.43 m/s and stops at x = 7.24.
    x = 8.0
    while x > 7.24:
        wm.update([_obs(t, x, 3.61)], t)
        x -= 0.43 * dt
        t += dt
    # One mis-projected frame puts it 1.8 m away: a second track is born there...
    for _ in range(2):
        wm.update([_obs(t, 9.07, 4.19)], t)
        t += dt
    # ...and the following frames walk back to where the robot really is,
    # always closer to the new track than to the old one's prediction.
    x = 9.07
    while x > 7.26:
        x = max(7.26, x - 0.06)
        wm.update([_obs(t, x, 3.78)], t)
        t += dt
    for _ in range(45):
        wm.update([_obs(t, 7.26, 3.78)], t)
        t += dt
    return wm, t


def test_a_stale_duplicate_of_an_observed_robot_is_not_an_obstacle():
    wm, t = _defender_stops_and_is_redetected(WorldModelConfig())
    robots = wm.collision_robots(t)
    near = [r for r in robots if abs(r.x - 7.26) < 1.5 and abs(r.y - 3.7) < 1.0]
    assert len(near) == 1, [(r.track_id, round(r.x, 2), round(r.y, 2), round(t - r.last_seen, 2)) for r in near]
    assert near[0].last_seen >= t - 0.1  # the observed one is kept


def test_two_robots_side_by_side_are_both_kept():
    cfg = WorldModelConfig()
    wm = WorldModel(cfg)
    t, dt = 0.0, 1 / 30
    for _ in range(40):
        wm.update([_obs(t, 7.0, 3.0), _obs(t, 7.0, 3.9)], t)  # bumpers touching
        t += dt
    # One of them drops out of view; it must not be absorbed by the other.
    for _ in range(30):
        wm.update([_obs(t, 7.0, 3.0)], t)
        t += dt
    assert len(wm.robots(t)) == 2
    assert len(wm.collision_robots(t)) == 2
