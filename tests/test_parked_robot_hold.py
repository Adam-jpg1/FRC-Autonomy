"""A parked robot stays an obstacle until a camera sees its spot empty.

Phase 2 parked-blocker benchmark, seed 5 (motion arm, footprint centres):
the rover turned in place to search, facing away from a parked robot for
longer than the 4 s robot expiry; the track expired, the planner routed
through the robot and the rover hit it at 1.7 m/s.  Time out of view is no
evidence that a parked robot left.
"""

import math

from frc_perception.config import WorldModelConfig
from frc_perception.types import FieldObservation, ObjectRole
from frc_perception.world_model import WorldModel


def _obs(t, x, y):
    return FieldObservation("front", t, "robot", ObjectRole.UNKNOWN, 0.9, x, y, 2.0, extent_radius_m=0.7)


def _seen_parked(wm, x=7.3, y=3.8, until=1.0):
    t = 0.0
    while t < until:
        wm.update([_obs(t, x, y)], t)
        t += 1 / 30
    return t


def test_parked_robot_out_of_view_outlives_the_time_expiry():
    cfg = WorldModelConfig()
    wm = WorldModel(cfg)
    t = _seen_parked(wm)
    tid = wm.collision_robots(t)[0].track_id
    end = t + cfg.expire_timeout_robot_s + 5.0
    assert end - t < cfg.hold_parked_robot_s
    while t < end:
        wm.update([], t)
        t += 1 / 30
    held = wm.collision_robots(t)
    assert [r.track_id for r in held] == [tid]
    assert math.hypot(held[0].x - 7.3, held[0].y - 3.8) < 0.1


def test_held_parked_robot_is_cleared_when_its_spot_is_seen_empty():
    cfg = WorldModelConfig()
    wm = WorldModel(cfg)
    t = _seen_parked(wm)
    t += cfg.expire_timeout_robot_s + 2.0
    wm.update([], t)
    assert wm.collision_robots(t)
    # Camera at (5, 3.8) looking +x straight at the spot: nothing there.
    wm.clear_seen_empty([(5.0, 3.8, 0.0, math.radians(70))], t)
    assert wm.collision_robots(t) == []


def test_hold_has_a_limit_and_can_be_disabled():
    cfg = WorldModelConfig()
    wm = WorldModel(cfg)
    t = _seen_parked(wm)
    t += cfg.hold_parked_robot_s + 0.5
    wm.update([], t)
    assert wm.collision_robots(t) == []

    cfg = WorldModelConfig(hold_parked_robot_s=0.0)
    wm = WorldModel(cfg)
    t = _seen_parked(wm)
    t += cfg.expire_timeout_robot_s + 0.5
    wm.update([], t)
    assert wm.collision_robots(t) == []


def test_moving_robot_still_expires_on_time():
    cfg = WorldModelConfig()
    wm = WorldModel(cfg)
    t = 0.0
    while t < 1.0:
        wm.update([_obs(t, 9.0 - 1.5 * t, 5.6)], t)
        t += 1 / 30
    t += cfg.expire_timeout_robot_s + 0.5
    wm.update([], t)
    assert wm.collision_robots(t) == []


def test_parked_robot_with_noisy_velocity_estimate_is_still_held():
    """parked_v4 seed 3: a parked robot's fitted velocity read 0.29 m/s from
    measurement noise, above view_clear_moving_mps, and it expired at 4 s."""
    cfg = WorldModelConfig()
    assert cfg.hold_parked_max_speed_mps >= 0.3
    wm = WorldModel(cfg)
    t = 0.0
    while t < 1.0:  # apparent drift of 0.3 m/s
        wm.update([_obs(t, 7.3 - 0.25 * t, 3.8 - 0.15 * t)], t)
        t += 1 / 30
    r, = wm.collision_robots(t)
    assert r.velocity_valid and 0.2 < math.hypot(r.vx, r.vy) <= cfg.hold_parked_max_speed_mps
    t += cfg.expire_timeout_robot_s + 3.0
    wm.update([], t)
    assert [x.track_id for x in wm.collision_robots(t)] == [r.track_id]


def test_robot_partly_outside_the_view_is_not_cleared_as_seen_empty():
    """parked_v4 seed 5: the parked robot's centre was 22 deg off-axis in a
    70 deg view, but its 0.43 m half-width put the bumper past the image edge;
    clipped boxes gave no detection and the centre-only "seen empty" test
    deleted the track.  Only a footprint fully inside the view (with margin)
    is evidence that it left."""
    cfg = WorldModelConfig()
    wm = WorldModel(cfg)
    t = _seen_parked(wm, 7.26, 3.86)
    t += 1.0
    wm.update([], t)
    cam = (6.0, 3.6, 0.584, math.radians(70))  # centre bearing -21.8 deg relative
    assert wm.clear_seen_empty([cam], t) == []
    assert wm.collision_robots(t)
    # Turned to face it squarely: now its absence is real evidence.
    facing = (6.0, 3.6, math.atan2(0.26, 1.26), math.radians(70))
    assert wm.clear_seen_empty([facing], t) != []
