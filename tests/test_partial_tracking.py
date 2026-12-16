"""Clipped (partial) robot observations must not corrupt a track's motion.

A robot entering or leaving the image edge alternates between full and
clipped boxes.  Clipped boxes have a biased centre (see
test_robot_footprint.py), so while recent full views exist they keep the
track alive and refresh its extent but do not move it.
"""

import math

from frc_perception.config import WorldModelConfig
from frc_perception.types import FieldObservation, ObjectRole
from frc_perception.world_model import WorldModel, merge_observations


def _obs(t, x, y, partial=False, cam="cam0", seq=0):
    return FieldObservation(cam, t, "robot", ObjectRole.UNKNOWN, 0.9, x, y, 3.0,
                            frame_sequence=seq, extent_radius_m=1.2 if partial else 0.7,
                            partial=partial)


def _drive(wm, t0, t1, y0, v, dt=1 / 30, partial_every=0, offset=0.3):
    t, k = t0, 0
    while t < t1 - 1e-9:
        y = y0 + v * (t - t0)
        p = partial_every and k % partial_every == partial_every - 1
        wm.update([_obs(t, 7.0 - (offset if p else 0.0), y, partial=bool(p), seq=k)], t)
        t += dt
        k += 1
    return t


def test_partial_views_between_full_views_do_not_move_the_track():
    clean, mixed = WorldModel(WorldModelConfig()), WorldModel(WorldModelConfig())
    _drive(clean, 0.0, 1.5, 2.0, 1.5)
    _drive(mixed, 0.0, 1.5, 2.0, 1.5, partial_every=3)
    a, = clean.robots(1.5)
    b, = mixed.robots(1.5)
    assert abs(b.x - 7.0) < 0.05, b.x
    assert math.hypot(b.vx - a.vx, b.vy - a.vy) < 0.15
    assert b.velocity_valid


def test_partial_only_track_still_follows_the_robot():
    wm = WorldModel(WorldModelConfig())
    t = 0.0
    for k in range(20):
        wm.update([_obs(t, 7.0, 2.0 + 1.5 * t, partial=True, seq=k)], t)
        t += 1 / 30
    tr, = wm.robots(t)
    assert abs(tr.y - (2.0 + 1.5 * (t - 1 / 30))) < 0.15
    assert tr.radius_m >= 1.2


def test_partial_view_keeps_track_alive_and_coasts_with_velocity():
    wm = WorldModel(WorldModelConfig())
    t = _drive(wm, 0.0, 1.0, 2.0, 1.5)
    before, = wm.robots(t)
    wm.update([_obs(t, 6.78, 2.0 + 1.5 * t - 0.2, partial=True)], t)  # biased clipped centre (0.3 m)
    tr, = wm.robots(t)
    assert tr.last_seen == t
    assert abs(tr.y - (2.0 + 1.5 * t)) < 0.1


def test_cross_camera_merge_prefers_the_full_view():
    full = _obs(1.0, 7.0, 4.0, cam="front")
    part = _obs(1.0, 7.4, 4.0, partial=True, cam="rear")
    merged, = merge_observations([full, part], 0.65, 0.9)
    assert abs(merged.x_field_m - 7.0) < 0.05
    assert not merged.partial


def test_one_detection_after_a_data_gap_does_not_erase_a_valid_velocity():
    """Too few samples in the window is missing data, not evidence of a stop."""
    wm = WorldModel(WorldModelConfig())
    t = _drive(wm, 0.0, 1.0, 2.0, 1.5)
    t += 0.7  # unseen longer than the 0.6 s fit window (e.g. clipped views only)
    wm.update([_obs(t, 7.0, 2.0 + 1.5 * t + 0.2, seq=99)], t)
    tr, = wm.robots(t)
    assert tr.velocity_valid
    assert abs(tr.vy - 1.5) < 0.3


def test_clipped_view_far_from_prediction_is_used_maneuver():
    """A clipped view that disagrees with the prediction means the robot
    maneuvered: coasting on the old velocity would be worse than the bias."""
    wm = WorldModel(WorldModelConfig())
    t = _drive(wm, 0.0, 1.0, 2.0, 1.5)
    y_stop = 2.0 + 1.5 * (t - 1 / 30)
    for k in range(12):  # robot stopped; only clipped views, 0.2 m biased
        wm.update([_obs(t, 7.2, y_stop, partial=True, seq=100 + k)], t)
        t += 1 / 30
    tr, = wm.robots(t)
    predicted_if_coasting = y_stop + 1.5 * 0.4
    assert abs(tr.y - y_stop) < abs(tr.y - predicted_if_coasting)


def test_track_says_whether_its_extent_is_only_a_clipped_bound():
    """The planner's refusal to start from inside a robot reads this flag
    (tests/test_start_escape.py): a clipped-only extent is not a size."""
    wm = WorldModel(WorldModelConfig())
    for k in range(5):
        wm.update([_obs(k / 30, 7.0, 2.0, partial=True, seq=k)], k / 30)
    tr, = wm.robots(5 / 30)
    assert tr.extent_partial and tr.radius_m >= 1.2
    wm.update([_obs(6 / 30, 7.0, 2.0, partial=False, seq=6)], 6 / 30)
    tr, = wm.robots(6 / 30)
    assert not tr.extent_partial and tr.radius_m < 1.0
