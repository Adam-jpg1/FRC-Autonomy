"""Robot identity across a blind gap (front -> unseen side -> rear camera)."""

from frc_perception.config import WorldModelConfig
from frc_perception.types import FieldObservation, ObjectRole
from frc_perception.world_model import WorldModel


def _obs(t, x, y, cam="front"):
    return FieldObservation(cam, t, "robot", ObjectRole.UNKNOWN, 0.9, x, y, 2.0, extent_radius_m=0.7)


def _run(gap_s, reappear_offset=0.0, speed=1.5):
    wm = WorldModel(WorldModelConfig())
    t, dt = 0.0, 1 / 30
    while t < 1.0:
        wm.update([_obs(t, 9.0 - speed * t, 5.6)], t)
        t += dt
    first, = wm.robots(t)
    end = t + gap_s
    while t < end:
        wm.update([], t)
        t += dt
    ids = set()
    for _ in range(10):
        wm.update([_obs(t, 9.0 - speed * t + reappear_offset, 5.6, cam="rear")], t)
        t += dt
    ids = {tr.track_id for tr in wm.robots(t)}
    return first.track_id, ids, wm


def test_robot_keeps_its_id_through_a_blind_gap_longer_than_expiry():
    cfg = WorldModelConfig()
    gap = cfg.expire_timeout_robot_s + 1.0
    assert gap < cfg.reacquire_window_s
    first, ids, wm = _run(gap)
    assert ids == {first}
    assert wm.reacquired == 1


def test_far_from_prediction_is_a_new_robot():
    first, ids, wm = _run(WorldModelConfig().expire_timeout_robot_s + 1.0, reappear_offset=3.0)
    assert first not in ids
    assert wm.reacquired == 0


def test_dormant_tracks_are_not_reported_as_obstacles():
    wm = WorldModel(WorldModelConfig())
    t = 0.0
    while t < 1.0:
        wm.update([_obs(t, 9.0 - 1.5 * t, 5.6)], t)
        t += 1 / 30
    t += WorldModelConfig().expire_timeout_robot_s + 0.2
    wm.update([], t)
    assert wm.robots(t) == []
    assert wm.all_tracks == []


def test_clear_forgets_dormant_tracks():
    wm = WorldModel(WorldModelConfig())
    wm.update([_obs(0.0, 5.0, 5.0)], 0.0)
    wm.update([_obs(0.05, 5.0, 5.0)], 0.05)
    wm.update([], 3.0)
    wm.clear()
    wm.update([_obs(3.1, 5.0, 5.0)], 3.1)
    assert wm.reacquired == 0
