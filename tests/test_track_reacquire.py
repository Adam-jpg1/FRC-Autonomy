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


def test_robot_keeps_its_id_through_a_gap_shorter_than_expiry():
    """Regression (rear-camera handoff): unseen 2.4 s, the track is still
    live (not dormant) but past max_prediction_horizon_s, so the live gate
    around its capped prediction missed the robot and a second ID was made."""
    cfg = WorldModelConfig()
    gap = 2.4
    assert cfg.max_prediction_horizon_s < gap < cfg.expire_timeout_robot_s
    first, ids, wm = _run(gap)
    assert ids == {first}
    assert len(wm.robots()) == 1


def test_far_from_prediction_after_short_gap_is_a_new_robot():
    first, ids, wm = _run(2.4, reappear_offset=3.0)
    # The old track is still live (aging); the far observation must start
    # its own track rather than being glued to it.
    assert first in ids and len(ids) == 2
    assert wm.reacquired == 0


def test_hidden_stop_and_reversal_anchor_to_first_returning_measurement():
    # 0.5 m/s east, vanishes at x=5. A position 1.4–1.9 m west of
    # extrapolation is still within the identity gate after 2.8 s.
    for gap, actual_x in [(2.8, 5.0), (2.8, 4.5), (4.5, 5.6)]:
        wm = WorldModel(WorldModelConfig())
        for i in range(11):
            t = i / 10
            wm.update([_obs(t, 4.5 + 0.5 * t, 4.0)], t)
        first, = wm.collision_robots(t)
        assert first.velocity_valid
        wm.update([], t + gap - 0.1)
        t += gap
        wm.update([_obs(t, actual_x, 4.0, "rear")], t)
        recovered, = wm.collision_robots(t)
        assert recovered.track_id == first.track_id
        assert wm.reacquired == 1
        assert not recovered.velocity_valid
        assert abs(recovered.x - actual_x) < 1e-8


def test_pose_frame_rotation_does_not_invent_turn():
    import math

    wm = WorldModel(WorldModelConfig())
    for i in range(11):
        t = i / 10
        wm.update([_obs(t, 3.0 + t, 4.0)], t)
    wm.apply_frame_correction((8.0, 0.0, math.pi / 2))
    wm.update([_obs(1.1, 4.0, 4.1)], 1.1)
    tracked, = wm.collision_robots(1.1)
    assert tracked.velocity_valid
    assert abs(tracked.turn_rate) < 1e-8


def test_pose_reset_invalidates_turn_history():
    import math

    wm = WorldModel(WorldModelConfig())
    for i in range(31):
        t = i / 30
        wm.update([_obs(t, 4.0 + math.cos(t), 4.0 + math.sin(t))], t)
    old, = wm.collision_robots(t)
    assert abs(old.turn_rate) > 0.1
    wm.reproject((0.1, 0.2, 0.0), since=0.9)
    reset, = wm.collision_robots(t)
    assert not reset.velocity_valid
    assert reset.turn_rate == 0.0
