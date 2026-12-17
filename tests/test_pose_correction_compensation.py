"""Ego-motion compensation for the team estimator's corrections.

The team's Kalman estimator corrects its pose with vision; after a reset
it can glide 1-2 m / 15 deg to the truth while the robot stands still
(found in the parked benchmark, Phase 3).  Objects projected through that
gliding pose appear to move.  With localization.compensate_pose_corrections
the part of each pose step that the robot's own measured speeds do not
explain is treated as a correction of the frame: tracks and the pose
history move with it, so a stationary object stays stationary.
"""

import math

from frc_perception.config import LocalizationConfig, WorldModelConfig
from frc_perception.localization import PoseEstimator
from frc_perception.types import FieldObservation, ObjectRole, Pose2d, PoseSample
from frc_perception.world_model import WorldModel

DT = 0.004


def _est(on=True):
    return PoseEstimator(LocalizationConfig(mode="external", compensate_pose_corrections=on), None)


def _glide(est, t0, start, end, n, speeds=(0.0, 0.0, 0.0)):
    """Feed n samples moving the reported pose from start to end while the
    measured speeds say the robot is still."""
    for i in range(n + 1):
        f = i / n
        p = Pose2d(start.x + (end.x - start.x) * f, start.y + (end.y - start.y) * f,
                   start.theta + (end.theta - start.theta) * f)
        t = t0 + i * DT
        est.add_pose_sample(PoseSample(t, p, speeds_robot=speeds), t)
    return t0 + n * DT


def test_correction_not_explained_by_speeds_is_reported_as_a_frame_shift():
    est = _est()
    start, end = Pose2d(4.6, 3.1, math.radians(-3)), Pose2d(6.0, 3.8, math.radians(-6))
    _glide(est, 0.0, start, end, 125)  # 0.5 s, 3.1 m/s apparent, speeds zero
    c = est.pop_frame_correction()
    assert c is not None
    # Composite correction maps the start pose onto the end pose.
    from frc_perception.localization import se2_apply
    moved = se2_apply(c, start)
    assert math.hypot(moved.x - end.x, moved.y - end.y) < 0.01
    assert abs(moved.theta - end.theta) < 1e-3
    assert est.pop_frame_correction() is None  # popped once


def test_motion_explained_by_speeds_is_not_a_correction():
    est = _est()
    v = 2.0
    for i in range(126):
        t = i * DT
        est.add_pose_sample(PoseSample(t, Pose2d(1.0 + v * t, 2.0, 0.0), speeds_robot=(v, 0.0, 0.0)), t)
    assert est.pop_frame_correction() is None


def test_history_is_moved_with_the_correction():
    est = _est()
    start, end = Pose2d(4.6, 3.1, 0.0), Pose2d(6.0, 3.8, 0.0)
    t_end = _glide(est, 0.0, start, end, 125)
    est.update(t_end + 0.001)
    early, _ = est.pose_at(0.02)
    assert math.hypot(early.x - end.x, early.y - end.y) < 0.02
    assert t_end > 0.02


def test_off_by_default_and_when_disabled():
    assert LocalizationConfig().compensate_pose_corrections is False
    est = _est(on=False)
    _glide(est, 0.0, Pose2d(4.6, 3.1, 0.0), Pose2d(6.0, 3.8, 0.0), 125)
    assert est.pop_frame_correction() is None


def _obs(t, x, y, seq):
    return FieldObservation(camera_id="cam0", timestamp=t, class_name="robot",
                            role=ObjectRole.UNKNOWN, confidence=0.9, x_field_m=x, y_field_m=y,
                            range_m=1.4, quality=1.0, frame_sequence=seq)


def test_stationary_robot_seen_through_a_gliding_pose_keeps_zero_velocity():
    """Closed loop of estimator + world model, as the app wires them."""
    truth_obj = (7.3, 3.8)
    rel = (1.3, 0.0)  # object 1.3 m straight ahead of the (truly still) robot at (6.0, 3.8, 0)

    def run(on):
        est = _est(on)
        world = WorldModel(WorldModelConfig(min_hits_to_confirm=1))
        start, end = Pose2d(4.6, 3.1, 0.0), Pose2d(6.0, 3.8, 0.0)
        t = 0.0
        for k in range(13):  # 13 camera frames over 0.5 s
            n = 10
            f0, f1 = k / 13, (k + 1) / 13
            a = Pose2d(start.x + (end.x - start.x) * f0, start.y + (end.y - start.y) * f0, 0.0)
            b = Pose2d(start.x + (end.x - start.x) * f1, start.y + (end.y - start.y) * f1, 0.0)
            t = _glide(est, t, a, b, n)
            c = est.pop_frame_correction()
            if c is not None:
                world.apply_frame_correction((c.x, c.y, c.theta))
            est.update(t + 0.001)
            pose, _ = est.pose_at(t)
            world.update([_obs(t, pose.x + rel[0], pose.y + rel[1], k)], t)
        track = world.all_tracks[0]
        return track, math.hypot(track.vx, track.vy)

    track_on, speed_on = run(True)
    track_off, speed_off = run(False)
    assert speed_off > 1.0, "the uncompensated glide must show as false motion"
    assert speed_on < 0.2
    assert math.hypot(track_on.x - truth_obj[0], track_on.y - truth_obj[1]) < 0.05


def test_apply_frame_correction_moves_samples_and_keeps_velocity():
    world = WorldModel(WorldModelConfig(min_hits_to_confirm=1))
    for k in range(8):
        world.update([_obs(0.05 * k, 5.0 + 0.1 * k, 4.0, k)], 0.05 * k)
    track = world.all_tracks[0]
    vx_before = track.vx
    world.apply_frame_correction((0.0, 0.5, 0.0))
    assert abs(track.y - 4.5) < 1e-9
    assert track.velocity_valid and abs(track.vx - vx_before) < 1e-9
    world.update([_obs(0.40, 5.8, 4.5, 8)], 0.40)
    assert abs(track.vx - 2.0) < 0.3 and abs(track.vy) < 0.3
