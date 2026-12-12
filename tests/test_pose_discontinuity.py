"""K6: discontinuities in the team's pose stream (external mode).

* An auto-start ``resetPose`` jumps the pose to the auto's start pose:
  a NEW ORIGIN.
* POV-left ``seedFieldCentric`` can change the pose heading in place: a
  RE-SEED of the same physical robot.
* Either way (changed requirement, Phase 2 review): every field-frame track
  is moved by the old-to-new pose delta, so it keeps its place relative to
  the robot and a FALSE trigger costs nothing.  Tracks are cleared only
  when that delta cannot be computed.
* An ordinary Kalman vision correction (a few cm, ~0.15 m at worst) is NOT
  a reset.
"""

import math

import pytest

from frc_perception.config import LocalizationConfig
from frc_perception.localization import PoseEstimator
from frc_perception.types import Pose2d, PoseSample

DT = 0.004  # CTRE odometry at 250 Hz


def _est(**kw):
    return PoseEstimator(LocalizationConfig(mode="external", **kw), None)


def _drive(est, t0, n, pose0, v=(0.0, 0.0)):
    t, p = t0, pose0
    for i in range(n):
        t = t0 + i * DT
        p = Pose2d(pose0.x + v[0] * i * DT, pose0.y + v[1] * i * DT, pose0.theta)
        est.add_pose_sample(PoseSample(t, p), t + 0.002)
    return t, p


def test_auto_start_reset_pose_is_a_new_origin():
    est = _est()
    t, _ = _drive(est, 10.0, 50, Pose2d(0.0, 0.0, 0.0))  # robot code booted at the origin
    epoch = est.update(t).pose_epoch
    est.add_pose_sample(PoseSample(t + DT, Pose2d(3.6, 6.2, math.pi)), t + DT)  # auto resetPose
    e = est.update(t + DT)
    assert e.valid and e.pose.x == 3.6
    assert e.pose_epoch == epoch + 1
    reset = est.last_discontinuity
    assert reset["kind"] == "new_origin" and reset["cause"] == "team_pose_discontinuity"
    assert reset["jump_m"] == pytest.approx(math.hypot(3.6, 6.2), abs=1e-6)
    # history no longer interpolates across the jump
    assert est.odom_history.sample(t)[0] is None


def test_seed_field_centric_heading_jump_is_a_reseed_with_a_rotation():
    est = _est()
    t, _ = _drive(est, 10.0, 50, Pose2d(5.0, 4.0, 0.3))
    est.add_pose_sample(PoseSample(t + DT, Pose2d(5.0, 4.0, math.pi)), t + DT)
    e = est.update(t + DT)
    reset = est.last_discontinuity
    assert reset["kind"] == "reseed"
    dx, dy, dth = reset["delta"]
    assert dth == pytest.approx(math.pi - 0.3)
    # The delta maps the robot's old pose onto its new one (rotation about the robot).
    c, s = math.cos(dth), math.sin(dth)
    assert (dx + c * 5.0 - s * 4.0, dy + s * 5.0 + c * 4.0) == pytest.approx((5.0, 4.0))
    assert e.valid


def test_a_kalman_vision_correction_is_not_a_reset():
    est = _est()
    t, p = _drive(est, 10.0, 50, Pose2d(5.0, 4.0, 0.3), v=(2.0, 0.0))
    epoch = est.update(t).pose_epoch
    # 0.15 m and 2 degrees in one 4 ms step: a vision measurement pulling the estimate.
    est.add_pose_sample(PoseSample(t + DT, Pose2d(p.x + 0.008 + 0.15, p.y, p.theta + math.radians(2))), t + DT)
    e = est.update(t + DT)
    assert e.pose_epoch == epoch
    assert est.last_discontinuity is None


def test_jump_allowance_grows_with_the_time_between_samples():
    # 0.5 s without samples at 6.2 m/s could legitimately cover 3.1 m.
    est = _est()
    t, _ = _drive(est, 10.0, 50, Pose2d(2.0, 2.0, 0.0))
    est.add_pose_sample(PoseSample(t + 0.5, Pose2d(4.5, 2.0, 0.0)), t + 0.5)
    assert est.last_discontinuity is None


def test_a_reset_with_a_forward_timestamp_is_still_detected():
    # resetPose() keeps the clock running forward; only the jump reveals it.
    est = _est()
    t, _ = _drive(est, 10.0, 50, Pose2d(8.0, 4.0, 0.0))
    est.add_pose_sample(PoseSample(t + DT, Pose2d(1.0, 1.0, 0.0)), t + DT)
    assert est.last_discontinuity["kind"] == "new_origin"


def test_thresholds_come_from_config():
    est = _est(pose_jump_tolerance_m=1.0)
    t, _ = _drive(est, 10.0, 50, Pose2d(5.0, 4.0, 0.0))
    est.add_pose_sample(PoseSample(t + DT, Pose2d(5.8, 4.0, 0.0)), t + DT)
    assert est.last_discontinuity is None
    cfg = LocalizationConfig()
    assert cfg.max_robot_speed_mps == 6.2
    assert cfg.pose_jump_tolerance_m == 0.5  # Phase 2 review: was 0.25
    assert cfg.pose_heading_jump_limit_rad == pytest.approx(math.radians(20))


def _app():
    from frc_perception.config import load_config
    from frc_perception.app import PerceptionApp
    from frc_perception.nt_io import SimulatedNT

    cfg = load_config("rover_mono")
    cfg.localization.mode = "external"
    return PerceptionApp(cfg, nt=SimulatedNT())


def test_app_moves_tracks_by_the_pose_delta_on_every_reset():
    app = _app()
    calls = []
    app.world.clear = lambda: calls.append(("clear",))
    app.world.reproject = lambda delta, since: calls.append(("reproject", tuple(delta), since)) or {
        "reprojected": 0, "untouched": 0}
    est = app.estimator
    t, _ = _drive(est, 10.0, 20, Pose2d(5.0, 4.0, 0.0))
    app._on_pose_epoch(est.update(t), t)
    est.add_pose_sample(PoseSample(t + DT, Pose2d(5.0, 4.0, 1.0)), t + DT)
    app._on_pose_epoch(est.update(t + DT), t + DT)
    assert calls[-1][0] == "reproject" and calls[-1][1][2] == pytest.approx(1.0)
    assert calls[-1][2] is None  # every track, not only recent ones
    est.add_pose_sample(PoseSample(t + 2 * DT, Pose2d(12.0, 1.0, 1.0)), t + 2 * DT)
    app._on_pose_epoch(est.update(t + 2 * DT), t + 2 * DT)
    assert calls[-1][0] == "reproject"  # a new origin is moved too, not cleared
    assert app.pose_resets[-1]["kind"] == "new_origin"
    assert ("clear",) not in calls


def test_a_false_trigger_keeps_every_track_in_the_right_place():
    """A big but genuine vision correction (0.6 m in one step) trips the
    detector.  The robot did not move; the world is where the camera saw it
    RELATIVE TO THE ROBOT, so after the correction each track must sit at
    the same robot-relative position under the corrected pose."""
    from frc_perception.types import FieldObservation, ObjectRole

    app = _app()
    est = app.estimator
    t, _ = _drive(est, 10.0, 20, Pose2d(5.0, 4.0, 0.2))
    old = est.update(t)
    app._on_pose_epoch(old, t)
    objects = [(7.0, 4.5), (6.0, 2.0), (3.0, 5.0)]
    for _ in range(3):
        app.world.update([FieldObservation("cam0", t, "fuel", ObjectRole.GAME_PIECE, 0.9, x, y, 1.0)
                          for x, y in objects], t)
    before = {tr.track_id: (tr.x, tr.y) for tr in app.world.all_tracks}
    assert len(before) == 3
    new_pose = Pose2d(5.45, 4.4, 0.2 + math.radians(3))  # 0.6 m: over the 0.5 m allowance
    est.add_pose_sample(PoseSample(t + DT, new_pose), t + DT)
    e = est.update(t + DT)
    assert est.last_discontinuity is not None
    app._on_pose_epoch(e, t + DT)
    after = {tr.track_id: (tr.x, tr.y) for tr in app.world.all_tracks}
    assert set(after) == set(before)  # nothing cleared, IDs kept

    def rel(pose, x, y):
        c, s = math.cos(pose.theta), math.sin(pose.theta)
        return (c * (x - pose.x) + s * (y - pose.y), -s * (x - pose.x) + c * (y - pose.y))

    for tid, (x, y) in before.items():
        assert rel(new_pose, *after[tid]) == pytest.approx(rel(old.pose, x, y), abs=1e-6)


def test_tracks_are_cleared_only_when_the_delta_cannot_be_computed():
    app = _app()
    calls = []
    app.world.clear = lambda: calls.append(("clear",))
    app.world.reproject = lambda delta, since: calls.append(("reproject",)) or {}
    est = app.estimator
    t, _ = _drive(est, 10.0, 20, Pose2d(5.0, 4.0, 0.0))
    app._on_pose_epoch(est.update(t), t)
    est.recovery.pose_epoch += 1
    est.recovery.last_reset = {"kind": "new_origin", "delta": None}
    app._on_pose_epoch(est.update(t), t)
    assert calls == [("clear",)]
    assert app.pose_resets[-1]["cleared"] is True


def test_every_pose_step_correction_is_logged():
    """For retuning the thresholds: each step's departure from what the
    reported speeds predict is recorded (bounded)."""
    est = _est()
    t, p = _drive(est, 10.0, 50, Pose2d(5.0, 4.0, 0.0))
    est.add_pose_sample(PoseSample(t + DT, p, (1.0, 0.0, 0.0)), t + DT)
    est.add_pose_sample(PoseSample(t + 2 * DT, Pose2d(p.x + 0.004 + 0.12, p.y, 0.0)), t + 2 * DT)
    log = est.correction_log
    assert len(log) >= 1
    last = log[-1]
    assert last["m"] == pytest.approx(0.12, abs=1e-6)
    assert est.correction_stats()["count"] == len(log)
    assert est.correction_stats()["max_m"] == pytest.approx(0.12, abs=1e-6)
