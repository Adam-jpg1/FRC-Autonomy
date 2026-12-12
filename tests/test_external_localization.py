"""K2 + K4: the team's fused pose is the truth (``localization.mode="external"``).

The team's CTRE Kalman estimator already fuses odometry with their
PhotonVision cameras.  In external mode the Jetson publishes that pose as
is: its own AprilTag corrections and shove recovery are bypassed, and
validity comes only from freshness (K4) and sanity checks.
"""

import math

import pytest

from frc_perception.config import LocalizationConfig
from frc_perception.localization import PoseEstimator
from frc_perception.types import LocalizationSource, Pose2d, PoseSample, TagPoseEstimate


def _external(**kw):
    cfg = LocalizationConfig(mode="external", **kw)
    return PoseEstimator(cfg, None)


def _feed(est, t0, n, dt=0.004, x0=2.0, vx=1.0, now=None):
    for i in range(n):
        t = t0 + i * dt
        est.add_pose_sample(PoseSample(t, Pose2d(x0 + vx * i * dt, 3.0, 0.2)), now if now else t + 0.003)
    return t0 + (n - 1) * dt


# -- K2 ----------------------------------------------------------------------


def test_external_pose_is_valid_without_any_tag_fix():
    est = _external()
    last = _feed(est, 10.0, 25)
    e = est.update(last + 0.01)
    assert e.valid, e.invalid_reason
    assert e.source is LocalizationSource.EXTERNAL
    assert e.pose.x == pytest.approx(2.0 + 24 * 0.004)


def test_tag_fixes_never_change_the_published_pose_in_external_mode():
    est = _external()
    last = _feed(est, 10.0, 25)
    before = est.update(last + 0.005).pose
    # Wildly different and perfectly consistent tag fixes, many of them:
    for k in range(40):
        accepted = est.add_tag_estimate(
            TagPoseEstimate(Pose2d(7.0, 1.0, 1.5), last, [1, 2, 3], quality=1.0), last + 0.005,
            measurement_time=last)
        assert accepted is False
    after = est.update(last + 0.005)
    assert (after.pose.x, after.pose.y, after.pose.theta) == (before.x, before.y, before.theta)
    assert est.correction.x == 0.0 and est.correction.y == 0.0 and est.correction.theta == 0.0
    assert est.recovery.state == "tracking"
    assert est.tag_rejections == {"external_mode": 40}


def test_history_answers_with_the_team_pose_at_capture_time():
    est = _external()
    last = _feed(est, 10.0, 25)
    est.update(last + 0.005)
    pose, why = est.pose_at(10.040)
    assert why == "" and pose.x == pytest.approx(2.0 + 0.040)


def test_fused_mode_is_unchanged_and_still_needs_a_tag_fix():
    est = PoseEstimator(LocalizationConfig(mode="fused"), None)
    last = _feed(est, 10.0, 25)
    e = est.update(last + 0.01)
    assert not e.valid and "AprilTag" in e.invalid_reason


def test_unknown_mode_is_rejected_by_validation():
    from frc_perception.config import load_config, validate_config

    cfg = load_config("frc_dual_color")
    cfg.localization.mode = "magic"
    issues = [i for i in validate_config(cfg) if i.where == "localization.mode"]
    assert issues and issues[0].severity == "FAIL"


# -- K4 ----------------------------------------------------------------------


def test_stale_stream_goes_invalid_within_the_timeout():
    est = _external(external_pose_timeout_s=0.1)
    last = _feed(est, 10.0, 25)
    assert est.update(last + 0.099).valid
    e = est.update(last + 0.101)
    assert not e.valid
    assert "stale" in e.invalid_reason and "100 ms" in e.invalid_reason


def test_freshness_is_the_sample_value_time_not_the_arrival_time():
    # A burst that ARRIVES now but was stamped 0.3 s ago is old data.
    est = _external(external_pose_timeout_s=0.1)
    last = _feed(est, 10.0, 25, now=10.4)
    e = est.update(10.4)
    assert not e.valid and "stale" in e.invalid_reason


def test_a_sample_from_the_future_is_not_trusted():
    est = _external(external_pose_timeout_s=0.1, external_pose_future_tolerance_s=0.02)
    _feed(est, 10.0, 5)
    e = est.update(9.9)  # newest sample is 0.116 s in our future: the offset is wrong
    assert not e.valid and "future" in e.invalid_reason


def test_no_samples_at_all_is_invalid_with_a_reason():
    e = _external().update(1.0)
    assert not e.valid and "no team pose" in e.invalid_reason


def test_stream_recovers_after_a_gap():
    est = _external(external_pose_timeout_s=0.1)
    last = _feed(est, 10.0, 25)
    assert not est.update(last + 0.5).valid
    last = _feed(est, last + 0.5, 10)
    assert est.update(last + 0.01).valid


def test_drive_timestamp_topic_is_only_a_diagnostic():
    # Nothing in the estimator accepts a CTRE clock value; samples carry
    # Jetson monotonic time only.
    import inspect

    assert "rio" not in inspect.signature(PoseEstimator.add_pose_sample).parameters
