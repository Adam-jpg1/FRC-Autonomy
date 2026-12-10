"""Shove recovery in the production PoseEstimator.

The simulated sensors are INDEPENDENT of each other: wheel odometry is
integrated from what the encoders saw (a shove is mostly invisible to them),
the gyro sees real rotation, and each tag frame is the true pose plus noise
as one tag would solve it.  Ground truth is never handed to the estimator.
"""

import math
import random

import pytest

from frc_perception.config import LocalizationConfig
from frc_perception.field_map import FieldMap
from frc_perception.geometry import wrap_angle
from frc_perception.localization import PoseEstimator, pose_difference
from frc_perception.types import Pose2d, TagPoseEstimate

DT = 0.02          # odometry period
FRAME_EVERY = 3    # a tag frame every 60 ms


class Rig:
    """Truth, encoder/gyro odometry and tag frames, all separately generated."""

    def __init__(self, x=3.0, y=4.0, theta=0.0, seed=1, **cfg):
        self.truth = Pose2d(x, y, theta)
        # The RIO odometry origin is arbitrary: start it somewhere else.
        self.odom = Pose2d(0.0, 0.0, 0.0)
        self.offset_theta = -theta
        self.t = 10.0
        self.k = 0
        self.seq = 0
        self.rng = random.Random(seed)
        self.est = PoseEstimator(LocalizationConfig(**cfg),
                                 FieldMap(tags={}, length_m=16.0, width_m=8.0, source_path="<test>"))
        self.log = []

    # -- physics ---------------------------------------------------------
    def drive(self, v=0.0, omega=0.0, cycles=1, tags=(1,), noise_m=0.02, tag_bias=None):
        for _ in range(cycles):
            self.move(v * DT, 0.0, omega * DT, wheels_see=1.0)
            self.cycle(tags, noise_m, tag_bias)

    def move(self, forward, left, dtheta, wheels_see=1.0, gyro_sees=1.0):
        """Move the truth in the robot frame; the encoders see ``wheels_see``
        of the translation, the gyro ``gyro_sees`` of the rotation."""
        th = self.truth.theta
        self.truth = Pose2d(self.truth.x + forward * math.cos(th) - left * math.sin(th),
                            self.truth.y + forward * math.sin(th) + left * math.cos(th),
                            wrap_angle(th + dtheta))
        oth = self.odom.theta
        f, l = forward * wheels_see, left * wheels_see
        self.odom = Pose2d(self.odom.x + f * math.cos(oth) - l * math.sin(oth),
                           self.odom.y + f * math.sin(oth) + l * math.cos(oth),
                           wrap_angle(oth + dtheta * gyro_sees))

    def shove(self, left_m, dtheta=0.0, wheels_see=0.03, steps=10):
        """A sideways push over ``steps`` cycles; the wheels barely register."""
        for _ in range(steps):
            self.move(0.0, left_m / steps, dtheta / steps, wheels_see=wheels_see)
            self.cycle(tags=())

    def cycle(self, tags=(1,), noise_m=0.02, tag_bias=None, deliver=True):
        self.t += DT
        self.k += 1
        self.est.update_odometry(self.odom, self.t - 5.0, self.t)
        if tags and self.k % FRAME_EVERY == 0 and deliver:
            self.offer(self.frame(tags, noise_m, tag_bias))
        pe = self.est.update(self.t)
        self.log.append((self.t, pe, self.truth))
        return pe

    def frame(self, tags, noise_m=0.02, tag_bias=None, capture_lag=0.03):
        self.seq += 1
        g = self.rng
        p = self.truth
        if tag_bias:
            p = Pose2d(p.x + tag_bias[0], p.y + tag_bias[1], p.theta)
        pose = Pose2d(p.x + g.gauss(0, noise_m), p.y + g.gauss(0, noise_m),
                      wrap_angle(p.theta + g.gauss(0, 0.01)))
        # Exposure 30 ms ago: the truth moved since.  The estimator compares at
        # capture time, so use the pose then (stationary in most tests).
        return TagPoseEstimate(pose=pose, timestamp=self.t - capture_lag, tag_ids=list(tags),
                               mean_distance_m=2.0, quality=0.8,
                               frame_keys=(("cam0", 0, self.seq),))

    def offer(self, est, capture_t=None):
        return self.est.add_tag_estimate(est, self.t, measurement_time=capture_t or est.timestamp)

    def error(self):
        pe = self.est.update(self.t)
        return pose_difference(pe.pose, self.truth)


def settle(rig, cycles=30):
    rig.drive(cycles=cycles)
    pe = rig.est.update(rig.t)
    assert pe.valid
    assert rig.error()[0] < 0.08
    rig.log.clear()


def test_small_shove_is_absorbed_by_normal_fusion():
    rig = Rig()
    settle(rig)
    rig.shove(0.25)
    rig.drive(cycles=150)
    rec = rig.est.recovery
    assert rec.resets == 0 and rec.state == "tracking"
    assert all(pe.valid for _, pe, _ in rig.log), "a small shove never invalidates the pose"
    assert rig.error()[0] < 0.08


def test_large_shove_REPRODUCTION_old_gate_rejects_the_correct_tag_forever():
    """The failure this work fixes: 2.4 m sideways, the outlier gate rejects
    every (correct) tag fix and the pose goes invalid and never recovers."""
    rig = Rig(recovery_enabled=False)
    settle(rig)
    rig.shove(2.4)
    rig.drive(cycles=400)
    pe = rig.est.update(rig.t)
    assert not pe.valid and "disagreement" in pe.invalid_reason
    assert rig.error()[0] > 2.0


@pytest.mark.parametrize("left_m", [-2.4, 1.0, 2.4])
def test_large_shove_recovers_and_stays_put(left_m):
    rig = Rig()
    settle(rig)
    rig.shove(left_m)
    t_shove = rig.t
    rig.drive(cycles=60)
    rec = rig.est.recovery
    assert rec.resets == 1 and rec.pose_epoch == 1
    reset = rec.last_reset
    assert reset["first_evidence_t"] > t_shove
    assert reset["t"] - reset["first_evidence_t"] < 0.5
    assert rig.error()[0] < 0.08
    # During recovery the pose was invalid (the app hard-stops on that).
    states = [pe.recovery_state for _, pe, _ in rig.log]
    assert "recovering" in states
    assert all(not pe.valid for _, pe, _ in rig.log if pe.recovery_state == "recovering")
    # The next roboRIO updates do NOT snap it back: drive and keep checking.
    for _ in range(100):
        rig.drive(v=0.8, omega=0.3, tags=())
        assert rig.error()[0] < 0.10
    assert rec.resets == 1


def test_shove_with_rotation_gyro_sees_turn_wheels_miss_translation():
    rig = Rig()
    settle(rig)
    rig.shove(1.5, dtheta=math.radians(60))
    rig.drive(cycles=60)
    assert rig.est.recovery.resets == 1
    e_m, e_rad = rig.error()
    assert e_m < 0.08 and e_rad < math.radians(3)


def test_single_bad_tag_is_a_false_alarm_not_a_reset():
    rig = Rig()
    settle(rig)
    rig.cycle(tags=(1,), deliver=False)
    rig.offer(rig.frame((7,), tag_bias=(1.5, 0.0)))   # one wild solve
    rig.drive(cycles=40)
    rec = rig.est.recovery
    assert rec.resets == 0 and rec.false_alarms == 1 and rec.state == "tracking"
    assert all(pe.recovery_state != "recovering" for _, pe, _ in rig.log)
    assert all(pe.valid for _, pe, _ in rig.log)


def test_duplicate_frames_count_once():
    rig = Rig()
    settle(rig)
    rig.shove(2.0)
    f = rig.frame((1,))
    for _ in range(8):
        rig.cycle(tags=())
        rig.offer(f)
    rec = rig.est.recovery
    assert rec.duplicate_frames == 7
    assert rec.resets == 0, "one frame offered 8 times is one frame of evidence"
    assert rec.state == "suspect"


def test_out_of_order_frames_are_compared_at_capture_time():
    rig = Rig()
    settle(rig)
    rig.shove(1.5)
    frames = []
    for _ in range(12):        # drive straight and buffer frames
        rig.move(0.8 * DT, 0.0, 0.0)
        rig.t += DT
        rig.k += 1
        rig.est.update_odometry(rig.odom, rig.t - 5.0, rig.t)
        if rig.k % 3 == 0:
            frames.append(rig.frame((1,), capture_lag=0.0))
    for f in reversed(frames):  # delivered newest-first
        rig.offer(f)
    rig.est.update(rig.t)
    assert rig.est.recovery.resets == 1
    assert rig.error()[0] < 0.08


def test_conflicting_tags_stay_inhibited_and_say_why():
    rig = Rig()
    settle(rig)
    rig.shove(2.0)
    for i in range(20):
        rig.cycle(tags=(), deliver=False)
        if i % 2:
            rig.offer(rig.frame((1,)))
        else:
            rig.offer(rig.frame((2,), tag_bias=(0.0, 1.0)))
    pe = rig.est.update(rig.t)
    assert not pe.valid and pe.recovery_state == "recovering"
    assert "conflicting" in pe.recovery_reason
    assert rig.est.recovery.resets == 0


def test_shove_while_tags_hidden_is_unobservable_until_reacquired():
    rig = Rig()
    settle(rig)
    rig.shove(1.5)
    rig.drive(cycles=100, tags=())
    pe = rig.est.update(rig.t)
    # Honest limitation: nothing disagrees yet, so nothing is detected.
    assert pe.valid and rig.est.recovery.first_evidence_t is None
    assert rig.error()[0] > 1.4
    t_reacquire = rig.t
    rig.drive(cycles=40)
    rec = rig.est.recovery
    assert rec.resets == 1 and rec.last_reset["first_evidence_t"] > t_reacquire
    assert rig.error()[0] < 0.08


def test_recovery_waits_for_frames_and_reports_it():
    rig = Rig()
    settle(rig)
    rig.shove(2.0)
    rig.drive(cycles=6)            # two frames: enough to suspect + enter
    rig.drive(cycles=60, tags=())  # then the tag goes out of view
    pe = rig.est.update(rig.t)
    assert not pe.valid
    assert "awaiting fresh tag frames" in pe.recovery_reason


def test_misplaced_tag_in_the_map_LIMITATION():
    """One tag surveyed 1 m off: repeated sightings of it agree with each
    other, so with that tag alone recovery adopts a wrong pose.  With an
    independent correct tag also visible the conflict is detected."""
    rig = Rig()
    settle(rig)
    rig.drive(cycles=60, tags=(5,), tag_bias=(0.0, 1.0))
    assert rig.est.recovery.resets == 1
    assert rig.error()[0] > 0.9            # a FALSE reset: the map is wrong

    rig2 = Rig()
    settle(rig2)
    for i in range(30):
        rig2.cycle(tags=(), deliver=False)
        rig2.offer(rig2.frame((5,), tag_bias=(0.0, 1.0)) if i % 2 else rig2.frame((1,)))
    assert rig2.est.recovery.resets == 0
    pe = rig2.est.update(rig2.t)
    assert not pe.valid and "ambiguous" in pe.recovery_reason


def test_heading_wrap_shove():
    rig = Rig(theta=math.pi - 0.05)
    settle(rig)
    rig.shove(1.2, dtheta=0.2)     # across +-pi
    rig.drive(cycles=60)
    assert rig.est.recovery.resets == 1
    assert rig.error()[1] < math.radians(3)


def test_clock_reset_during_recovery_returns_to_initialization():
    rig = Rig()
    settle(rig)
    rig.shove(2.0)
    rig.drive(cycles=6)
    assert rig.est.recovery.state == "recovering"
    rig.t += DT
    rig.est.update_odometry(rig.odom, 0.5, rig.t)   # RIO restarted
    assert rig.est.recovery.state == "tracking" and not rig.est.initialized


# ===========================================================================
# The whole production loop (PerceptionApp -> controller -> receiver), driven
# by the stress engine's independent encoder / gyro / tag simulation.
# ===========================================================================


def _run(tmp_path, case, overrides=None):
    from tools.stress.engine import run
    from tools.stress.evaluate import evaluate
    raw = run(case, 1, str(tmp_path / case.replace(":", "_")), overrides=overrides)
    return raw, evaluate(raw)


def test_app_large_shove_inhibits_every_axis_then_resumes_on_a_fresh_route(tmp_path):
    raw, ev = _run(tmp_path, "shove:skid_large")
    L = ev["localization"]
    assert all(c["passed"] for c in ev["checks"]), [c for c in ev["checks"] if not c["passed"]]
    rec_rows = [r for r in raw["timeline"] if (r.get("loc") or {}).get("state") == "recovering"]
    assert rec_rows, "recovery must have been entered"
    for r in rec_rows:
        assert r["pub"][:3] == [0.0, 0.0, 0.0], r          # published axes, not just the request
        assert r["stop"] == "localization_recovery" and r["hard"]
    assert L["new_route_t"] <= L["first_resumed_drive_t"]
    # the first cycle after the correction plans afresh
    i = next(i for i, r in enumerate(raw["timeline"]) if (r.get("loc") or {}).get("resets", 0) > 0)
    assert any(r.get("replan") == "localization_reset" for r in raw["timeline"][i:i + 3])


def test_app_REPRODUCTION_old_gate_without_recovery(tmp_path):
    """Same run with shove recovery switched off: the rover 'arrives' 2 m from
    the real goal and then declares the pose invalid for good."""
    raw, ev = _run(tmp_path, "shove:skid_large", {"localization.recovery_enabled": False})
    assert ev["localization"]["truth_to_goal_m"] > 1.5
    assert not raw["timeline"][-1]["pose_valid"]


def test_app_bad_frames_never_reset_or_stop(tmp_path):
    raw, ev = _run(tmp_path, "shove:bad_frames")
    L = ev["localization"]
    assert not L["resets"] and L["inhibited_s"] == 0.0
    assert L["duplicate_frames"] > 0
    assert all(c["passed"] for c in ev["checks"])


def test_world_tracks_seen_with_the_wrong_pose_are_moved():
    import math as m
    from frc_perception.config import WorldModelConfig
    from frc_perception.types import FieldObservation, ObjectRole
    from frc_perception.world_model import WorldModel
    w = WorldModel(WorldModelConfig())

    def obs(x, y, t):
        return FieldObservation(camera_id="c", timestamp=t, class_name="robot", role=ObjectRole.UNKNOWN,
                                confidence=0.9, x_field_m=x, y_field_m=y, range_m=2.0, quality=0.9,
                                frame_sequence=int(t * 50))
    w.update([obs(5.0, 1.0, 1.0)], 1.0)            # before the shove: placed with a good pose
    w.update([obs(2.0, 2.0, 1.0)], 1.0)
    w.update([obs(2.0, 2.0, 1.4)], 1.4)            # after it: placed with the wrong pose
    out = w.reproject((0.0, 1.0, 0.0), since=1.2)  # truth is 1 m further +y
    xy = sorted((round(t.x, 2), round(t.y, 2)) for t in w.all_tracks)
    assert out == {"reprojected": 1, "untouched": 1}
    assert (2.0, 3.0) in xy and (5.0, 1.0) in xy
    moved = next(t for t in w.all_tracks if abs(t.y - 3.0) < 1e-6)
    assert not moved.velocity_valid
