"""Pose estimation: roboRIO odometry corrected by AprilTag fixes.

WHAT THIS IS
------------
The roboRIO's odometry is the continuous backbone: it is smooth, it never
drops out mid-motion, and it is available at a much higher rate than
vision.  AprilTags supply the absolute truth that odometry lacks, but only
intermittently and with an error that grows quickly with tag distance.

The two are combined by a **complementary correction**, not a Kalman
filter and not an average.  The estimator holds one SE(2) correction
transform ``C`` and publishes

    fused = C  o  odometry

Each accepted tag fix produces the correction that would make the fused
pose match the tag pose exactly; ``C`` is moved a configurable fraction of
the way there and the resulting pose step is clamped.  Between fixes, the
fused pose moves exactly as odometry moves, so the robot never stutters.

This is honestly weaker than a proper filter: it has no covariance, it
cannot weight a fix by its uncertainty except through a scalar quality
term, and it does not model odometry drift rate.  It is chosen because
its failure modes are obvious and a student can reason about them at 2 am
in a pit.  :class:`PoseEstimator` is small and its interface is narrow, so
replacing it with a real filter later is a contained change.

WHAT IT REFUSES TO DO
---------------------
* It never averages two poses that disagree wildly.  Beyond
  ``disagreement_reject_*`` the tag fix is not blended at all, and if the
  disagreement persists the pose is declared INVALID rather than snapped.
* It never treats a repeated NetworkTables read as evidence of freshness.
  Odometry is fresh only while the RIO's own timestamp keeps ADVANCING.
* It never reports ``valid`` merely because it has numbers.  See
  :meth:`PoseEstimator.update` for the full list of invalidating
  conditions.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

from .config import LocalizationConfig
from .field_map import FieldMap
from .geometry import wrap_angle
from .logging_setup import StateLogger
from .timing import AlignedTime, ClockAligner, PoseHistory
from .types import (
    LocalizationSource,
    OdometryReading,
    Pose2d,
    PoseEstimate,
    PoseSample,
    TagPoseEstimate,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SE(2) helpers (pure functions -- unit tested)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SE2:
    """A 2D rigid transform used as the odometry correction."""

    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0

    @staticmethod
    def identity() -> "SE2":
        return SE2()


def se2_apply(transform: SE2, pose: Pose2d) -> Pose2d:
    """Apply ``transform`` to ``pose`` (transform o pose)."""
    c, s = math.cos(transform.theta), math.sin(transform.theta)
    return Pose2d(
        x=transform.x + c * pose.x - s * pose.y,
        y=transform.y + s * pose.x + c * pose.y,
        theta=wrap_angle(transform.theta + pose.theta),
    )


def se2_compose(a: SE2, b: SE2) -> SE2:
    """``a o b``: apply ``b`` first, then ``a``."""
    c, s = math.cos(a.theta), math.sin(a.theta)
    return SE2(x=a.x + c * b.x - s * b.y, y=a.y + s * b.x + c * b.y, theta=wrap_angle(a.theta + b.theta))


def se2_correction_between(target: Pose2d, source: Pose2d) -> SE2:
    """The transform ``C`` with ``C o source == target``."""
    theta = wrap_angle(target.theta - source.theta)
    c, s = math.cos(theta), math.sin(theta)
    return SE2(
        x=target.x - (c * source.x - s * source.y),
        y=target.y - (s * source.x + c * source.y),
        theta=theta,
    )


def se2_blend(current: SE2, measured: SE2, alpha_translation: float, alpha_heading: float) -> SE2:
    """Move ``current`` a fraction of the way toward ``measured``."""
    return SE2(
        x=current.x + alpha_translation * (measured.x - current.x),
        y=current.y + alpha_translation * (measured.y - current.y),
        theta=wrap_angle(
            current.theta + alpha_heading * wrap_angle(measured.theta - current.theta)
        ),
    )


def robot_to_field_velocity(vx: float, vy: float, theta: float) -> Tuple[float, float]:
    """Rotate a ROBOT-relative velocity by the robot heading into the field frame."""
    c, s = math.cos(theta), math.sin(theta)
    return (c * vx - s * vy, s * vx + c * vy)


def pose_difference(a: Pose2d, b: Pose2d) -> Tuple[float, float]:
    """(translation distance, |heading difference|) between two poses."""
    return (math.hypot(a.x - b.x, a.y - b.y), abs(wrap_angle(a.theta - b.theta)))


def se2_compose(a: SE2, b: SE2) -> SE2:
    """``a o b``."""
    p = se2_apply(a, Pose2d(b.x, b.y, b.theta))
    return SE2(p.x, p.y, p.theta)


def se2_inverse(a: SE2) -> SE2:
    c, s = math.cos(a.theta), math.sin(a.theta)
    return SE2(-(c * a.x + s * a.y), -(-s * a.x + c * a.y), wrap_angle(-a.theta))


# ---------------------------------------------------------------------------
# Shove recovery bookkeeping
# ---------------------------------------------------------------------------


def _ids(ids) -> str:
    return ", ".join(str(i) for i in sorted(ids)) or "none"


@dataclass
class RecoveryEvidence:
    """One distinct tag frame offered while the pose was in question."""

    capture_t: float
    received_t: float
    frame_keys: Tuple[Tuple[Any, ...], ...]
    tag_ids: Tuple[int, ...]
    #: The odometry-to-field correction this frame implies at ITS capture
    #: time.  Carried to the latest odometry sample it gives the robot's
    #: pose now, so frames taken while the robot moved are comparable.
    implied: SE2
    tag_pose: Pose2d
    agrees_current: bool
    error_m: float
    error_rad: float
    estimate: TagPoseEstimate


@dataclass
class RecoveryStatus:
    state: str = "tracking"           # tracking | suspect | recovering
    reason: str = ""
    #: Local receive time / capture time of the first disagreeing frame.
    first_evidence_t: Optional[float] = None
    first_evidence_capture_t: Optional[float] = None
    entered_t: Optional[float] = None
    #: Capture time of the last fix that AGREED with the pose; the shove (if
    #: any) happened after it.  Observations since then were projected with
    #: a pose that may have been wrong.
    last_consistent_t: Optional[float] = None
    evidence_frames: int = 0
    evidence_tags: Tuple[int, ...] = ()
    spread_m: float = 0.0
    need_frames: int = 0
    pose_epoch: int = 0
    resets: int = 0
    false_alarms: int = 0
    duplicate_frames: int = 0
    ineligible_frames: int = 0
    last_reset: Optional[Dict[str, Any]] = None
    candidate: Optional[Tuple[float, float, float]] = None
    last_frame_t: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state, "reason": self.reason,
            "first_evidence_t": self.first_evidence_t,
            "first_evidence_capture_t": self.first_evidence_capture_t,
            "entered_t": self.entered_t, "last_consistent_t": self.last_consistent_t,
            "evidence_frames": self.evidence_frames, "evidence_tags": list(self.evidence_tags),
            "need_frames": self.need_frames,
            "spread_m": round(self.spread_m, 3), "pose_epoch": self.pose_epoch,
            "resets": self.resets, "false_alarms": self.false_alarms,
            "duplicate_frames": self.duplicate_frames, "ineligible_frames": self.ineligible_frames,
            "candidate": list(self.candidate) if self.candidate else None,
            "last_reset": self.last_reset,
        }


# ---------------------------------------------------------------------------
# Odometry freshness
# ---------------------------------------------------------------------------


class OdometryMonitor:
    """Tracks whether the roboRIO's odometry stream is actually alive.

    Freshness is decided ONLY by the RIO-published timestamp advancing.
    Reading the same value ten thousand times does not make it fresh, and
    that is the exact failure this class exists to catch: when robot code
    crashes or the NT publisher stops, the last values sit in the table
    looking perfectly plausible forever.
    """

    def __init__(self, cfg: LocalizationConfig) -> None:
        self.cfg = cfg
        self._reading: Optional[OdometryReading] = None
        self._last_rio_timestamp: Optional[float] = None
        self._last_change_time: Optional[float] = None
        self._backward_jumps: int = 0

    @property
    def reading(self) -> Optional[OdometryReading]:
        return self._reading

    @property
    def backward_jumps(self) -> int:
        return self._backward_jumps

    def update(
        self, pose: Pose2d, rio_timestamp: float, now: float
    ) -> Optional[OdometryReading]:
        """Record one odometry sample.  Returns the stored reading.

        A timestamp that goes BACKWARD means the RIO restarted its clock.
        That counts as a change (the stream is alive) but is counted and
        reported, because the pose that comes with it is usually a reset
        pose and any accumulated correction is now meaningless.
        """
        if not pose.is_finite() or not math.isfinite(rio_timestamp):
            return self._reading

        changed = (
            self._last_rio_timestamp is None or rio_timestamp != self._last_rio_timestamp
        )
        if (
            self._last_rio_timestamp is not None
            and rio_timestamp < self._last_rio_timestamp
        ):
            self._backward_jumps += 1
            logger.warning(
                "odometry: RIO timestamp went backward (%.3f -> %.3f); "
                "robot code probably restarted",
                self._last_rio_timestamp, rio_timestamp,
            )
        if changed:
            self._last_rio_timestamp = rio_timestamp
            self._last_change_time = now

        self._reading = OdometryReading(
            pose=pose,
            rio_timestamp=rio_timestamp,
            local_time_of_change=self._last_change_time if self._last_change_time is not None else now,
        )
        return self._reading

    def is_fresh(self, now: float) -> bool:
        if self._reading is None or self._last_change_time is None:
            return False
        return (now - self._last_change_time) <= self.cfg.odometry_stale_timeout_s

    def age_s(self, now: float) -> float:
        if self._last_change_time is None:
            return float("inf")
        return now - self._last_change_time


# ---------------------------------------------------------------------------
# The estimator
# ---------------------------------------------------------------------------


class PoseEstimator:
    """Odometry backbone + AprilTag correction + the pose-validity gate."""

    def __init__(self, cfg: LocalizationConfig, field_map: Optional[FieldMap] = None) -> None:
        self.cfg = cfg
        self.field_map = field_map
        self.odometry = OdometryMonitor(cfg)
        self._states = StateLogger(logger)

        self._correction = SE2.identity()
        self._initialized = False

        #: The most recent estimate OFFERED, accepted or not (diagnostics).
        self._last_tag_estimate: Optional[TagPoseEstimate] = None
        #: The most recent estimate ACCEPTED. This is the only one that may
        #: ever be published as a pose -- a rejected fix is rejected.
        self._last_accepted_tag_estimate: Optional[TagPoseEstimate] = None
        self._last_accepted_tag_time: Optional[float] = None
        self._disagreement_since: Optional[float] = None

        #: RIO clock -> Jetson monotonic.  Never subtract the two directly.
        self.clock = ClockAligner(
            window=cfg.clock_offset_window,
            reset_threshold_s=cfg.clock_reset_threshold_s,
            latency_limit_s=cfg.odometry_latency_limit_s,
        )
        #: Raw odometry poses, stamped in the LOCAL clock.
        self.odom_history = PoseHistory(cfg.pose_history_s, cfg.max_pose_extrapolation_s)
        self.last_odom_time: Optional[AlignedTime] = None
        #: Why time-aligned tag fixes were refused (published for debugging).
        self.tag_rejections: Dict[str, int] = {}
        self.clock_resets = 0

        self.translation_disagreement_m: float = 0.0
        self.heading_disagreement_rad: float = 0.0
        self.accepted_fixes: int = 0
        self.rejected_fixes: int = 0
        #: Shove recovery.  The estimator is the ONE owner of the
        #: odometry-to-field correction: recovery replaces it here and
        #: nowhere else (the roboRIO's odometry is never rewritten).
        self.recovery = RecoveryStatus()
        self._evidence: List[RecoveryEvidence] = []
        self._seen_keys: Deque[Tuple[Any, ...]] = deque(maxlen=max(16, cfg.recovery_seen_frames))
        self._seen_set: set = set()
        self._last_speeds: Optional[Tuple[float, float, float]] = None
        #: K6: the last reset detected in the team pose stream (or None).
        self.last_discontinuity: Optional[Dict[str, Any]] = None
        #: Frame corrections not yet applied to the world model (see
        #: compensate_pose_corrections); popped by the app each cycle.
        self._pending_frame_correction: Optional[SE2] = None
        self.frame_corrections = 0
        self.discontinuities = 0
        self.correction_log: Deque[Dict[str, float]] = deque(maxlen=max(1, int(self.cfg.correction_log_size)))
        self._last_estimate = PoseEstimate(
            pose=Pose2d(), valid=False, source=LocalizationSource.NONE, timestamp=0.0,
            invalid_reason="not initialized",
        )

    # -- introspection -----------------------------------------------------

    @property
    def correction(self) -> SE2:
        return self._correction

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def last_estimate(self) -> PoseEstimate:
        return self._last_estimate

    def fused_from(self, odom_pose: Pose2d) -> Pose2d:
        return se2_apply(self._correction, odom_pose)

    # -- inputs ------------------------------------------------------------

    @property
    def mode(self) -> str:
        return self.cfg.mode

    def update_odometry(self, pose: Pose2d, rio_timestamp: float, now: float) -> None:
        if self.cfg.mode == "tags_only":
            return
        previous = self.odometry.reading
        self.odometry.update(pose, rio_timestamp, now)
        reading = self.odometry.reading
        if reading is None or reading is previous:
            return
        if previous is not None and rio_timestamp == previous.rio_timestamp:
            return  # a repeated NT read is not a new sample
        aligned = self.clock.observe(rio_timestamp, now)
        if aligned.reset:
            self._on_clock_reset(rio_timestamp)
        self.last_odom_time = aligned
        self.odom_history.add(aligned.local_time, pose)

    def add_pose_sample(self, sample: PoseSample, now: float) -> None:
        """One sample of the team's pose stream (``DriveState/Pose``).

        Its time is ALREADY Jetson monotonic (the NT value time converted
        with the measured ntcore offset), so it goes straight into the
        history -- no RIO-clock alignment, which would add the minimum
        transport latency as a bias.  A time going backwards means the
        stream restarted (robot code restart); it is handled like a RIO
        clock reset.
        """
        if self.cfg.mode == "tags_only":
            return
        previous = self.odometry.reading
        if previous is not None and sample.t == previous.rio_timestamp:
            return  # the same NT value seen twice
        self.odometry.update(sample.pose, sample.t, now)
        if self.odometry.reading is previous:
            return  # rejected (non-finite)
        if previous is not None and sample.t < previous.rio_timestamp:
            self._on_clock_reset(sample.t)
        elif previous is not None and self.cfg.mode == "external":
            self._log_correction(previous.pose, previous.rio_timestamp, sample)
            before = self.discontinuities
            self._check_discontinuity(previous.pose, previous.rio_timestamp, sample, now)
            if self.discontinuities == before and self.cfg.compensate_pose_corrections:
                self._compensate_correction(previous.pose, previous.rio_timestamp, sample)
        self.last_odom_time = AlignedTime(sample.t, "nt_value_time", 0.0)
        self.odom_history.add(sample.t, sample.pose)
        self._last_speeds = sample.speeds_robot

    def _log_correction(self, old: Pose2d, old_t: float, sample: PoseSample) -> None:
        """Record how far this step departs from what the previous speeds
        predict: the size of the team's vision correction (plus speed noise)
        in this step.  Kept bounded, for retuning the K6 thresholds against
        the sim and, later, real logs."""
        speeds = self._last_speeds
        if speeds is None:
            return
        dt = sample.t - old_t
        if not (0.0 < dt <= 0.1):
            return
        vx, vy, omega = speeds
        c, s = math.cos(old.theta), math.sin(old.theta)
        ex = old.x + (c * vx - s * vy) * dt
        ey = old.y + (s * vx + c * vy) * dt
        eth = old.theta + omega * dt
        m = math.hypot(sample.pose.x - ex, sample.pose.y - ey)
        rad = abs(wrap_angle(sample.pose.theta - eth))
        if not (math.isfinite(m) and math.isfinite(rad)):
            return
        self.correction_log.append({"t": sample.t, "dt": dt, "m": m, "rad": rad})

    def _compensate_correction(self, old: Pose2d, old_t: float, sample: PoseSample) -> None:
        """Move the history by the part of this step the speeds do not explain."""
        speeds = self._last_speeds
        dt = sample.t - old_t
        if speeds is None or not (0.0 < dt <= 0.1):
            return
        vx, vy, omega = speeds
        c, s = math.cos(old.theta), math.sin(old.theta)
        predicted = Pose2d(old.x + (c * vx - s * vy) * dt, old.y + (s * vx + c * vy) * dt,
                           wrap_angle(old.theta + omega * dt))
        if not predicted.is_finite():
            return
        m = math.hypot(sample.pose.x - predicted.x, sample.pose.y - predicted.y)
        rad = abs(wrap_angle(sample.pose.theta - predicted.theta))
        if m < self.cfg.frame_correction_min_m and rad < self.cfg.frame_correction_min_rad:
            return
        step = se2_correction_between(sample.pose, predicted)
        # The predicted pose and every earlier sample were in the old frame.
        self.odom_history.transform(lambda p: se2_apply(step, p))
        pending = self._pending_frame_correction
        self._pending_frame_correction = step if pending is None else se2_compose(step, pending)
        self.frame_corrections += 1

    def pop_frame_correction(self) -> Optional[SE2]:
        """The accumulated frame correction since the last call, or None."""
        pending, self._pending_frame_correction = self._pending_frame_correction, None
        return pending

    def correction_stats(self) -> Dict[str, float]:
        """Summary of :attr:`correction_log` (sizes in m and rad)."""
        log = list(self.correction_log)
        if not log:
            return {"count": 0}
        ms = sorted(r["m"] for r in log)
        rads = sorted(r["rad"] for r in log)

        def q(v, f):
            return v[min(len(v) - 1, int(f * (len(v) - 1) + 0.5))]

        return {"count": len(log), "p50_m": q(ms, 0.5), "p95_m": q(ms, 0.95), "p99_m": q(ms, 0.99),
                "max_m": ms[-1], "p95_rad": q(rads, 0.95), "max_rad": rads[-1]}

    def _check_discontinuity(self, old: Pose2d, old_t: float, sample: PoseSample, now: float) -> None:
        """K6: is this step motion, or did the team reset their pose?

        Translation beyond what the robot can drive in ``dt`` is a NEW
        ORIGIN (auto-start resetPose); a heading step alone is a RE-SEED of
        the same physical robot (seedFieldCentric).  Either way the robot
        did not physically move, so field-frame tracks are moved by the
        old-to-new pose delta (they keep their place relative to the
        robot; a false trigger is cheap).  The history is cleared (never
        interpolate across a reset) and the pose epoch advances, so the
        route is re-planned.
        """
        cfg = self.cfg
        dt = max(0.0, sample.t - old_t)
        jump_m = math.hypot(sample.pose.x - old.x, sample.pose.y - old.y)
        jump_rad = abs(math.atan2(math.sin(sample.pose.theta - old.theta),
                                  math.cos(sample.pose.theta - old.theta)))
        allow_m = cfg.max_robot_speed_mps * dt + cfg.pose_jump_tolerance_m
        allow_rad = cfg.pose_heading_jump_limit_rad + cfg.max_robot_omega_radps * dt
        if jump_m <= allow_m and jump_rad <= allow_rad:
            return
        kind = "new_origin" if jump_m > allow_m else "reseed"
        delta = se2_correction_between(sample.pose, old)
        rec = self.recovery
        rec.pose_epoch += 1
        reset = {
            "t": now, "epoch": rec.pose_epoch, "cause": "team_pose_discontinuity", "kind": kind,
            "from": [round(old.x, 3), round(old.y, 3), round(old.theta, 4)],
            "to": [round(sample.pose.x, 3), round(sample.pose.y, 3), round(sample.pose.theta, 4)],
            "jump_m": jump_m, "jump_rad": jump_rad, "dt_s": dt,
            "allow_m": allow_m, "allow_rad": allow_rad,
            "delta": [delta.x, delta.y, delta.theta], "suspect_since": None,
        }
        self.last_discontinuity = reset
        rec.last_reset = reset
        self.discontinuities += 1
        self.odom_history.clear()
        logger.warning(
            "localization: team pose %s: jumped %.2f m / %.1f deg in %.0f ms (allowed %.2f m / %.1f deg); "
            "history cleared, tracks %s, route re-planned",
            "NEW ORIGIN (resetPose?)" if kind == "new_origin" else "RE-SEEDED (seedFieldCentric?)",
            jump_m, math.degrees(jump_rad), dt * 1000, allow_m, math.degrees(allow_rad),
            "moved with the frame",
        )

    def _on_clock_reset(self, rio_timestamp: float) -> None:
        """The RIO clock went backwards (robot code restarted).

        Its odometry origin is probably reset too, so the accumulated
        correction and the history are meaningless.  Both are dropped and,
        when tag initialization is required, the pose stays INVALID until a
        new tag fix re-anchors it.  Recovery is automatic.
        """
        self.clock_resets += 1
        self.odom_history.clear()
        self._correction = SE2.identity()
        self._initialized = False
        self._last_accepted_tag_estimate = None
        self._last_accepted_tag_time = None
        self._disagreement_since = None
        self._evidence.clear()
        if self.recovery.state != "tracking":
            self.recovery.state, self.recovery.reason = "tracking", ""
        logger.warning(
            "localization: RIO CLOCK RESET detected (rio t=%.3f); correction and pose "
            "history cleared -- awaiting a fresh AprilTag fix", rio_timestamp,
        )

    def pose_at(self, t: float) -> Tuple[Optional[Pose2d], str]:
        """Best fused pose at local time ``t``, or ``(None, reason)``.

        Uses the CURRENT correction on the odometry pose interpolated at
        ``t`` -- the correction is our best knowledge of the odometry
        frame's offset, so it applies to the past as well.
        """
        if not self._last_estimate.valid:
            return None, "pose_invalid"
        if self._last_estimate.source is LocalizationSource.TAG_ONLY:
            tag_time = self._last_accepted_tag_time
            if tag_time is not None and abs(t - tag_time) <= self.cfg.max_pose_extrapolation_s:
                return self._last_estimate.pose, ""
            return None, "tag_only_no_history"
        odom_pose, reason = self.odom_history.sample(t)
        if odom_pose is None:
            return None, reason
        return self.fused_from(odom_pose), ""

    def _reject_tag(self, reason: str) -> bool:
        self.rejected_fixes += 1
        self.tag_rejections[reason] = self.tag_rejections.get(reason, 0) + 1
        self._states.log_value("tag_reject", reason, "tag pose rejected", logging.WARNING)
        return False

    def add_tag_estimate(
        self,
        estimate: Optional[TagPoseEstimate],
        now: float,
        measurement_time: Optional[float] = None,
    ) -> bool:
        """Offer an AprilTag pose to the estimator.

        ``measurement_time`` (local clock) is when the tag's FRAME was
        exposed.  When given -- the application always gives it -- the fix
        is compared with the odometry AT THAT TIME, and a fix older than
        ``tag_max_age_s`` or outside the pose history is rejected.  When
        omitted (v1 callers) it is compared with the latest odometry.

        Returns True if it was accepted into the correction.  Rejection is
        never silent: the reason is logged as a state transition and the
        counters are published over NetworkTables.
        """
        if self.cfg.mode == "external":
            # The team's estimator already fuses their PhotonVision cameras;
            # a second correction on top would fight it (K2).
            self._last_tag_estimate = estimate
            return self._reject_tag("external_mode")
        if estimate is None:
            return False
        keys = tuple(estimate.frame_keys or ())
        if keys and all(k in self._seen_set for k in keys):
            # The same camera frame offered again (repeat read, or the same
            # result re-sent): a frame is ONE measurement.
            self.recovery.duplicate_frames += 1
            return self._reject_tag("duplicate_frame")
        for k in keys:
            if k not in self._seen_set:
                if len(self._seen_keys) == self._seen_keys.maxlen:
                    self._seen_set.discard(self._seen_keys[0])
                self._seen_keys.append(k)
                self._seen_set.add(k)
        self._last_tag_estimate = estimate

        if not estimate.pose.is_finite():
            self.rejected_fixes += 1
            self._states.log_value("tag_reject", "non_finite", "tag pose rejected", logging.WARNING)
            return False

        if self.field_map is not None and not self.field_map.contains_point(
            estimate.pose.x, estimate.pose.y, self.cfg.field_bounds_margin_m
        ):
            self.rejected_fixes += 1
            self._states.log_value("tag_reject", "off_field", "tag pose rejected", logging.WARNING)
            return False

        odom = self.odometry.reading
        odom_pose_at_fix = odom.pose if odom is not None else None
        if measurement_time is not None:
            if now - measurement_time > self.cfg.tag_max_age_s:
                return self._reject_tag("too_old")
            if measurement_time > now + 1e-6:
                return self._reject_tag("from_the_future")
            if odom is not None and self.odometry.is_fresh(now):
                odom_pose_at_fix, why = self.odom_history.sample(measurement_time)
                if odom_pose_at_fix is None:
                    return self._reject_tag("outside_pose_window:" + why)
        if odom is None or not self.odometry.is_fresh(now):
            # No usable odometry: adopt the tag pose outright. There is
            # nothing to disagree with, and a tag fix is far better than
            # nothing. The correction is set so that if odometry comes
            # back, the fused pose is continuous from here.
            self._correction = se2_correction_between(
                estimate.pose, odom.pose if odom else Pose2d()
            )
            self._accept(estimate, now, "adopted (no fresh odometry)")
            return True

        if not self._initialized:
            # First fix. The RIO's odometry origin is arbitrary until vision
            # anchors it, so a large offset here is EXPECTED and must not be
            # treated as a disagreement -- and blending toward it from an
            # identity correction would leave the robot lost for seconds.
            self._correction = se2_correction_between(estimate.pose, odom_pose_at_fix)
            self._accept(estimate, now, "initial fix adopted")
            return True

        current_fused = self.fused_from(odom_pose_at_fix)
        translation_error, heading_error = pose_difference(estimate.pose, current_fused)
        self.translation_disagreement_m = translation_error
        self.heading_disagreement_rad = heading_error

        if self.cfg.recovery_enabled:
            capture_t = measurement_time if measurement_time is not None else now
            handled = self._recovery_offer(
                estimate, odom_pose_at_fix, capture_t, now, translation_error, heading_error)
            if handled is not None:
                return handled

        over_reject = (
            translation_error > self.cfg.disagreement_reject_m
            or heading_error > self.cfg.disagreement_reject_rad
        )
        over_warn = (
            translation_error > self.cfg.disagreement_warn_m
            or heading_error > self.cfg.disagreement_warn_rad
        )

        if over_reject:
            if self._disagreement_since is None:
                self._disagreement_since = now
            self.rejected_fixes += 1
            self._states.log(
                "disagreement_reject", False,
                "localization disagreement resolved",
                f"LARGE LOCALIZATION DISAGREEMENT: tag vs fused "
                f"{translation_error:.2f} m / {math.degrees(heading_error):.1f} deg "
                f"(tags={estimate.tag_ids}); tag fix NOT applied",
            )
            return False

        self._disagreement_since = None
        self._states.log(
            "disagreement_reject", True,
            "localization disagreement resolved", "large localization disagreement",
        )
        if over_warn:
            self._states.log(
                "disagreement_warn", False,
                "localization disagreement back within limits",
                f"localization disagreement {translation_error:.2f} m / "
                f"{math.degrees(heading_error):.1f} deg",
            )
        else:
            self._states.log(
                "disagreement_warn", True,
                "localization disagreement back within limits",
                "localization disagreement",
            )

        alpha_translation = self.cfg.correction_alpha_translation
        alpha_heading = self.cfg.correction_alpha_heading
        if self.cfg.scale_alpha_by_quality:
            quality = max(0.0, min(1.0, estimate.quality))
            alpha_translation *= quality
            alpha_heading *= quality

        measured = se2_correction_between(estimate.pose, odom_pose_at_fix)
        candidate = se2_blend(self._correction, measured, alpha_translation, alpha_heading)
        candidate = self._clamp_step(candidate, odom_pose_at_fix)
        self._correction = candidate
        if measurement_time is not None:
            self.recovery.last_consistent_t = max(self.recovery.last_consistent_t or -math.inf,
                                                  measurement_time)
        else:
            self.recovery.last_consistent_t = now
        self._accept(estimate, now, "")
        return True

    # -- shove recovery ----------------------------------------------------

    def _recovery_eligible(self, estimate: TagPoseEstimate) -> str:
        cfg = self.cfg
        if estimate.quality < cfg.recovery_min_quality:
            return f"quality {estimate.quality:.2f} < {cfg.recovery_min_quality:.2f}"
        if estimate.mean_distance_m > cfg.recovery_max_tag_distance_m:
            return f"tag {estimate.mean_distance_m:.1f} m away > {cfg.recovery_max_tag_distance_m:.1f} m"
        if (cfg.recovery_max_pose_error is not None and estimate.max_pose_error is not None
                and estimate.max_pose_error > cfg.recovery_max_pose_error):
            return f"ambiguous solve (pose_err {estimate.max_pose_error:.2e})"
        return ""

    def _recovery_offer(self, estimate: TagPoseEstimate, odom_pose_at_fix: Pose2d,
                        capture_t: float, now: float, err_m: float, err_rad: float) -> Optional[bool]:
        """Route one fix through shove recovery.

        Returns None when the fix should be blended normally (it agrees and
        nothing is in question), otherwise whether it was accepted.
        """
        cfg = self.cfg
        rec = self.recovery
        disagrees = err_m > cfg.recovery_trigger_m or err_rad > cfg.recovery_trigger_rad
        if not disagrees and rec.state == "tracking":
            return None
        why_not = self._recovery_eligible(estimate)
        if why_not:
            rec.ineligible_frames += 1
            if disagrees:
                # A poor fix that disagrees is not blended either: averaging
                # it in would drag a correct pose toward a bad solve.
                return self._reject_tag("recovery_ineligible")
            return None if rec.state == "tracking" else False
        self._evidence.append(RecoveryEvidence(
            capture_t=capture_t, received_t=now, frame_keys=tuple(estimate.frame_keys or ()),
            tag_ids=tuple(estimate.tag_ids), implied=se2_correction_between(estimate.pose, odom_pose_at_fix),
            tag_pose=estimate.pose, agrees_current=not disagrees, error_m=err_m, error_rad=err_rad,
            estimate=estimate))
        if disagrees and rec.first_evidence_t is None:
            rec.first_evidence_t, rec.first_evidence_capture_t = now, capture_t
        accepted = self._recovery_evaluate(now)
        if accepted:
            return True
        if rec.state == "tracking":
            return None if not disagrees else False   # cancelled: blend this agreeing frame
        self.rejected_fixes += 1
        return False

    def _clusters(self, frames: List[RecoveryEvidence], odom_now: Pose2d):
        """Greedy consistent groups of implied CURRENT poses, biggest first."""
        poses = [se2_apply(e.implied, odom_now) for e in frames]
        remaining = list(range(len(frames)))
        groups = []
        while remaining:
            best: List[int] = []
            for i in sorted(remaining, key=lambda j: -frames[j].capture_t):
                members = [j for j in remaining
                           if pose_difference(poses[i], poses[j])[0] <= self.cfg.recovery_agree_m
                           and pose_difference(poses[i], poses[j])[1] <= self.cfg.recovery_agree_rad]
                if len(members) > len(best):
                    best = members
            groups.append(best)
            remaining = [j for j in remaining if j not in best]
        return [[frames[j] for j in g] for g in groups], poses

    def _recovery_evaluate(self, now: float) -> bool:
        cfg = self.cfg
        rec = self.recovery
        odom = self.odometry.reading
        if odom is None:
            return False
        newest = max(e.capture_t for e in self._evidence)
        rec.last_frame_t = now
        # Old evidence is forgotten (bounded memory).  Leaving RECOVERING still
        # needs positive evidence: agreeing frames, never mere silence.
        self._evidence = [e for e in self._evidence
                          if newest - e.capture_t <= cfg.recovery_evidence_window_s]
        alt = [e for e in self._evidence if not e.agrees_current]
        cur = [e for e in self._evidence if e.agrees_current]
        if not alt:
            if rec.state == "suspect" or len(cur) >= cfg.recovery_clear_frames:
                self._recovery_cancel(now, f"{len(cur)} recent frames agree with the current pose")
            else:
                rec.reason = "ambiguous: the disagreeing frames aged out; waiting for more frames"
            return False
        groups, _ = self._clusters(alt, odom.pose)
        # The hypothesis to test is the one the NEWEST frames support: frames
        # taken while the robot was still being pushed imply a sequence of
        # poses and are superseded, not a competing story.
        newest_alt = max(e.capture_t for e in alt)
        best = next((g for g in groups if any(e.capture_t == newest_alt for e in g)), groups[0])
        if len(groups[0]) > len(best):
            best = groups[0] if max(e.capture_t for e in groups[0]) > min(e.capture_t for e in best) else best
        best_first = min(e.capture_t for e in best)
        # Only another group seen DURING this one's run is a conflict.
        overlapping = [g for g in groups if g is not best and max(e.capture_t for e in g) > best_first]
        runner = max(overlapping, key=len) if overlapping else []
        best_last = max(e.capture_t for e in best)
        ids = sorted({i for e in best for i in e.tag_ids})
        need = cfg.recovery_accept_frames_multi if len(ids) >= 2 else cfg.recovery_accept_frames
        span = best_last - best_first
        implied_now = [se2_apply(e.implied, odom.pose) for e in best]
        cx = sum(p.x for p in implied_now) / len(implied_now)
        cy = sum(p.y for p in implied_now) / len(implied_now)
        from .apriltag_locator import circular_mean   # local: avoid a cycle at import
        ct = wrap_angle(circular_mean([p.theta for p in implied_now]))
        spread = max(math.hypot(p.x - cx, p.y - cy) for p in implied_now)
        # Frames that agree with the OLD pose are a competing story only if
        # they do NOT also fit this hypothesis (near the trigger threshold one
        # tag's noisy frames can land on both sides of it).
        centroid = Pose2d(cx, cy, ct)

        def fits(e: RecoveryEvidence) -> bool:
            d_m, d_rad = pose_difference(se2_apply(e.implied, odom.pose), centroid)
            return d_m <= cfg.recovery_agree_m and d_rad <= cfg.recovery_agree_rad

        against = [e for e in cur if not fits(e)]
        cur_after = [e for e in against if e.capture_t > best_last]
        cur_during = [e for e in against if e.capture_t > best_first]
        rec.evidence_frames, rec.evidence_tags, rec.spread_m = len(best), tuple(ids), spread
        rec.need_frames, rec.candidate = need, (round(cx, 3), round(cy, 3), round(ct, 4))

        if rec.state == "suspect" and len(cur_after) >= cfg.recovery_clear_frames:
            self._recovery_cancel(now, f"{len(cur_after)} later frames agree with the current pose")
            return False
        if rec.state == "tracking":
            rec.state, rec.reason = "suspect", (
                f"tag frame disagrees with pose by {alt[-1].error_m:.2f} m / "
                f"{math.degrees(alt[-1].error_rad):.0f} deg; checking further frames")
            self._states.log_value("recovery", "suspect", "localization recovery", logging.WARNING)
        if rec.state == "suspect" and len(best) >= cfg.recovery_confirm_frames:
            rec.state, rec.entered_t = "recovering", now
            self._states.log_value("recovery", "recovering", "localization recovery", logging.WARNING)
            logger.warning(
                "localization: RECOVERY: %d distinct frames agree on a pose %.2f m from the current "
                "estimate; autonomous drive inhibited", len(best), best[-1].error_m)
        if rec.state != "recovering":
            return False

        if len(runner) >= cfg.recovery_confirm_frames:
            rp = [se2_apply(e.implied, odom.pose) for e in runner]
            rx, ry = sum(p.x for p in rp) / len(rp), sum(p.y for p in rp) / len(rp)
            rec.reason = (f"ambiguous: conflicting tag evidence -- tags {_ids(ids)} and "
                          f"{_ids({i for e in runner for i in e.tag_ids})} imply poses "
                          f"{math.hypot(rx - cx, ry - cy):.2f} m apart")
            return False
        if cur_during:
            rec.reason = (f"ambiguous: {len(cur_during)} frame(s) from tags "
                          f"{_ids({i for e in cur_during for i in e.tag_ids})} still agree with the "
                          f"old pose while tags {_ids(ids)} disagree")
            if len(cur_after) >= cfg.recovery_clear_frames and len(cur_after) >= len(best):
                self._recovery_cancel(now, f"{len(cur_after)} later frames agree with the current pose")
            return False
        if len(best) < need or span < cfg.recovery_min_span_s:
            rec.reason = (f"collecting evidence: {len(best)}/{need} distinct frames from tags {_ids(ids)}, "
                          f"span {span * 1000:.0f}/{cfg.recovery_min_span_s * 1000:.0f} ms")
            return False
        self._recovery_reset(Pose2d(cx, cy, ct), odom.pose, best, now)
        return True

    def _recovery_cancel(self, now: float, why: str) -> None:
        rec = self.recovery
        if rec.state != "tracking":
            rec.false_alarms += 1
            logger.info("localization: recovery suspicion cleared (%s)", why)
            self._states.log_value("recovery", "tracking", "localization recovery")
        rec.state, rec.reason = "tracking", ""
        rec.first_evidence_t = rec.first_evidence_capture_t = rec.entered_t = None
        rec.candidate = None
        self._evidence.clear()

    def _recovery_reset(self, new_pose: Pose2d, odom_now: Pose2d,
                        frames: List[RecoveryEvidence], now: float) -> None:
        """Replace the odometry-to-field correction.  The ONLY place that
        does so outside ordinary blending, initialization and clock resets."""
        rec = self.recovery
        old = self._correction
        before = se2_apply(old, odom_now)
        self._correction = se2_correction_between(new_pose, odom_now)
        # Maps a point expressed with the OLD correction to the new one.
        delta = se2_compose(self._correction, se2_inverse(old))
        moved_m, moved_rad = pose_difference(new_pose, before)
        rec.pose_epoch += 1
        rec.resets += 1
        rec.last_reset = {
            "t": now, "epoch": rec.pose_epoch,
            "from": [round(before.x, 3), round(before.y, 3), round(before.theta, 4)],
            "to": [round(new_pose.x, 3), round(new_pose.y, 3), round(new_pose.theta, 4)],
            "moved_m": round(moved_m, 3), "turned_rad": round(moved_rad, 4),
            "delta": [delta.x, delta.y, delta.theta],
            "frames": len(frames), "tags": sorted({i for e in frames for i in e.tag_ids}),
            "first_evidence_t": rec.first_evidence_t,
            "first_evidence_capture_t": rec.first_evidence_capture_t,
            "entered_t": rec.entered_t,
            "suspect_since": rec.last_consistent_t,
        }
        logger.warning(
            "localization: RECOVERY ACCEPTED: pose reset by %.2f m / %.1f deg from %d frames (tags %s)",
            moved_m, math.degrees(moved_rad), len(frames), rec.last_reset["tags"])
        newest = max(frames, key=lambda e: e.capture_t)
        self._disagreement_since = None
        self.translation_disagreement_m = self.heading_disagreement_rad = 0.0
        self._accept(newest.estimate, now, "shove recovery reset")
        rec.last_consistent_t = newest.capture_t
        rec.state, rec.reason = "tracking", ""
        rec.first_evidence_t = rec.first_evidence_capture_t = rec.entered_t = None
        rec.candidate = None
        self._evidence.clear()
        self._states.log_value("recovery", "tracking", "localization recovery")

    def _clamp_step(self, candidate: SE2, odom_pose: Pose2d) -> SE2:
        """Limit how far one correction may move the published pose."""
        before = self.fused_from(odom_pose)
        after = se2_apply(candidate, odom_pose)
        moved_m, moved_rad = pose_difference(after, before)

        scale = 1.0
        if moved_m > self.cfg.max_correction_step_m > 0:
            scale = min(scale, self.cfg.max_correction_step_m / moved_m)
        if moved_rad > self.cfg.max_correction_step_rad > 0:
            scale = min(scale, self.cfg.max_correction_step_rad / moved_rad)
        if scale >= 1.0:
            return candidate
        return se2_blend(self._correction, candidate, scale, scale)

    def _accept(self, estimate: TagPoseEstimate, now: float, note: str) -> None:
        self.accepted_fixes += 1
        self._last_accepted_tag_time = now
        self._last_accepted_tag_estimate = estimate
        if not self._initialized:
            self._initialized = True
            logger.info(
                "localization: INITIALIZED from tags %s at (%.2f, %.2f, %.1f deg) %s",
                estimate.tag_ids, estimate.pose.x, estimate.pose.y,
                math.degrees(estimate.pose.theta), note,
            )
        elif note:
            logger.info("localization: %s (tags=%s)", note, estimate.tag_ids)
        self._states.prime("tag_reject", "")

    # -- output ------------------------------------------------------------

    def update(self, now: float) -> PoseEstimate:
        """Produce the pose the rest of the robot may act on.

        The pose is INVALID when any of these hold:

        * no tag fix has ever been accepted and
          ``require_tag_initialization`` is set (the field origin would
          otherwise be whatever the RIO happened to assume);
        * odometry is stale AND no tag pose is recent enough;
        * the resulting numbers are not finite;
        * the pose lies outside the field by more than the margin;
        * tag and odometry have disagreed beyond the reject threshold for
          longer than ``disagreement_invalidate_after_s``.
        """
        if self.cfg.mode == "external":
            return self._update_external(now)
        odom = self.odometry.reading
        odometry_fresh = self.odometry.is_fresh(now)
        tag_recent = (
            self._last_accepted_tag_time is not None
            and (now - self._last_accepted_tag_time) <= self.cfg.tag_stale_timeout_s
        )
        tag_usable_alone = (
            self._last_accepted_tag_time is not None
            and (now - self._last_accepted_tag_time) <= self.cfg.tag_only_valid_s
        )

        pose = Pose2d()
        source = LocalizationSource.NONE
        reason = ""

        if odom is not None and odometry_fresh:
            pose = self.fused_from(odom.pose)
            source = (
                LocalizationSource.ODOMETRY_TAG_CORRECTED
                if self._initialized
                else LocalizationSource.ODOMETRY_ONLY
            )
        elif tag_usable_alone and self._last_accepted_tag_estimate is not None:
            pose = self._last_accepted_tag_estimate.pose
            source = LocalizationSource.TAG_ONLY
        else:
            reason = (
                "odometry stale and no recent AprilTag pose"
                if odom is not None
                else "no odometry received"
            )

        valid = source is not LocalizationSource.NONE
        if valid and self.cfg.require_tag_initialization and not self._initialized:
            valid, reason = False, "awaiting first AprilTag fix (estimator not initialized)"
        if valid and not pose.is_finite():
            valid, reason = False, "pose is not finite"
        if (
            valid
            and self.field_map is not None
            and not self.field_map.contains_point(pose.x, pose.y, self.cfg.field_bounds_margin_m)
        ):
            valid, reason = False, (
                f"pose ({pose.x:.2f}, {pose.y:.2f}) is outside the field"
            )
        if (
            valid
            and self._disagreement_since is not None
            and (now - self._disagreement_since) > self.cfg.disagreement_invalidate_after_s
        ):
            valid, reason = False, (
                "unresolved AprilTag/odometry disagreement for "
                f"{now - self._disagreement_since:.1f}s"
            )

        rec = self.recovery
        if valid and rec.state == "recovering":
            valid, reason = False, f"localization recovery: {rec.reason or 'checking tag evidence'}"
            if rec.last_frame_t is not None:
                newest = rec.last_frame_t
                if now - newest > self.cfg.tag_stale_timeout_s:
                    rec.reason = (f"awaiting fresh tag frames: none for {now - newest:.1f} s "
                                  f"({rec.evidence_frames}/{rec.need_frames} frames so far)")
                    reason = f"localization recovery: {rec.reason}"

        quality = 0.0
        if valid:
            quality = 0.5 if source is LocalizationSource.ODOMETRY_ONLY else 1.0
            if self._last_accepted_tag_estimate is not None and tag_recent:
                quality = min(1.0, 0.4 + 0.6 * self._last_accepted_tag_estimate.quality)
            elif source is LocalizationSource.ODOMETRY_TAG_CORRECTED:
                quality = 0.6

        self._states.log(
            "odometry_fresh", odometry_fresh,
            "odometry recovered", "ODOMETRY STALE (RIO timestamp stopped advancing)",
        )
        self._states.log(
            "pose_valid", valid,
            "pose valid: field-relative navigation enabled",
            f"POSE INVALID: {reason} -- field-relative navigation disabled",
        )
        self._states.log_value("localization_source", source.value, "localization source")

        estimate = PoseEstimate(
            pose=pose,
            valid=valid,
            source=source,
            timestamp=now,
            odometry_fresh=odometry_fresh,
            tag_pose_available=tag_recent,
            translation_disagreement_m=self.translation_disagreement_m,
            heading_disagreement_rad=self.heading_disagreement_rad,
            tag_count=(
                self._last_accepted_tag_estimate.tag_count
                if self._last_accepted_tag_estimate is not None and tag_recent
                else 0
            ),
            quality=quality,
            invalid_reason="" if valid else reason,
            speeds_robot=self._last_speeds if odometry_fresh else None,
            velocity_field=(robot_to_field_velocity(self._last_speeds[0], self._last_speeds[1], pose.theta)
                            if odometry_fresh and self._last_speeds is not None else None),
            recovery_state=rec.state,
            recovery_reason=rec.reason,
            pose_epoch=rec.pose_epoch,
        )
        self._last_estimate = estimate
        return estimate

    def _update_external(self, now: float) -> PoseEstimate:
        """K2/K4: the team's pose, valid while its stream is fresh.

        Freshness is the newest sample's NT VALUE time (converted to
        Jetson monotonic), not when it arrived: a burst of old samples
        arriving now is still old data.
        """
        cfg = self.cfg
        odom = self.odometry.reading
        pose = Pose2d()
        reason = ""
        fresh = False
        if odom is None:
            reason = "no team pose received (DriveState/Pose)"
        else:
            pose = odom.pose
            age = now - odom.rio_timestamp
            if age < -cfg.external_pose_future_tolerance_s:
                reason = (f"team pose time is {-age * 1000:.0f} ms in the future "
                          "(ntcore clock offset wrong?)")
            elif age > cfg.external_pose_timeout_s:
                reason = (f"team pose stale: newest sample {age * 1000:.0f} ms old "
                          f"(limit {cfg.external_pose_timeout_s * 1000:.0f} ms)")
            else:
                fresh = True
        valid = fresh
        if valid and not pose.is_finite():
            valid, reason = False, "pose is not finite"
        if (valid and self.field_map is not None
                and not self.field_map.contains_point(pose.x, pose.y, cfg.field_bounds_margin_m)):
            valid, reason = False, f"pose ({pose.x:.2f}, {pose.y:.2f}) is outside the field"
        source = LocalizationSource.EXTERNAL if valid else LocalizationSource.NONE
        self._states.log("odometry_fresh", fresh, "team pose stream recovered",
                         "TEAM POSE STALE (no new DriveState/Pose samples)")
        self._states.log("pose_valid", valid, "pose valid (team pose): field-relative navigation enabled",
                         f"POSE INVALID: {reason} -- field-relative navigation disabled")
        self._states.log_value("localization_source", source.value, "localization source")
        speeds = self._last_speeds if fresh else None
        estimate = PoseEstimate(
            pose=pose, valid=valid, source=source, timestamp=now, odometry_fresh=fresh,
            speeds_robot=speeds,
            velocity_field=None if speeds is None else robot_to_field_velocity(
                speeds[0], speeds[1], pose.theta),
            quality=1.0 if valid else 0.0, invalid_reason="" if valid else reason,
            recovery_state="tracking", recovery_reason="", pose_epoch=self.recovery.pose_epoch,
        )
        self._last_estimate = estimate
        return estimate


__all__ = [
    "RecoveryStatus",
    "se2_compose",
    "se2_inverse",
    "OdometryMonitor",
    "PoseEstimator",
    "SE2",
    "pose_difference",
    "robot_to_field_velocity",
    "se2_apply",
    "se2_blend",
    "se2_correction_between",
]
