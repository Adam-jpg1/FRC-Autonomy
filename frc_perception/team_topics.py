"""Read the team's robot pose stream from NetworkTables.

The team's robot code (CTRE swerve, ``Telemetry.telemeterize``) publishes
``DriveState/Pose`` as a ``struct:Pose2d`` from CTRE's odometry thread.
Nothing here imports ntcore: the module object and the NT instance are
passed in, so this runs inside the bridge (3.12) and the direct laptop path
alike, and is tested with a fake.

Every sample is stamped with its NT value ``time`` (ntcore's local time
base, already converted from server time by ntcore) converted to Jetson
``time.monotonic()`` with the measured offset.  Until that offset has been
measured, samples are dropped and counted -- never stamped in an unknown
time base.  ``DriveState/Timestamp`` (CTRE's clock) is NOT used for time.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from .config import NetworkTablesConfig
from .nt_structs import (
    CHASSIS_SPEEDS_TYPE, POSE2D_TYPE, StructDecodeError, decode_chassis_speeds, decode_pose2d,
)
from .nt_time import ClockOffsetTracker
from .types import Pose2d, PoseSample

logger = logging.getLogger(__name__)


class TeamPoseReader:
    def __init__(self, ntcore: Any, instance: Any, cfg: NetworkTablesConfig,
                 clock: ClockOffsetTracker) -> None:
        self.cfg = cfg
        self.clock = clock
        options = ntcore.PubSubOptions(**self.subscribe_options(cfg))
        from .nt_io import nt_topic_name

        self.pose_sub = instance.getRawTopic(nt_topic_name(cfg.topic_pose)).subscribe(POSE2D_TYPE, b"", options)
        self.speeds_sub = instance.getRawTopic(nt_topic_name(cfg.topic_speeds)).subscribe(
            CHASSIS_SPEEDS_TYPE, b"", options)
        # DriveState/Timestamp: its VALUE (CTRE's clock) is a diagnostic only
        # and never stamps a sample.  Its NT ARRIVAL TIMES are the stream's
        # liveness ticks: it changes on every telemeterize call, so ntcore
        # never suppresses it, while an unchanged pose or speeds value IS
        # suppressed (default publisher options; verified with pyntcore
        # 2026.2.2: ten identical sets deliver one value).  It is set after
        # the pose and speeds in the same call.
        get_double = getattr(instance, "getDoubleTopic", None)
        self.ctre_timestamp_sub = (get_double(nt_topic_name(cfg.topic_drive_timestamp)).subscribe(float("nan"), options)
                                   if get_double is not None else None)
        self._last_ctre_value: Optional[float] = None
        self._ticks: Deque[float] = deque(maxlen=512)
        self._ticks_seen_at: Optional[float] = None
        self._last_pose: Optional[Pose2d] = None
        self._last_pose_t: Optional[float] = None
        self.held_samples = 0
        self.decode_errors = 0
        self.unaligned_dropped = 0
        self.samples_read = 0
        self._recent: Deque[float] = deque(maxlen=256)
        #: K7 pairing: poses waiting for the speeds published with them,
        #: and speeds not yet matched to a pose.
        self._pending: Deque[Tuple[float, Pose2d, float]] = deque()
        self._speeds: Deque[Tuple[float, Tuple[float, float, float]]] = deque(maxlen=512)
        self._speeds_seen_at: Optional[float] = None

    @staticmethod
    def subscribe_options(cfg: NetworkTablesConfig) -> Dict[str, Any]:
        """K5: NT's default is a 0.1 s update period that keeps only the
        LATEST value, i.e. a 250 Hz stream arrives at 10 Hz.  sendAll keeps
        every value and pollStorage bounds the queue between drains."""
        return {"periodic": cfg.subscribe_periodic_s, "sendAll": cfg.subscribe_send_all,
                "pollStorage": cfg.subscribe_poll_storage,
                **({"keepDuplicates": True} if cfg.require_pose_publication else {})}

    def rate_hz(self) -> Optional[float]:
        """Received pose rate over the recent window, from value times."""
        if len(self._recent) < 2:
            return None
        span = self._recent[-1] - self._recent[0]
        return (len(self._recent) - 1) / span if span > 0 else None

    def drain(self, now_mono: float) -> List[PoseSample]:
        """Every pose sample since the last call, oldest first.

        * New pose values are decoded and stamped with their NT value time.
        * K7: each pose takes the speeds value published with it (within
          ``speeds_pair_tolerance_s``); when none arrived for that call the
          speeds were unchanged (suppressed duplicate), so the latest
          earlier speeds value is held.
        * A liveness tick (``DriveState/Timestamp`` arrival) with no new
          pose for that call means the pose was unchanged: the last pose is
          repeated at the tick's time, so a stationary robot's stream stays
          fresh and continuous.
        * A pose is processed once the tick of its call has arrived (all of
          that call's values are in); without a tick stream it waits for
          its speeds at most ``speeds_pair_window_s``.
        """
        cfg = self.cfg
        tol = cfg.speeds_pair_tolerance_s
        for value in self.speeds_sub.readQueue():
            t = self.clock.nt_us_to_mono(value.time)
            if t is None:
                continue
            try:
                self._speeds.append((t, decode_chassis_speeds(value.value)))
            except StructDecodeError as exc:
                self.decode_errors += 1
                logger.debug("team speeds: %s", exc)
                continue
            self._speeds_seen_at = now_mono
        if self.ctre_timestamp_sub is not None:
            for value in self.ctre_timestamp_sub.readQueue():
                t = self.clock.nt_us_to_mono(value.time)
                if t is None:
                    continue
                self._ticks.append(t)
                self._ticks_seen_at = now_mono
                self._last_ctre_value = value.value
        for value in self.pose_sub.readQueue():
            t = self.clock.nt_us_to_mono(value.time)
            if t is None:
                self.unaligned_dropped += 1
                continue
            try:
                x, y, theta = decode_pose2d(value.value)
            except StructDecodeError as exc:
                self.decode_errors += 1
                logger.debug("team pose: %s", exc)
                continue
            self._pending.append((t, Pose2d(x, y, theta), now_mono))

        ticks_live = (self._ticks_seen_at is not None
                      and now_mono - self._ticks_seen_at <= cfg.speeds_stream_timeout_s)
        speeds_live = (self._speeds_seen_at is not None
                       and now_mono - self._speeds_seen_at <= cfg.speeds_stream_timeout_s)
        latest_tick = self._ticks[-1] if self._ticks else None

        def ready(t: float) -> bool:
            if ticks_live and latest_tick is not None and latest_tick >= t - tol:
                return True  # the call that published it has finished
            if now_mono - t >= cfg.speeds_pair_window_s:
                return True  # never wait longer than the window
            if ticks_live:
                return False
            if not speeds_live:
                return True
            if self._match_speeds(t) is not None:
                return True
            return bool(self._speeds) and self._speeds[-1][0] > t + tol  # speeds passed it

        out: List[PoseSample] = []
        while self._pending or self._ticks:
            pose_t = self._pending[0][0] if self._pending else None
            tick_t = self._ticks[0] if self._ticks else None
            if pose_t is not None and (tick_t is None or pose_t <= tick_t + tol):
                if not ready(pose_t):
                    break
                t, pose, received = self._pending.popleft()
                if self._last_pose_t is not None and t <= self._last_pose_t:
                    continue
                out.append(PoseSample(t, pose, self._speeds_at(t), received))
                self._last_pose, self._last_pose_t = pose, t
                continue
            # A tick with no pending pose at or before it.
            if self._pending and not ready(self._pending[0][0]) and tick_t is not None \
                    and self._pending[0][0] <= tick_t + tol:
                break
            self._ticks.popleft()
            if self._last_pose_t is not None and abs(tick_t - self._last_pose_t) <= tol:
                continue  # this call's pose already arrived
            if self._last_pose is None or (self._last_pose_t is not None and tick_t < self._last_pose_t):
                continue  # nothing to repeat yet, or a stale tick
            if cfg.require_pose_publication:
                continue  # Timestamp cannot prove the fused pose publisher is still updating.
            out.append(PoseSample(tick_t, self._last_pose, self._speeds_at(tick_t), now_mono))
            self._last_pose_t = tick_t
            self.held_samples += 1

        # Keep only what can still matter for pairing/holding.
        keep_after = (self._last_pose_t if self._last_pose_t is not None else -float("inf")) - 1.0
        while len(self._speeds) > 1 and self._speeds[1][0] <= keep_after:
            self._speeds.popleft()
        self.samples_read += len(out)
        self._recent.extend(s.t for s in out)
        return out

    def _speeds_at(self, t: float) -> Optional[Tuple[float, float, float]]:
        """The speeds published with the pose at ``t``, else the latest
        earlier value (unchanged speeds are suppressed by ntcore)."""
        match = self._match_speeds(t)
        if match is not None:
            return match
        held = None
        for ts, speeds in self._speeds:
            if ts <= t + self.cfg.speeds_pair_tolerance_s:
                held = speeds
            else:
                break
        return held

    def _match_speeds(self, t: float) -> Optional[Tuple[float, float, float]]:
        best = None
        for ts, speeds in self._speeds:
            dt = abs(ts - t)
            if dt <= self.cfg.speeds_pair_tolerance_s and (best is None or dt < best[0]):
                best = (dt, speeds)
        return None if best is None else best[1]

    def ctre_timestamp(self) -> Optional[float]:
        """Latest ``DriveState/Timestamp`` value (CTRE clock, s).  Diagnostic only."""
        value = self._last_ctre_value
        try:
            value = None if value is None else float(value)
        except (TypeError, ValueError):
            return None
        return value if value is not None and value == value else None

    def discard_samples(self):
        for sub in (self.pose_sub, self.speeds_sub, self.ctre_timestamp_sub):
            if sub is not None:
                sub.readQueue()
        self._pending.clear()
        self._ticks.clear()
        self._speeds.clear()
        self._recent.clear()
        self._last_pose = self._last_pose_t = None
        self._speeds_seen_at = self._ticks_seen_at = None

    def close(self) -> None:
        for sub in (self.pose_sub, self.speeds_sub, self.ctre_timestamp_sub):
            if sub is None:
                continue
            try:
                sub.close()
            except Exception:  # noqa: BLE001
                pass
