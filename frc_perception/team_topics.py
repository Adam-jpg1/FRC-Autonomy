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
from typing import Any, Deque, Dict, List, Optional

from .config import NetworkTablesConfig
from .nt_structs import POSE2D_TYPE, CHASSIS_SPEEDS_TYPE, StructDecodeError, decode_pose2d
from .nt_time import ClockOffsetTracker
from .types import Pose2d, PoseSample

logger = logging.getLogger(__name__)


class TeamPoseReader:
    def __init__(self, ntcore: Any, instance: Any, cfg: NetworkTablesConfig,
                 clock: ClockOffsetTracker) -> None:
        self.cfg = cfg
        self.clock = clock
        options = ntcore.PubSubOptions(**self.subscribe_options(cfg))
        self.pose_sub = instance.getRawTopic(cfg.topic_pose).subscribe(POSE2D_TYPE, b"", options)
        self.speeds_sub = instance.getRawTopic(cfg.topic_speeds).subscribe(
            CHASSIS_SPEEDS_TYPE, b"", options)
        # K4: CTRE's clock, for diagnostics only; never used to stamp samples.
        get_double = getattr(instance, "getDoubleTopic", None)
        self.ctre_timestamp_sub = (get_double(cfg.topic_drive_timestamp).subscribe(float("nan"))
                                   if get_double is not None else None)
        self.decode_errors = 0
        self.unaligned_dropped = 0
        self.samples_read = 0
        self._recent: Deque[float] = deque(maxlen=256)

    @staticmethod
    def subscribe_options(cfg: NetworkTablesConfig) -> Dict[str, Any]:
        """K5: NT's default is a 0.1 s update period that keeps only the
        LATEST value, i.e. a 250 Hz stream arrives at 10 Hz.  sendAll keeps
        every value and pollStorage bounds the queue between drains."""
        return {"periodic": cfg.subscribe_periodic_s, "sendAll": cfg.subscribe_send_all,
                "pollStorage": cfg.subscribe_poll_storage}

    def rate_hz(self) -> Optional[float]:
        """Received pose rate over the recent window, from value times."""
        if len(self._recent) < 2:
            return None
        span = self._recent[-1] - self._recent[0]
        return (len(self._recent) - 1) / span if span > 0 else None

    def drain(self, now_mono: float) -> List[PoseSample]:
        """Every pose value queued since the last call, oldest first."""
        out: List[PoseSample] = []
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
            out.append(PoseSample(t, Pose2d(x, y, theta), None, now_mono))
        self.speeds_sub.readQueue()  # paired with poses in K7; drain so it cannot overflow
        self.samples_read += len(out)
        self._recent.extend(s.t for s in out)
        return out

    def ctre_timestamp(self) -> Optional[float]:
        """Latest ``DriveState/Timestamp`` (CTRE clock, s).  Diagnostic only."""
        if self.ctre_timestamp_sub is None:
            return None
        try:
            value = float(self.ctre_timestamp_sub.get())
        except Exception:  # noqa: BLE001
            return None
        return value if value == value else None

    def close(self) -> None:
        for sub in (self.pose_sub, self.speeds_sub, self.ctre_timestamp_sub):
            if sub is None:
                continue
            try:
                sub.close()
            except Exception:  # noqa: BLE001
                pass
