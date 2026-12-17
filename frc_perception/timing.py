"""Time alignment: one clock domain, bounded history, honest limits.

CLOCK DOMAIN
------------
Every timestamp the decision code compares is in the Jetson's
``time.monotonic()`` domain ("local").  Two other clocks exist and are
NEVER subtracted from local time directly:

* The roboRIO's clock (``Odometry/timestamp``).  :class:`ClockAligner`
  maps it into local time with a minimum-latency offset estimate.  Until
  enough samples exist (or right after a RIO clock reset) a sample is
  stamped with its local RECEIVE time instead, and the mapping reports
  the explicit latency bound that approximation carries.
* Camera driver timestamps -- handled in ``camera.frame_timestamp``,
  which only accepts them after checking they are in the local domain.

POSE HISTORY
------------
Detections and tag fixes are measured at their frame's exposure time,
which is tens of milliseconds before the cycle that processes them.
Projecting them with the CURRENT pose smears a stationary object around
the robot while it turns.  :class:`PoseHistory` keeps a bounded,
timestamped history and interpolates it (heading wrapped across +-pi),
and refuses to answer outside its window instead of guessing.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

from .geometry import wrap_angle
from .types import Pose2d


def interpolate_pose(a: Pose2d, b: Pose2d, fraction: float) -> Pose2d:
    """Linear in x/y, shortest-arc in heading (correct across +-pi)."""
    f = min(max(fraction, 0.0), 1.0)
    return Pose2d(
        a.x + f * (b.x - a.x),
        a.y + f * (b.y - a.y),
        wrap_angle(a.theta + f * wrap_angle(b.theta - a.theta)),
    )


class PoseHistory:
    """Bounded ``(local_time, Pose2d)`` history with interpolation."""

    def __init__(self, max_age_s: float, max_extrapolation_s: float) -> None:
        self.max_age_s = max_age_s
        self.max_extrapolation_s = max_extrapolation_s
        self._samples: Deque[Tuple[float, Pose2d]] = deque()
        #: Samples refused because their time went backwards.
        self.rejected_out_of_order = 0

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def newest_time(self) -> Optional[float]:
        return self._samples[-1][0] if self._samples else None

    @property
    def oldest_time(self) -> Optional[float]:
        return self._samples[0][0] if self._samples else None

    def clear(self) -> None:
        self._samples.clear()

    def transform(self, fn) -> None:
        """Replace every stored pose with ``fn(pose)`` (a frame correction)."""
        self._samples = deque((t, fn(p)) for t, p in self._samples)

    def add(self, t: float, pose: Pose2d) -> bool:
        if not (math.isfinite(t) and pose.is_finite()):
            return False
        if self._samples and t < self._samples[-1][0]:
            self.rejected_out_of_order += 1
            return False
        if self._samples and t == self._samples[-1][0]:
            self._samples[-1] = (t, pose)
        else:
            self._samples.append((t, pose))
        cutoff = t - self.max_age_s
        while len(self._samples) > 1 and self._samples[0][0] < cutoff:
            self._samples.popleft()
        return True

    def sample(self, t: float) -> Tuple[Optional[Pose2d], str]:
        """``(pose, "")`` or ``(None, reason)``.

        Reasons: ``"no_history"``, ``"before_history"`` (older than the
        window), ``"after_history"`` (newer than the newest sample by more
        than ``max_extrapolation_s``).  Inside the window the pose is
        interpolated; just past the newest sample it is HELD, not
        extrapolated.
        """
        if not self._samples:
            return None, "no_history"
        oldest_t, oldest = self._samples[0]
        newest_t, newest = self._samples[-1]
        if t < oldest_t:
            return None, "before_history"
        if t >= newest_t:
            if t - newest_t > self.max_extrapolation_s:
                return None, "after_history"
            return newest, ""
        # binary search for the bracketing pair
        lo, hi = 0, len(self._samples) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self._samples[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        (t0, p0), (t1, p1) = self._samples[lo], self._samples[hi]
        fraction = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        return interpolate_pose(p0, p1, fraction), ""


@dataclass
class AlignedTime:
    local_time: float
    #: "rio_aligned" (offset estimate converged) or "receive_time".
    domain: str
    #: Upper bound on |local_time - true local time of the sample|.
    uncertainty_s: float
    #: True on the sample that detected a RIO clock reset.
    reset: bool = False


class ClockAligner:
    """Maps roboRIO timestamps into the Jetson's monotonic clock.

    ``offset = local_receive - rio_time`` is an UPPER bound on the true
    offset (network latency is never negative), so the minimum over a
    sliding window is the best estimate.  A RIO time going backwards, or an
    offset that suddenly drops by more than ``reset_threshold_s``, means
    the RIO clock was reset: the estimate starts over.
    """

    def __init__(
        self,
        window: int = 50,
        reset_threshold_s: float = 0.25,
        latency_limit_s: float = 0.05,
        min_samples: int = 5,
    ) -> None:
        self.window = max(1, window)
        self.reset_threshold_s = reset_threshold_s
        self.latency_limit_s = latency_limit_s
        self.min_samples = min_samples
        self._offsets: Deque[float] = deque(maxlen=self.window)
        self._last_rio: Optional[float] = None
        self.resets = 0

    @property
    def converged(self) -> bool:
        return len(self._offsets) >= self.min_samples

    @property
    def offset(self) -> Optional[float]:
        return min(self._offsets) if self._offsets else None

    def observe(self, rio_time: float, local_receive: float) -> AlignedTime:
        reset = False
        sample = local_receive - rio_time
        if self._last_rio is not None and rio_time < self._last_rio:
            reset = True
        elif self._offsets and sample < min(self._offsets) - self.reset_threshold_s:
            reset = True
        if reset:
            self._offsets.clear()
            self.resets += 1
        self._last_rio = rio_time
        self._offsets.append(sample)
        if self.converged:
            local = min(rio_time + min(self._offsets), local_receive)
            spread = max(self._offsets) - min(self._offsets)
            return AlignedTime(local, "rio_aligned", min(spread, self.latency_limit_s), reset)
        return AlignedTime(local_receive, "receive_time", self.latency_limit_s, reset)


__all__ = ["AlignedTime", "ClockAligner", "PoseHistory", "interpolate_pose"]
