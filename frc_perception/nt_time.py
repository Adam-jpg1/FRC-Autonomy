"""ntcore time base <-> Jetson ``time.monotonic()``.

Every timestamp inside the perception process is ``time.monotonic()``
seconds.  ntcore stamps values in its own microsecond time base
(``ntcore._now()``); it converts the server's time into that local base
for every received value, so a value's ``.time`` is comparable with
``_now()`` -- but NOT with ``time.monotonic()``.  Do not assume the two
share an epoch.

The offset is measured by reading both clocks back to back, several
times, and keeping the reading with the smallest gap between the two
calls (the gap bounds the error).  It is re-measured periodically and an
alarm is raised if it drifts by more than ``drift_alarm_us``.

Stdlib only; used by the bridge (3.12) and the direct path.
"""

from __future__ import annotations

import time
from typing import Callable, Optional, Tuple


def measure_offset_us(
    nt_now_us: Callable[[], int],
    mono_s: Callable[[], float] = time.monotonic,
    samples: int = 10,
) -> Tuple[float, float]:
    """Return ``(offset_us, gap_us)`` with ``offset = nt - mono*1e6``.

    Each trial reads monotonic, ntcore, monotonic; the ntcore read is
    compared with the midpoint of the two monotonic reads, and the trial
    with the smallest bracket wins.
    """
    best: Optional[Tuple[float, float]] = None
    for _ in range(max(1, samples)):
        before = mono_s()
        nt = float(nt_now_us())
        after = mono_s()
        gap_us = (after - before) * 1e6
        offset = nt - (before + after) * 0.5e6
        if best is None or gap_us < best[1]:
            best = (offset, gap_us)
    assert best is not None
    return best


class ClockOffsetTracker:
    """The current offset, its measurement quality and drift since the first."""

    def __init__(self, drift_alarm_us: float = 1000.0) -> None:
        self.drift_alarm_us = float(drift_alarm_us)
        self.offset_us: Optional[float] = None
        self.first_offset_us: Optional[float] = None
        self.gap_us: float = float("inf")
        self.measured_at: Optional[float] = None
        self.max_drift_us: float = 0.0
        self.drift_alarm = False
        self.measurements = 0

    def update(self, offset_us: float, gap_us: float, now_mono: float) -> None:
        if self.first_offset_us is None:
            self.first_offset_us = offset_us
        self.offset_us = offset_us
        self.gap_us = gap_us
        self.measured_at = now_mono
        self.measurements += 1
        drift = abs(offset_us - self.first_offset_us)
        self.max_drift_us = max(self.max_drift_us, drift)
        if drift > self.drift_alarm_us:
            self.drift_alarm = True

    def nt_us_to_mono(self, t_us: float) -> Optional[float]:
        if self.offset_us is None:
            return None
        return (float(t_us) - self.offset_us) / 1e6

    def mono_to_nt_us(self, t_mono: float) -> Optional[float]:
        if self.offset_us is None:
            return None
        return float(t_mono) * 1e6 + self.offset_us

    def as_dict(self) -> dict:
        return {
            "offset_us": self.offset_us, "gap_us": self.gap_us,
            "max_drift_us": self.max_drift_us, "drift_alarm": self.drift_alarm,
            "measurements": self.measurements,
        }


__all__ = ["ClockOffsetTracker", "measure_offset_us"]
