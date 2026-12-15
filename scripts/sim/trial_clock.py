"""Clock qualification using observed MapleSim ticks. NT deliveries may batch."""

import bisect
import math
import statistics


def qualify(rows, period=0.004):
    if len(rows) < 2:
        return {"qualified": False, "reason": "insufficient samples"}
    times = [r["t"] for r in rows]
    ticks = [r["ticks"] for r in rows]
    if any(b <= a for a, b in zip(times, times[1:])) or any(
        b < a for a, b in zip(ticks, ticks[1:])
    ):
        return {"qualified": False, "reason": "clock discontinuity"}
    elapsed = times[-1] - times[0]
    physics = period * (ticks[-1] - ticks[0])
    windows = []
    for i, end in enumerate(times):
        j = bisect.bisect_right(times, end - 1.0) - 1
        if j >= 0:
            windows.append(period * (ticks[i] - ticks[j]) / (end - times[j]))
    ratio = physics / elapsed
    return dict(
        host_s=elapsed,
        physics_s=physics,
        ratio=ratio,
        min_one_second=min(windows, default=None),
        max_one_second=max(windows, default=None),
        window_stdev=statistics.pstdev(windows) if windows else None,
        qualified=bool(
            windows
            and 0.95 <= ratio <= 1.05
            and min(windows) >= 0.85
            and max(windows) <= 1.15
        ),
    )
