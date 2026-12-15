"""Score a ``--motion traj:<case>`` trial against the intended reference r(t).

Uses simulation ground truth (evaluation only) sampled by closed_loop_smoke,
and physics ticks (4 ms) as the common time base: the fixture logs the tick
at which Jetson drive was held, so t = 0.004 * (tick - origin) on both sides.
No host wall-clock subtraction is involved.

Usage: trajectory_report.py RUN_DIR [RUN_DIR ...]  (prints one JSON line each)
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import trajectory_fixtures as T  # noqa: E402

TICK_S = 0.004
MOVING_MPS = 0.2


def _pct(values, q):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def _summary(values):
    return dict(n=len(values), p50=_pct(values, .5), p95=_pct(values, .95), max=max(values) if values else None)


def score(run: Path) -> dict:
    trial = json.loads((run / "trial.json").read_text())
    argv = json.loads((run / "command.json").read_text())
    case = argv[argv.index("--motion") + 1][5:]
    arm = argv[argv.index("--execution") + 1] if "--execution" in argv else "endpoint"
    fixture = [json.loads(line) for line in (run / "fixture.jsonl").open()]
    origin = fixture[0]["origin"]
    total = T.duration(case)
    cross, along, heading, err, speed_err = [], [], [], [], []
    identities, executed = set(), []
    starts = 0
    final = None
    reached = None
    end = T.pose(case, total)
    for row in trial["rows"]:
        t = TICK_S * (row["ticks"] - origin)
        if t < 0 or t > total + 1.0:
            continue
        x, y, h = row["truth"]
        rx, ry, rh, vx, vy, _ = T.sample(case, t)
        ex, ey = x - rx, y - ry
        eh = math.degrees(abs(math.atan2(math.sin(h - rh), math.cos(h - rh))))
        executed.append((round(t, 3), x, y, h))
        for ref in row.get("references") or []:
            identities.add(int(ref[4]))
        if t <= total:
            v = math.hypot(vx, vy)
            err.append(math.hypot(ex, ey))
            heading.append(eh)
            if v > MOVING_MPS:
                ux, uy = vx / v, vy / v
                along.append(ex * ux + ey * uy)
                cross.append(abs(-ex * uy + ey * ux))
                if row.get("speeds"):
                    sx, sy, _ = row["speeds"]
                    speed_err.append(abs(math.hypot(sx, sy) - v))
        if reached is None and t >= total and math.hypot(x - end[0], y - end[1]) < 0.05:
            reached = t
        final = (x, y, h, t)
    # Lifecycle events: [sequence, fpga_us, code, ...]; codes 1 first, 2 replace,
    # 3 retry, 7 new after completion construct a new Autopilot child command.
    events = {int(e[0]): int(e[2]) for row in trial["rows"] for e in row.get("lifecycle") or []}
    starts = sum(1 for code in events.values() if code in (1, 2, 3, 7))
    fx, fy, fh, _ = final
    return dict(
        run=run.name,
        case=case,
        execution=arm,
        rtf=trial["metrics"].get("physics_realtime_factor"),
        clock_quality=trial["metrics"].get("clock_quality"),
        samples=len(err),
        position_err_m=_summary(err),
        cross_track_m=_summary(cross),
        along_track_m=_summary([abs(a) for a in along]),
        along_lag_mean_m=statistics.fmean(along) if along else None,
        heading_err_deg=_summary(heading),
        speed_err_mps=_summary(speed_err),
        final_err_m=math.hypot(fx - end[0], fy - end[1]),
        final_heading_err_deg=math.degrees(abs(math.atan2(math.sin(fh - end[2]), math.cos(fh - end[2])))),
        settled_after_end_s=None if reached is None else reached - total,
        command_identities=len(identities),
        command_starts=starts,
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(json.dumps(score(Path(arg))))
