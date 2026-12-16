#!/usr/bin/env python3
"""Classify roboRIO collision vetoes against simulation truth (EVALUATION ONLY).

Usage: python scripts/sim/veto_classify.py TRIAL_DIR [TRIAL_DIR ...] [--horizon S]

For every logged drivetrain request (JetsonDrive/Reference) the veto flag
is compared with what simulation truth says about the REQUESTED field
velocity: continuing at it for ``horizon`` seconds (other robots at their
true velocity, measured by finite differences) would bring our footprint
within ``CONTACT_M`` of another robot's (oriented boxes), and braking now
would keep more clearance.  That is a "necessary" veto.  A veto without such
a conflict is "unnecessary"; a request NOT vetoed that has one is "missed".

The horizon is a judgement call (default 1.0 s: about the time to stop from
3.5 m/s at the 4.5 m/s^2 motion envelope, plus reaction).  Results depend
on it; report it with the numbers.  Never used by the robot.
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from frc_perception.robot_footprint import box_clearance  # noqa: E402

OWN_HALF = (0.43, 0.42)
OTHER_HALF = (0.43, 0.43)
CONTACT_M = 0.05
STEP = 0.05
BRAKE = 4.5


def _groups(v, n):
    return [v[i:i + n] for i in range(0, len(v) - n + 1, n)]


def _min_clear(x, y, h, vx, vy, robots, horizon, brake_now):
    best = math.inf
    speed = math.hypot(vx, vy)
    ux, uy = (vx / speed, vy / speed) if speed > 1e-6 else (0.0, 0.0)
    t = 0.0
    while t <= horizon + 1e-9:
        if brake_now:
            tb = min(t, speed / BRAKE)
            d = speed * tb - 0.5 * BRAKE * tb * tb
        else:
            d = speed * t
        ox, oy = x + ux * d, y + uy * d
        for rx, ry, rh, rvx, rvy in robots:
            best = min(best, box_clearance(ox, oy, h, OWN_HALF, rx + rvx * t, ry + rvy * t, rh, OTHER_HALF))
        t += STEP
    return best


def classify(folder: Path, horizon: float):
    rows = [r for r in json.loads((folder / "trial.json").read_text())["rows"] if r.get("truth")]
    out = dict(requests=0, moving=0, vetoes=0, necessary=0, unnecessary=0, missed=0)
    prev = None
    for r in rows:
        robots = _groups(r.get("robots") or [], 4)
        vel = [(0.0, 0.0)] * len(robots)
        if prev is not None and len(prev["robots"] or []) == len(r.get("robots") or []):
            dt = r["t"] - prev["t"]
            if dt > 1e-3:
                vel = [((a[0] - b[0]) / dt, (a[1] - b[1]) / dt)
                       for a, b in zip(robots, _groups(prev["robots"], 4))]
        prev = r
        x, y, h = r["truth"][:3]
        others = [(a[0], a[1], a[2], v[0], v[1]) for a, v in zip(robots, vel)]
        for a in r.get("references", []):
            vx, vy, veto = a[9], a[10], a[13]
            out["requests"] += 1
            if math.hypot(vx, vy) < 0.05:
                continue
            out["moving"] += 1
            go = _min_clear(x, y, h, vx, vy, others, horizon, False)
            stop = _min_clear(x, y, h, vx, vy, others, horizon, True)
            conflict = go < CONTACT_M and go < stop - 0.02
            if veto:
                out["vetoes"] += 1
                out["necessary" if conflict else "unnecessary"] += 1
            elif conflict:
                out["missed"] += 1
    return out


def main():
    horizon = float(sys.argv[sys.argv.index("--horizon") + 1]) if "--horizon" in sys.argv else 1.0
    dirs = [Path(a) for a in sys.argv[1:] if a != "--horizon" and not a.replace(".", "").isdigit()]
    total = {}
    for d in dirs:
        c = classify(d, horizon)
        for k, v in c.items():
            total[k] = total.get(k, 0) + v
    total["horizon_s"] = horizon
    print(json.dumps(total))


if __name__ == "__main__":
    main()
