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

Missed requests (each counted once by heartbeat and stamp) are broken down:
``touching_pushing`` / ``touching_sliding`` (clearance < CONTACT_M before
the request; pushing = the request closes on the nearest robot at more than
0.1 m/s, sliding = it moves along or away), ``cv_artifact`` (the conflict disappears against the other
robot's TRUE future positions instead of constant-velocity extrapolation),
``no_consequence`` (no physical contact within the horizon: the request was
superseded or the other robot turned away), and contact within the horizon
started by us or by them.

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


def _future_clear(rows, i, horizon, x0, y0, h0, vx, vy, use_our_truth):
    """Clearance over the horizon against the robots' TRUE future positions.

    use_our_truth=False: our footprint follows the request (constant
    velocity); True: our footprint follows where we actually went."""
    t0 = rows[i]["t"]
    best = math.inf
    for r in rows[i:]:
        dt = r["t"] - t0
        if dt > horizon:
            break
        if use_our_truth:
            x, y, h = r["truth"][:3]
        else:
            x, y, h = x0 + vx * dt, y0 + vy * dt, h0
        for rx, ry, rh, _ in _groups(r.get("robots") or [], 4):
            best = min(best, box_clearance(x, y, h, OWN_HALF, rx, ry, rh, OTHER_HALF))
    return best


def _first_contact_initiated(rows, i, horizon):
    """None if no contact within the horizon, else True if we initiated it
    (same rule as contact_metrics: our closing speed exceeded theirs)."""
    t0 = rows[i]["t"]
    for k in range(i + 1, len(rows)):
        r, p = rows[k], rows[k - 1]
        if r["t"] - t0 > horizon:
            return None
        x, y, h = r["truth"][:3]
        cur, prv = _groups(r.get("robots") or [], 4), _groups(p.get("robots") or [], 4)
        for j, (rx, ry, rh, _) in enumerate(cur):
            if box_clearance(x, y, h, OWN_HALF, rx, ry, rh, OTHER_HALF) < 0 and j < len(prv):
                dt = r["t"] - p["t"]
                if dt <= 0:
                    continue
                nx, ny = rx - x, ry - y
                n = math.hypot(nx, ny) or 1.0
                ours = ((x - p["truth"][0]) * nx + (y - p["truth"][1]) * ny) / n / dt
                theirs = -((rx - prv[j][0]) * nx + (ry - prv[j][1]) * ny) / n / dt
                return ours > theirs
    return None


def classify(folder: Path, horizon: float):
    rows = [r for r in json.loads((folder / "trial.json").read_text())["rows"] if r.get("truth")]
    out = dict(requests=0, moving=0, vetoes=0, necessary=0, unnecessary=0, missed=0,
               missed_touching_pushing=0, missed_touching_sliding=0, missed_cv_artifact=0, missed_no_consequence=0,
               missed_contact_we_started=0, missed_contact_they_started=0)
    seen = set()
    prev = None
    for i, r in enumerate(rows):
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
                key = (a[0], a[1])  # heartbeat, stamp: count a request once
                if key in seen:
                    continue
                seen.add(key)
                out["missed"] += 1
                now_clear = min((box_clearance(x, y, h, OWN_HALF, o[0], o[1], o[2], OTHER_HALF)
                                 for o in others), default=math.inf)
                if now_clear < CONTACT_M:
                    # Within CONTACT_M already: does the request close on the
                    # nearest robot (pushing) or move along / away (sliding)?
                    o = min(others, key=lambda o: (o[0] - x) ** 2 + (o[1] - y) ** 2)
                    nx, ny = o[0] - x, o[1] - y
                    n = math.hypot(nx, ny) or 1.0
                    closing = ((vx - o[3]) * nx + (vy - o[4]) * ny) / n
                    out["missed_touching_pushing" if closing > 0.1 else "missed_touching_sliding"] += 1
                elif _future_clear(rows, i, horizon, x, y, h, vx, vy, False) >= CONTACT_M:
                    out["missed_cv_artifact"] += 1
                else:
                    who = _first_contact_initiated(rows, i, horizon)
                    if who is None:
                        out["missed_no_consequence"] += 1
                    else:
                        out["missed_contact_we_started" if who else "missed_contact_they_started"] += 1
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
