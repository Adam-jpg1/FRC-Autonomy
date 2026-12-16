#!/usr/bin/env python3
"""Why did the roboRIO not veto a request that pushed into a robot? (EVALUATION ONLY)

Usage: python scripts/sim/push_analysis.py "TRIAL_GLOB" [--horizon S]

For every un-vetoed moving request issued while our footprint was within
CONTACT_M of a robot and closing on it at more than 0.1 m/s ("pushing", see
veto_classify.py), reports from simulation truth plus the Jetson decision log
(joined by heartbeat):
* was the robot inside the 70 deg front field of view, and how far away;
* was it tracked at that cycle, within the previous 3 s, or never;
* which behaviour issued the request and whether the visibility cap was on;
* request speed.
Never used by the robot.
"""

import collections
import glob
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from veto_classify import CONTACT_M, OTHER_HALF, OWN_HALF, _groups  # noqa: E402
from frc_perception.robot_footprint import box_clearance  # noqa: E402

HALF_FOV_DEG = 35.0


def decisions(tdir):
    dec = {}
    for f in glob.glob(tdir + "/decisions/*.jsonl"):
        for line in open(f):
            s = json.loads(line)
            hb = ((s.get("command") or {}).get("published") or {}).get("heartbeat")
            if hb is not None:
                dec[hb] = s
    return dec


def main():
    pattern = sys.argv[1]
    res = collections.Counter()
    speeds = []
    for tdir in sorted(glob.glob(pattern)):
        rows = [r for r in json.load(open(tdir + "/trial.json"))["rows"] if r.get("truth")]
        dec = decisions(tdir)
        seen = set()
        prev = None
        for r in rows:
            x, y, h = r["truth"][:3]
            robots = _groups(r.get("robots") or [], 4)
            vel = [(0.0, 0.0)] * len(robots)
            if prev is not None and len(prev.get("robots") or []) == len(r.get("robots") or []):
                dt = r["t"] - prev["t"]
                if dt > 1e-3:
                    vel = [((a[0] - b[0]) / dt, (a[1] - b[1]) / dt)
                           for a, b in zip(robots, _groups(prev["robots"], 4))]
            prev = r
            for a in r.get("references", []):
                vx, vy, veto = a[9], a[10], a[13]
                if veto or math.hypot(vx, vy) < 0.05 or (a[0], a[1]) in seen or not robots:
                    continue
                j = min(range(len(robots)), key=lambda k: (robots[k][0] - x) ** 2 + (robots[k][1] - y) ** 2)
                o = robots[j]
                if box_clearance(x, y, h, OWN_HALF, o[0], o[1], o[2], OTHER_HALF) >= CONTACT_M:
                    continue
                nx, ny = o[0] - x, o[1] - y
                n = math.hypot(nx, ny) or 1.0
                if ((vx - vel[j][0]) * nx + (vy - vel[j][1]) * ny) / n <= 0.1:
                    continue
                seen.add((a[0], a[1]))
                res["pushing requests"] += 1
                speeds.append(math.hypot(vx, vy))
                bear = (math.degrees(math.atan2(ny, nx) - h) + 180) % 360 - 180
                res["robot inside front FOV" if abs(bear) <= HALF_FOV_DEG else "robot outside front FOV"] += 1
                hb = int(a[0])
                s = dec.get(hb)
                if s is None:
                    res["no decision joined"] += 1
                    continue
                near = lambda d: any(t.get("kind") == "robot" and math.hypot(t["x"] - o[0], t["y"] - o[1]) < 1.0  # noqa: E731
                                     for t in d.get("tracks", []))
                if near(s):
                    res["tracked at that cycle"] += 1
                else:
                    earlier = False
                    for k in range(hb - 1, max(0, hb - 300), -1):
                        p = dec.get(k)
                        if p is None or s["t"] - p["t"] > 3.0:
                            break
                        if near(p):
                            earlier = True
                            break
                    res["tracked earlier (<3 s), lost" if earlier else "never tracked in last 3 s"] += 1
                p = s["navigation"].get("proposal") or {}
                vis = s["navigation"].get("visibility") or {}
                res[f"behaviour={p.get('stop_reason') or 'drive'}, visibility cap {'on' if vis.get('limited') else 'off'}"] += 1
    speeds.sort()
    out = dict(res)
    if speeds:
        out["speed_p50_mps"] = round(speeds[len(speeds) // 2], 2)
        out["speed_p90_mps"] = round(speeds[int(0.9 * len(speeds))], 2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
