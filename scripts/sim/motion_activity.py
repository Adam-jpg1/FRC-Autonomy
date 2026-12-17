#!/usr/bin/env python3
"""How much of each trial the rover spent standing still, and why.

    python scripts/sim/motion_activity.py LABEL=BENCH_DIR [LABEL=BENCH_DIR ...]

Uses the MapleSim truth pose (evaluation only): a 0.1 s window counts as
stationary when the true chassis moved less than 2 cm in it.  The decision
reason at that time is bucketed so stops caused by no route, holding,
safety inhibits and searching in place are separated.  Also reports fuel
collected and mean speed.  Simulation only.
"""
import glob
import json
import math
import statistics as st
import sys
from collections import Counter

WINDOW_S = 0.1
STILL_M = 0.02


def bucket(reason):
    r = (reason or "").lower()
    for key, name in (("repositioning", "repositioning"), ("making room", "making room"),
                      ("no feasible route", "no route"), ("no route", "no route"),
                      ("holding heading", "holding near robot"), ("rotating in place", "turning in place"),
                      ("pose", "pose/safety"), ("inhibit", "pose/safety"), ("stale", "pose/safety"),
                      ("imminent", "imminent collision"), ("veto", "java veto")):
        if key in r:
            return name
    return "other" if r else "no decision"


def trial(path):
    data = json.load(open(path))
    rows = data.get("rows", data) if isinstance(data, dict) else data
    rows = [r for r in rows if r.get("truth")]
    if len(rows) < 3:
        return None
    still = 0.0
    total = 0.0
    why = Counter()
    i = 0
    for j in range(1, len(rows)):
        if rows[j]["t"] - rows[i]["t"] < WINDOW_S:
            continue
        dt = rows[j]["t"] - rows[i]["t"]
        total += dt
        if math.dist(rows[j]["truth"][:2], rows[i]["truth"][:2]) < STILL_M:
            still += dt
            why[bucket(rows[j].get("reason"))] += dt
        i = j
    path_m = sum(math.dist(a["truth"][:2], b["truth"][:2]) for a, b in zip(rows, rows[1:]))
    return {"still_frac": still / total if total else 0.0, "still_s": still, "total_s": total,
            "why": why, "mean_speed": path_m / total if total else 0.0,
            "collected": rows[-1].get("collected", 0)}


def main(argv):
    print(f"{'bench':24} {'n':>3} {'still% med':>10} {'still% max':>10} {'speed m/s':>9} "
          f"{'fuel sum':>8}  top stationary reasons (s, all trials)")
    for item in argv:
        label, d = item.split("=", 1)
        ts = [t for t in (trial(p) for p in sorted(glob.glob(f"{d}/live-*/motion-*/trial.json"))) if t]
        if not ts:
            print(f"{label:24} no trials")
            continue
        why = Counter()
        for t in ts:
            why.update(t["why"])
        top = ", ".join(f"{k} {v:.1f}" for k, v in why.most_common(4))
        print(f"{label:24} {len(ts):>3} {100*st.median(t['still_frac'] for t in ts):>10.1f} "
              f"{100*max(t['still_frac'] for t in ts):>10.1f} {st.mean(t['mean_speed'] for t in ts):>9.2f} "
              f"{sum(t['collected'] for t in ts):>8}  {top}")


if __name__ == "__main__":
    main(sys.argv[1:])
