"""Score the 18 controlled endpoint fixtures against the published goal.

Each trial row carries the simulator truth pose and the goal the fixture
published at that instant (scripts/sim/motion_fixture.py ``reference``).
The same goal sequence is published to every execution arm, so the arms are
judged on identical intent.  Reported per trial:

* ``settle_s``: first time after which position error stays below 5 cm and
  heading error below 3 deg until the end (None = never settled);
* ``final_pos_m`` / ``final_head_deg``: error in the last sample;
* ``track_pos_p50_m`` / ``track_head_p50_deg``: median error over t >= 1 s
  (meaningful for the moving-goal cases);
* ``moved_while_invalid_m``: truth distance travelled while the fixture
  marked the goal invalid, starting 0.25 s after invalidation (stopping
  distance excluded): must be ~0 for ``invalid`` and ``resume``.

Usage: python scripts/sim/fixture_score.py OUT/results.jsonl [--markdown]
"""

import argparse
import json
import math
import statistics
from pathlib import Path


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def score_rows(rows):
    pts = [r for r in rows if r.get("truth") and r.get("goal")]
    if not pts:
        return None
    t0 = pts[0]["t"]
    errs = []
    for r in pts:
        (x, y, h), (gx, gy, gh) = r["truth"][:3], r["goal"][:3]
        errs.append((r["t"] - t0, math.hypot(x - gx, y - gy), abs(math.degrees(_wrap(h - gh))),
                     bool(r.get("valid", True)), (x, y)))
    settle = None
    for i in range(len(errs)):
        if all(e[1] < 0.05 and e[2] < 3.0 for e in errs[i:]):
            settle = errs[i][0]
            break
    late = [e for e in errs if e[0] >= 1.0] or errs
    moved = 0.0
    invalid_since = None
    prev = None
    for t, _, _, valid, xy in errs:
        if not valid:
            invalid_since = t if invalid_since is None else invalid_since
            if prev is not None and t - invalid_since >= 0.25:
                moved += math.hypot(xy[0] - prev[0], xy[1] - prev[1])
        else:
            invalid_since = None
        prev = xy
    return dict(settle_s=settle, final_pos_m=errs[-1][1], final_head_deg=errs[-1][2],
                track_pos_p50_m=statistics.median(e[1] for e in late),
                track_head_p50_deg=statistics.median(e[2] for e in late),
                moved_while_invalid_m=moved, samples=len(errs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--markdown", action="store_true")
    a = p.parse_args()
    base = a.results.parent
    table = {}
    for line in a.results.open():
        row = json.loads(line)
        if row.get("kind") != "motion":
            continue
        trial = base / f"motion-{row['case']}-{row['repeat']}" / row["arm"] / "trial.json"
        try:
            s = score_rows(json.loads(trial.read_text())["rows"])
        except (OSError, KeyError, ValueError):
            s = None
        table.setdefault(row["case"], {})[row["arm"]] = (s, row.get("eligible"))
    if not a.markdown:
        print(json.dumps(table, indent=1, default=str))
        return

    def f(v, unit=""):
        return "–" if v is None else f"{v:.3f}{unit}" if unit != "°" else f"{v:.1f}°"

    print("| case | arm | settle s | final pos m | final head | track pos p50 m | "
          "track head p50 | moved invalid m | qualified |")
    print("|---|---|---|---|---|---|---|---|---|")
    for case, arms in table.items():
        for arm, (s, ok) in sorted(arms.items()):
            if s is None:
                print(f"| {case} | {arm} | no data | | | | | | {ok} |")
                continue
            print(f"| {case} | {arm} | {f(s['settle_s'])} | {f(s['final_pos_m'])} | "
                  f"{f(s['final_head_deg'], '°')} | {f(s['track_pos_p50_m'])} | "
                  f"{f(s['track_head_p50_deg'], '°')} | {f(s['moved_while_invalid_m'])} | {ok} |")


if __name__ == "__main__":
    main()
