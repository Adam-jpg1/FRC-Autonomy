"""Physical contact and clearance from simulation truth (EVALUATION ONLY).

Never imported by the perception pipeline.  Uses the MapleSim bumper sizes
the team sim builds (frc/robot/sim/SimConstants.java): our robot
0.86 m (x) x 0.84 m (y), every other robot 0.86 m square.

Per trial:
* ``min_clearance_m``: smallest signed edge-to-edge distance to any robot
  (negative = overlap depth);
* ``contacts``: number of separate contact episodes (clearance < 0);
* ``contact_s``: total time in contact;
* ``initiated_by_us``: contact episodes where OUR velocity toward the other
  robot at onset exceeded the other robot's velocity toward us;
* ``rel_speed_mps``: closing speed at the onset of the worst episode;
* ``near_misses``: episodes with 0 <= clearance < NEAR_MISS_M that did not
  become contact.

Usage: python scripts/sim/contact_metrics.py TRIAL_DIR [TRIAL_DIR ...]
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from frc_perception.robot_footprint import box_clearance  # noqa: E402

OWN_HALF = (0.43, 0.42)
OTHER_HALF = (0.43, 0.43)
NEAR_MISS_M = 0.10


def _groups(values, n):
    return [values[i:i + n] for i in range(0, len(values) - n + 1, n)]


def trial_contacts(rows):
    rows = [r for r in rows if r.get("truth")]
    out = dict(min_clearance_m=None, contacts=0, contact_s=0.0, initiated_by_us=0,
               rel_speed_mps=None, near_misses=0, worst_t=None, samples=len(rows))
    if not rows:
        return out
    state = {}  # robot index -> (in_contact, near, onset info)
    prev = None
    worst = math.inf
    for r in rows:
        x, y, h = r["truth"][:3]
        robots = _groups(r.get("robots") or [], 4)
        dt = r["t"] - prev["t"] if prev else 0.0
        for i, (rx, ry, rh, _) in enumerate(robots):
            c = box_clearance(x, y, h, OWN_HALF, rx, ry, rh, OTHER_HALF)
            if c < worst:
                worst, out["worst_t"] = c, r["t"]
            was = state.get(i, (False, False))
            if c < 0:
                out["contact_s"] += dt if was[0] else 0.0
                if not was[0]:
                    out["contacts"] += 1
                    # Velocities from the previous sample (truth positions).
                    if prev and dt > 0:
                        px, py = prev["truth"][:2]
                        pr = _groups(prev.get("robots") or [], 4)
                        if i < len(pr):
                            nx, ny = rx - x, ry - y
                            n = math.hypot(nx, ny) or 1.0
                            nx, ny = nx / n, ny / n
                            ours = ((x - px) * nx + (y - py) * ny) / dt
                            theirs = -((rx - pr[i][0]) * nx + (ry - pr[i][1]) * ny) / dt
                            if ours > theirs:
                                out["initiated_by_us"] += 1
                            out["rel_speed_mps"] = max(out["rel_speed_mps"] or 0.0, ours + theirs)
                state[i] = (True, was[1])
            else:
                if 0 <= c < NEAR_MISS_M and not was[1] and not was[0]:
                    state[i] = (False, True)
                elif c >= NEAR_MISS_M:
                    if was[1] and not was[0]:
                        out["near_misses"] += 1
                    state[i] = (False, False)
                else:
                    state[i] = (False, was[1])
        prev = r
    out["near_misses"] += sum(1 for v in state.values() if v[1] and not v[0])
    out["min_clearance_m"] = None if worst == math.inf else worst
    return out


def main():
    for folder in map(Path, sys.argv[1:]):
        rows = json.loads((folder / "trial.json").read_text())["rows"]
        print(folder, json.dumps(trial_contacts(rows)))


if __name__ == "__main__":
    main()
