"""Physical contact and clearance from simulation truth (EVALUATION ONLY).

Never imported by the perception pipeline.  Uses the MapleSim bumper sizes
the team sim builds (frc/robot/sim/SimConstants.java): our robot
0.86 m (x) x 0.84 m (y), every other robot 0.86 m square.

Per trial:
* ``min_clearance_m``: smallest signed edge-to-edge distance to any robot
  (negative = overlap depth);
* ``contacts``: number of separate contact episodes (clearance < 0);
* ``contact_s``: legacy host-clock pair seconds between consecutive overlaps;
* ``contact_pair_physics_s`` and ``contact_union_physics_s``: estimated pair
  seconds and elapsed seconds touching any actor, using each sampled state
  until the next physics tick sample. No extrapolation past the last row.
  Independently sampled NT topics limit onset accuracy. Missing telemetry
  or an invalid clock leaves both estimates unavailable;
* ``initiated_by_us``: contact episodes where OUR velocity toward the other
  robot at onset exceeded the other robot's velocity toward us;
* ``rel_speed_mps``: closing speed at the onset of the worst episode;
* ``near_misses``: episodes with 0 <= clearance < NEAR_MISS_M that did not
  become contact.

``contacts`` counts raw sign changes and so inflates when clearance flickers
around zero during one sustained pinch.  ``contact_incidents`` debounces
those into incidents (contact that ends only after MERGE_GAP_S of clear
separation) and classifies each one:

* ``planner_induced``: we initiated it (our approach speed along the contact
  normal, measured over the ONSET_WINDOW_S before onset, exceeded theirs) and
  we were approaching at >= PLANNER_MIN_SPEED_MPS;
* ``sustained_pinning``: otherwise, lasted >= PINNING_MIN_S;
* ``incidental``: everything else (brief, not driven by us).

``initiator`` is "unclear" when both approach speeds are below
INITIATOR_MIN_SPEED_MPS (two stationary robots resting against each other).
Severity: "light" (depth < 2 cm and closing < 0.5 m/s), "moderate"
(depth < 5 cm and closing < 1.0 m/s), else "severe".  ``trial_contacts`` keeps
its original fields and adds ``incidents``, ``incidents_planner``,
``incidents_pinning``, ``incidents_incidental`` and ``incident_list``.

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
MERGE_GAP_S = 0.30
ONSET_WINDOW_S = 0.20
PINNING_MIN_S = 1.0
PLANNER_MIN_SPEED_MPS = 0.2
INITIATOR_MIN_SPEED_MPS = 0.1


def _groups(values, n):
    return [values[i:i + n] for i in range(0, len(values) - n + 1, n)]


def _approach_speeds(rows, k, i):
    """Approach speeds (ours, theirs) along the contact normal at row k,
    measured from the row ONSET_WINDOW_S earlier.  Truth robot positions
    update only about every 0.1 s, so a one-row difference is spiky."""
    r = rows[k]
    j = k
    while j > 0 and r["t"] - rows[j]["t"] < ONSET_WINDOW_S:
        j -= 1
    p = rows[j]
    dt = r["t"] - p["t"]
    robots, prev = _groups(r.get("robots") or [], 4), _groups(p.get("robots") or [], 4)
    if dt <= 0 or i >= len(prev):
        return 0.0, 0.0
    x, y = r["truth"][:2]
    rx, ry = robots[i][:2]
    nx, ny = rx - x, ry - y
    n = math.hypot(nx, ny) or 1.0
    nx, ny = nx / n, ny / n
    px, py = p["truth"][:2]
    ours = ((x - px) * nx + (y - py) * ny) / dt
    theirs = -((rx - prev[i][0]) * nx + (ry - prev[i][1]) * ny) / dt
    return ours, theirs


def _classify(inc):
    ours, theirs = inc["our_speed_mps"], inc["their_speed_mps"]
    if max(ours, theirs) < INITIATOR_MIN_SPEED_MPS:
        inc["initiator"] = "unclear"
    else:
        inc["initiator"] = "us" if ours > theirs else "them"
    if inc["initiator"] == "us" and ours >= PLANNER_MIN_SPEED_MPS:
        inc["class"] = "planner_induced"
    elif inc["duration_s"] >= PINNING_MIN_S:
        inc["class"] = "sustained_pinning"
    else:
        inc["class"] = "incidental"
    depth = -inc["min_clearance_m"]
    closing = max(0.0, ours + theirs)
    inc["closing_speed_mps"] = closing
    if depth < 0.02 and closing < 0.5:
        inc["severity"] = "light"
    elif depth < 0.05 and closing < 1.0:
        inc["severity"] = "moderate"
    else:
        inc["severity"] = "severe"
    return inc


def contact_incidents(rows, merge_gap_s=MERGE_GAP_S):
    """Debounced, classified contact incidents (see module docstring)."""
    rows = [r for r in rows if r.get("truth")]
    open_ = {}  # robot index -> incident dict
    done = []
    for k, r in enumerate(rows):
        x, y, h = r["truth"][:3]
        for i, (rx, ry, rh, _) in enumerate(_groups(r.get("robots") or [], 4)):
            c = box_clearance(x, y, h, OWN_HALF, rx, ry, rh, OTHER_HALF)
            inc = open_.get(i)
            if c < 0:
                if inc is None:
                    ours, theirs = _approach_speeds(rows, k, i)
                    inc = open_[i] = dict(robot=i, t_start=r["t"], t_end=r["t"], last_contact=r["t"],
                                          min_clearance_m=c, our_speed_mps=ours,
                                          their_speed_mps=theirs)
                inc["last_contact"] = r["t"]
                inc["min_clearance_m"] = min(inc["min_clearance_m"], c)
            elif inc is not None and r["t"] - inc["last_contact"] >= merge_gap_s:
                inc["t_end"] = inc.pop("last_contact")
                inc["duration_s"] = inc["t_end"] - inc["t_start"]
                done.append(_classify(inc))
                del open_[i]
    for inc in open_.values():
        inc["t_end"] = inc.pop("last_contact")
        inc["duration_s"] = inc["t_end"] - inc["t_start"]
        done.append(_classify(inc))
    done.sort(key=lambda d: d["t_start"])
    return done


def trial_contacts(rows):
    rows = list(rows)
    ticks = [r.get("ticks") for r in rows]
    usable = (len(rows) >= 2 and all(isinstance(t, int) and t >= 0 for t in ticks)
              and ticks[-1] > ticks[0] and all(b >= a for a, b in zip(ticks, ticks[1:]))
              and all(r.get("truth") and r.get("robots") is not None
                      and len(r["robots"]) % 4 == 0 for r in rows))
    pair_ticks = union_ticks = previous_count = 0
    rows = [r for r in rows if r.get("truth")]
    out = dict(contact_pair_physics_s=None, contact_union_physics_s=None,
               min_clearance_m=None, contacts=0, contact_s=0.0, initiated_by_us=0,
               rel_speed_mps=None, near_misses=0, worst_t=None, samples=len(rows))
    if not rows:
        return out
    state = {}  # robot index -> (in_contact, near, onset info)
    prev = None
    worst = math.inf
    for r in rows:
        x, y, h = r["truth"][:3]
        robots = _groups(r.get("robots") or [], 4)
        if usable and prev is not None:
            elapsed = r["ticks"] - prev["ticks"]
            pair_ticks += previous_count * elapsed
            if previous_count:
                union_ticks += elapsed
        previous_count = 0
        dt = r["t"] - prev["t"] if prev else 0.0
        for i, (rx, ry, rh, _) in enumerate(robots):
            c = box_clearance(x, y, h, OWN_HALF, rx, ry, rh, OTHER_HALF)
            if c < worst:
                worst, out["worst_t"] = c, r["t"]
            was = state.get(i, (False, False))
            if c < 0:
                previous_count += 1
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
    if usable:
        out["contact_pair_physics_s"] = pair_ticks * 0.004
        out["contact_union_physics_s"] = union_ticks * 0.004
    out["near_misses"] += sum(1 for v in state.values() if v[1] and not v[0])
    out["min_clearance_m"] = None if worst == math.inf else worst
    inc = contact_incidents(rows)
    out["incident_list"] = inc
    out["incidents"] = len(inc)
    for key, cls in (("incidents_planner", "planner_induced"),
                     ("incidents_pinning", "sustained_pinning"),
                     ("incidents_incidental", "incidental")):
        out[key] = sum(1 for d in inc if d["class"] == cls)
    return out


def main():
    for folder in map(Path, sys.argv[1:]):
        rows = json.loads((folder / "trial.json").read_text())["rows"]
        print(folder, json.dumps(trial_contacts(rows)))


if __name__ == "__main__":
    main()
