"""Per-trial collection metrics for the Phase 3 benchmark (simulation evaluation).

Everything here reads a recorded trial.json AFTER the run. Simulator truth
(pose, robots, the physical pickup counter) is used only for scoring, never
fed back to the autonomy.

Pickups are the Java/MapleSim intake counter (``collected``), i.e. physical
pickups in the physics sim, not predicted contacts.

Definitions
-----------
* time base: physics ticks (0.004 s) from the first sampled row, like
  collection_curve.py.
* ``idle_s``: time not spent collecting: the sum of gaps between consecutive
  pickups longer than ``IDLE_GAP_S``, plus the time from the last pickup to
  the end of the trial while pieces remain (after the last available piece,
  nothing is left to collect, so that time is not idle).
* ``path_m``: length of the true robot path (truth x, y).
* ``fuel_per_m``: final pickups / path_m.
* ``heading_reversals_per_s``: sign changes of the true yaw rate where both
  sides exceed ``YAW_RATE_MIN`` rad/s, per second (heading oscillation).
* ``replans``: decision reasons containing "replanned"; ``no_route_s``:
  time with a reason containing "no feasible route" or "no route";
  ``hold_s``: "holding" or "making room".
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from collection_curve import TICK_S, curve
from contact_metrics import trial_contacts

IDLE_GAP_S = 1.0
YAW_RATE_MIN = 0.5


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def metrics_from_rows(rows, available=None) -> dict:
    rows = [r for r in rows if isinstance(r.get("ticks"), int)]
    out = {}
    if not rows:
        return out
    t0 = rows[0]["ticks"]
    ts = [TICK_S * (r["ticks"] - t0) for r in rows]
    end = ts[-1]
    counts = [r.get("collected") or 0 for r in rows]
    final = counts[-1]
    available = available or final
    pickups = [ts[i] for i in range(1, len(rows)) if counts[i] > counts[i - 1]]
    idle = 0.0
    last = 0.0
    for p in pickups:
        if p - last > IDLE_GAP_S:
            idle += p - last
        last = p
    if final < available and end - last > IDLE_GAP_S:
        idle += end - last
    out["idle_s"] = round(idle, 3)
    path = 0.0
    prev = None
    yaw_rates = []
    for t, r in zip(ts, rows):
        tr = r.get("truth")
        if not tr:
            continue
        if prev is not None:
            pt, pr = prev
            path += math.hypot(tr[0] - pr[0], tr[1] - pr[1])
            if t > pt:
                yaw_rates.append(_wrap(tr[2] - pr[2]) / (t - pt))
        prev = (t, tr)
    out["path_m"] = round(path, 3)
    out["fuel_per_s"] = round(final / end, 3) if end > 0 else None
    out["fuel_per_m"] = round(final / path, 3) if path > 0.05 else None
    flips = 0
    sign = 0
    for w in yaw_rates:
        if abs(w) < YAW_RATE_MIN:
            continue
        s = 1 if w > 0 else -1
        if sign and s != sign:
            flips += 1
        sign = s
    out["heading_reversals_per_s"] = round(flips / end, 3) if end > 0 else None
    replans = no_route = hold = 0.0
    for (ta, ra), tb in zip(((t, (r.get("reason") or "").lower()) for t, r in zip(ts, rows)), ts[1:]):
        if "replanned" in ra:
            replans += 1
        if "no feasible route" in ra or "no route" in ra:
            no_route += tb - ta
        if "holding" in ra or "making room" in ra:
            hold += tb - ta
    out["replans"] = int(replans)
    out["no_route_s"] = round(no_route, 3)
    out["hold_s"] = round(hold, 3)
    return out


def trial_metrics(trial_path) -> dict:
    path = Path(trial_path)
    trial = json.loads(path.read_text())
    cv = curve(path)
    out = dict(cv)
    out.update(metrics_from_rows(trial["rows"], cv.get("available")))
    contacts = trial_contacts(trial["rows"])
    out.update(contacts=contacts["contacts"], contacts_we_started=contacts["initiated_by_us"],
               min_clearance_m=contacts["min_clearance_m"])
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(dict(trial=p, **trial_metrics(p))))
