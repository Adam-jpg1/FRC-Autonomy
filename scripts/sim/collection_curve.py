"""Collection-curve metrics from one closed-loop trial (physics-tick time base).

Use the harness start and end physics ticks, falling back to the sampled
range for older logs. Checkpoints hold the most recent counter reading.
Availability means the fixture inventory through the recorded window,
including scheduled synthetic waves. Unknown inventory has no percentage.

Searching time is measured two ways, both reported:
* ``search_reason_s``: physics time with the Jetson's stated reason
  containing "Search" (its own label, no hindsight), over the whole trial,
  and ``search_before_complete_s`` counting only time before the last
  available piece was collected (after depletion, searching is expected);
* ``tail_after_90_s``: time from 90% to 100% collection (or to the end),
  the cost of the last isolated pieces whatever the robot was doing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__:
    from .fixtures import FUEL, WAVES
else:
    from fixtures import FUEL, WAVES

TICK_S = 0.004
FRACTIONS = (0.25, 0.5, 0.8, 0.9, 1.0)
CHECKPOINTS = (5.0, 10.0, 15.0, 30.0)
WINDOW_S = 5.0


def _available(fixture, elapsed_ticks):
    if fixture == "waves":
        return len(FUEL[fixture]) + sum(t <= elapsed_ticks for t, _, _ in WAVES)
    if fixture in FUEL:
        return len(FUEL[fixture])
    return {"single": 1, "wall": 1, "empty": 0}.get(fixture)


def curve(trial_path) -> dict:
    trial = json.loads(Path(trial_path).read_text())
    rows = [r for r in trial["rows"] if isinstance(r.get("ticks"), int)]
    if not rows:
        return {}
    m = trial["metrics"]
    t0 = m.get("initial_ticks", rows[0]["ticks"])
    finish = m.get("end_ticks", rows[-1]["ticks"])
    last_tick, last_count = t0, 0
    for row in rows:
        if not last_tick <= row["ticks"] <= finish or row["collected"] < last_count:
            raise ValueError("nonmonotonic physics clock or pickup counter")
        last_tick, last_count = row["ticks"], row["collected"]
    pts = [(TICK_S * (r["ticks"] - t0), r["collected"], r.get("reason") or "") for r in rows]
    end = TICK_S * (finish - t0)
    final = pts[-1][1]
    available = _available(m.get("fixture"), finish - t0)
    if available is not None and final > available:
        # Fixture definitions can change between recording and analysis.
        available = None
    out = dict(available=available, final=final, duration_s=end)
    for f in FRACTIONS:
        if not available:
            out[f"t{int(f * 100)}_s"] = None
            continue
        need = f * available
        out[f"t{int(f * 100)}_s"] = next((t for t, c, _ in pts if c >= need - 1e-9), None)
    for cp in CHECKPOINTS:
        out[f"at{int(cp)}s"] = next((c for t, c, _ in reversed(pts) if t <= cp), None) if end >= cp else None
    # Marginal throughput: pieces per second in consecutive windows.
    marginal = []
    w = 0.0
    while w < end:
        a = next((c for t, c, _ in reversed(pts) if t <= w), 0) if w else 0
        b = next((c for t, c, _ in reversed(pts) if t <= min(w + WINDOW_S, end)), a)
        marginal.append(round((b - a) / min(WINDOW_S, end - w), 3))
        w += WINDOW_S
    out["marginal_pps"] = marginal
    search = before = 0.0
    done = out["t100_s"] if out["t100_s"] is not None else end
    for (ta, _, ra), (tb, _, _) in zip(pts, pts[1:]):
        if "search" in ra.lower():
            search += tb - ta
            if ta < done:
                before += min(tb, done) - ta
    out["search_reason_s"] = search
    out["search_before_complete_s"] = before
    t90 = out["t90_s"]
    out["tail_after_90_s"] = None if t90 is None else done - t90
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(json.dumps(dict(trial=path, **curve(path))))
