"""Offline evidence for one crossing. Run with a trial directory argument."""
import json
import math
from pathlib import Path
import sys

from contact_metrics import trial_contacts
from cross_errors import evaluate
from execution_report import report, distribution
from incident_windows import windows


def audit(folder):
    trial = json.loads((folder / "trial.json").read_text())
    data = (folder / "replay.html").read_text().split(
        '<script id="embedded" type="application/json">', 1)[1]
    snaps = json.loads(data.split('</script>', 1)[0])["snapshots"]
    rows = trial["rows"]
    traces = windows(snaps, rows)
    metrics = trial["metrics"]
    hold = [dict(row, truth=rows[0]["truth"]) for row in rows]
    # Frozen actor path counterfactual is only meaningful before first contact.
    contact = trial_contacts(rows)
    if traces:
        hold = [r for r in hold if r["t"] <= traces[0]["incident"]["t_start"]]
    stats = report(trial)["stats"]
    stationary = sum((b["ticks"]-a["ticks"])*.004 for a, b in zip(rows, rows[1:])
                     if a.get("speeds") and math.hypot(*a["speeds"][:2]) < .1)
    first_track = next((s["physics"]["t"] for s in snaps if "physics" in s
                        and any(tr["kind"] == "robot" for tr in s["tracks"])), None)
    return dict(name=folder.name, first_track_host_s=first_track,
                min_clearance_m=contact["min_clearance_m"],
                raw_contacts=contact["contacts"], seed=metrics["seed"],
                camera_seed=metrics["camera_seed"], fresh=metrics.get("fresh_perception", False),
                qualified=metrics["clock_quality"]["qualified"],
                passed=metrics["passed"], pickups=metrics["collected"],
                union_s=contact["contact_union_physics_s"], incidents=len(traces),
                stationary_s=round(stationary, 3),
                hold_clearance_m=trial_contacts(hold)["min_clearance_m"],
                timings={key: distribution([s["timing"][key] for s in snaps
                                            if s.get("timing", {}).get(key) is not None])
                         for key in ("navigation_ms", "tracking_ms")},
                latency_ms=stats.get("publish_request_ms"), tracking=evaluate(snaps),
                windows=traces)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), allow_nan=False))
