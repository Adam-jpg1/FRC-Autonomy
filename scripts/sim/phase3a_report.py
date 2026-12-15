"""Summarize timing eligibility and low-speed episodes from completed or failed trials."""

import argparse
import json
import math
from pathlib import Path

from trial_clock import qualify


def summarize(path):
    data = json.loads(path.read_text())
    m, rows = data["metrics"], data["rows"]
    quality = qualify(rows)
    episodes = []
    for a, b in zip(rows, rows[1:]):
        dt = b["t"] - a["t"]
        if not a["speeds"] or dt > 0.15:
            kind = "missing telemetry"
        elif math.hypot(*a["speeds"][:2]) >= 0.1:
            continue
        elif not a["valid"]:
            kind = "goal invalid"
        elif a["state"] != "FOLLOWING":
            kind = "receiver " + a["state"]
        else:
            kind = "low speed during " + a["mode"]
        evidence = (kind, a["reason"])
        if (
            not episodes
            or episodes[-1]["end"] != a["t"]
            or episodes[-1]["evidence"] != evidence
        ):
            episodes.append(dict(start=a["t"], evidence=evidence))
        episodes[-1]["end"] = b["t"]
    for episode in episodes:
        episode["duration_s"] = episode["end"] - episode["start"]
    transitions = []
    previous = {}
    start = m.get("start_monotonic_s")
    if start is not None and rows:
        for log in sorted((path.parent / "decisions").glob("*.jsonl")):
            with log.open() as stream:
                for line in stream:
                    decision = json.loads(line)
                    t = decision.get("t", 0) - start
                    if not 0 <= t <= rows[-1]["t"]:
                        continue
                    nav = decision.get("navigation", {})
                    state = dict(
                        target=nav.get("selected"),
                        plan=(nav.get("plan") or {}).get("plan_id"),
                        stop=nav.get("proposal", {}).get("stop_reason"),
                    )
                    if state != previous:
                        transitions.append(
                            dict(host_s=t, **state, replan=nav.get("replan_reason"))
                        )
                        previous = state
    pickups = [
        (0.004 * (row["ticks"] - rows[0]["ticks"]))
        for prev, row in zip(rows, rows[1:])
        for _ in range(max(0, row["collected"] - prev["collected"]))
    ]
    return dict(
        path=str(path),
        transitions=transitions,
        pickup_physics_s=pickups,
        mean_pickup_gap_s=(pickups[-1] - pickups[0]) / (len(pickups) - 1)
        if len(pickups) > 1
        else None,
        completed=m["passed"],
        timing=quality,
        collected=m.get("collected"),
        first=m.get("time_to_first_pickup_s"),
        peak_displacement=m.get("max_displacement_m"),
        takeover=m.get("driver_fpga_s"),
        episodes=episodes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    print(
        json.dumps(
            [
                summarize(f / "trial.json")
                if (f / "trial.json").exists()
                else dict(path=str(f), completed=False, error="missing trial")
                for f in p.parse_args().folders
            ],
            indent=2,
        )
    )
