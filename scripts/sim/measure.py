"""Evaluate paired desktop trial directories. Never read from autonomy."""

import argparse
import json
import math
import statistics
from pathlib import Path

from summarize import distribution, summarize


def measure(folder):
    m = summarize(folder)
    if "fixture" not in m:
        return m
    rows = json.loads((folder / "trial.json").read_text())["rows"]
    if not rows:
        return dict(m, error="no active samples")
    contact_times = []
    acceleration = []
    near = []
    distance = stationary = valid_hold = invalid_hold = 0.0
    last_vector = None
    reversals = 0
    first_motion = None
    longest = duration = 0.0
    omitted = unmeasured = before_last = 0.0
    last_pickup = max(
        (b["t"] for a, b in zip(rows, rows[1:]) if b["collected"] > a["collected"]),
        default=None,
    )
    for a, b in zip(rows, rows[1:]):
        dt = b["t"] - a["t"]
        if dt <= 0:
            continue
        contact_times.extend([b["t"]] * max(0, b["collected"] - a["collected"]))
        x, y = b["truth"][:2]
        for i in range(0, len(b["robots"]), 4):
            rx, ry = b["robots"][i : i + 2]
            near.append(math.hypot(rx - x, ry - y))
        dx, dy = x - a["truth"][0], y - a["truth"][1]
        if dt > 0.15 or math.hypot(dx, dy) > max(0.25, 6 * dt):
            omitted += dt
            duration = 0.0
            last_vector = None
            continue
        distance += math.hypot(dx, dy)
        if not a["speeds"] or not b["speeds"]:
            duration = 0.0
            unmeasured += dt
            last_vector = None
            continue
        speed = math.hypot(*b["speeds"][:2])
        acceleration.append((speed - math.hypot(*a["speeds"][:2])) / dt)
        if speed < 0.1:
            stationary += dt
            if last_pickup is not None and b["t"] <= last_pickup:
                before_last += dt
            duration += dt
            longest = max(longest, duration)
            if not b["valid"]:
                invalid_hold += dt
            elif b["state"] == "FOLLOWING" and b["mode"] == "PATHFIND":
                valid_hold += dt
        else:
            duration = 0.0
        if speed > 0.25:
            if first_motion is None:
                first_motion = b["t"]
            theta = b["truth"][2]
            heading = theta + math.atan2(b["speeds"][1], b["speeds"][0])
            if last_vector is not None and math.cos(heading - last_vector) < -0.5:
                reversals += 1
            last_vector = heading
    gaps = [b - a for a, b in zip(contact_times, contact_times[1:])]
    m.update(
        stationary_s=stationary,
        motion_omitted_s=omitted + unmeasured,
        distance_omitted_s=omitted,
        stationary_through_last_pickup_s=before_last
        if last_pickup is not None
        else None,
        invalid_stationary_s=invalid_hold,
        stationary_pathfind_s=valid_hold,
        longest_stationary_s=longest,
        first_motion_s=first_motion,
        distance_m=distance,
        minimum_center_separation_m=min(near, default=None),
        reversals=reversals,
        speed_derivative_mps2=distribution(acceleration),
        pickups=contact_times,
        mean_gap_s=statistics.mean(gaps) if gaps else None,
        max_gap_s=max(gaps, default=None),
        meters_per_piece=distance / m["collected"] if m.get("collected") else None,
    )
    timing = {}
    stops = {}
    targets = []
    replans = 0
    for f in sorted((folder / "decisions").glob("*.jsonl")):
        with f.open() as stream:
            for line in stream:
                s = json.loads(line)
                if (
                    "navigation" not in s
                    or not 0 <= s["t"] - m["start_monotonic_s"] <= rows[-1]["t"]
                ):
                    continue
                n = s["navigation"]
                if n.get("selected"):
                    targets.append(n["selected"])
                reason = n.get("proposal", {}).get("stop_reason", "")
                if reason:
                    stops[reason] = stops.get(reason, 0) + 1
                replans += int(bool(n.get("replan_reason") and n.get("plan")))
                for k, v in {
                    **s["timing"],
                    "planning_ms": n.get("planning_ms"),
                    "evaluation_ms": n.get("collection", {}).get("evaluation_ms"),
                }.items():
                    if k.endswith("_ms") and v is not None:
                        timing.setdefault(k, []).append(v)
                for frame in s["frames"]:
                    if frame.get("age_s") is not None:
                        timing.setdefault("frame_age_ms", []).append(
                            frame["age_s"] * 1000
                        )
    m.update({k: distribution(v) for k, v in timing.items()})
    m.update(
        stops_by_cycle=stops,
        selected_key_changes=sum(a != b for a, b in zip(targets, targets[1:])),
        plan_events=replans,
    )
    return m


def paired(a, b):
    for k in (
        "fixture",
        "seed",
        "camera_seed",
        "actors",
        "start",
        "station",
        "seconds",
        "sensor",
    ):
        if a.get(k) != b.get(k) or k not in a:
            raise ValueError("unmatched trial field: " + k)
    keys = (
        "collected",
        "time_to_first_pickup_s",
        "stationary_s",
        "stationary_pathfind_s",
        "stationary_through_last_pickup_s",
        "selected_key_changes",
        "plan_events",
        "distance_m",
        "meters_per_piece",
        "reversals",
    )
    return {
        k: b[k] - a[k] for k in keys if a.get(k) is not None and b.get(k) is not None
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", nargs="+", type=Path)
    parser.add_argument(
        "--reference", default="base", help="use driver for recorded human runs"
    )
    args = parser.parse_args()
    output = {}
    for pair in args.pairs:
        a, b = measure(pair / args.reference), measure(pair / "pass")
        output[str(pair)] = {
            "reference": a,
            "candidate": b,
            "delta": paired(a, b) if "fixture" in a and "fixture" in b else None,
        }
    print(json.dumps(output, allow_nan=False, indent=2))
