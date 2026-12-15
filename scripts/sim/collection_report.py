"""Evidence for full-run, paired collection tests. Desktop evaluation only."""

import argparse
import json
import math
from pathlib import Path

from fixtures import FUEL
from summarize import distribution
from throughput import analyze


def alignment(rows, metrics):
    """Initial symmetric fixture plane, oriented along start to group bearing."""
    fixture = metrics["fixture"]
    if fixture not in ("mirror_left", "mirror_right", "line", "dense", "wide", "left25", "right25", "left75", "right75", "ahead"):
        return None
    pieces = FUEL[fixture]
    x, y, _ = metrics["start"]
    cx, cy = (sum(p[k] for p in pieces) / len(pieces) for k in range(2))
    angle = math.atan2(cy - y, cx - x)
    c, s = math.cos(angle), math.sin(angle)
    entry = min(c * (u - x) + s * (v - y) for u, v in pieces)
    lateral = []
    at_entry = None
    touched = set()
    for row in rows:
        u, v, h = row["truth"]
        a, b = math.cos(h), math.sin(h)
        dx, dy = u + 0.43 * a - x, v + 0.43 * b - y
        ahead = dx * c + dy * s
        if row.get("intake"):
            for i, (px, py) in enumerate(pieces):
                ux, uy = px - u, py - v
                if (
                    abs(a * ux + b * uy - 0.43) <= 0.14
                    and abs(a * uy - b * ux) <= 0.365
                ):
                    touched.add(i)
        if at_entry is None and ahead >= entry:
            at_entry = dict(
                lateral_m=dy * c - dx * s,
                heading_deg=math.degrees(math.remainder(h - angle, math.tau)),
                physics_s=(row["ticks"] - rows[0]["ticks"]) * 0.004,
            )
        if at_entry is None:
            lateral.append(abs(dy * c - dx * s))
    return dict(
        entry=at_entry,
        approach_cross_track_m=distribution(lateral),
        initial_sites_with_sampled_lip_overlap=len(touched),
        inventory=len(pieces),
    )


def intervals(rows):
    episodes = []
    for a, b in zip(rows, rows[1:]):
        dt = 0.004 * (b["ticks"] - a["ticks"])
        if dt <= 0:
            continue
        if dt > 0.2 or not b.get("speeds"):
            label = "unknown sample"
        elif math.hypot(*b["speeds"][:2]) >= 0.1:
            continue
        elif not b["valid"]:
            label = "invalid " + b["reason"]
        elif b["state"] == "ENDED_SHORT":
            label = "ended short"
        elif b["state"] == "ARRIVED":
            label = "arrived"
        elif b["state"] == "FOLLOWING":
            label = "low speed " + b["mode"]
        else:
            label = "receiver " + b["state"]
        start = a["ticks"] - rows[0]["ticks"]
        if (
            not episodes
            or episodes[-1]["cause"] != label
            or episodes[-1]["end"] != start
        ):
            episodes.append(dict(start=start, cause=label))
        episodes[-1]["end"] = b["ticks"] - rows[0]["ticks"]
    return [
        dict(
            start_s=0.004 * r["start"],
            duration_s=0.004 * (r["end"] - r["start"]),
            cause=r["cause"],
        )
        for r in episodes
    ]


def report(folder):
    data = analyze(folder)
    data.pop("samples", None)
    cmds = data.pop("commands", [])
    if not (folder / "trial.json").exists():
        return data
    trial = json.loads((folder / "trial.json").read_text())
    rows = trial["rows"]
    m = trial["metrics"]
    data.update(
        {
            k: m.get(k)
            for k in (
                "seed",
                "fixture",
                "station",
                "camera_seed",
                "sensor",
                "start",
                "driver_fpga_s",
                "stick_to_motion_ms",
                "stick_to_first_observed_speed_ms",
                "cut_to_idle_ms",
                "release_to_observed_idle_ms",
            )
        }
    )
    if not rows:
        return data
    states = [r.get("execution") for r in rows if len(r.get("execution", [])) == 10]
    episodes = intervals(rows)
    data.update(
        intervals=episodes,
        alignment=alignment(rows, m),
        valid_ended_short_s=sum(
            r["duration_s"] for r in episodes if r["cause"] == "ended short"
        ),
        observed_short_events=sum(
            b["state"] == "ENDED_SHORT" and a["state"] != "ENDED_SHORT"
            for a, b in zip(rows, rows[1:])
        ),
        child_starts=max((v[2] for v in states), default=None),
        observed_retries=len({v[2] for v in states if v[3]}),
        planning_decisions=len(cmds),
    )
    inventory = len(FUEL.get(m["fixture"], []))
    if m["fixture"] == "waves":
        from fixtures import WAVES
        inventory += sum(t <= rows[-1]["ticks"]-m["initial_ticks"] for t, _, _ in WAVES)
    if inventory:
        data["fraction_collected"] = m.get("collected", 0) / inventory
    planning = []
    feedback = 0
    sequences = 0
    for file in sorted((folder / "decisions").glob("*.jsonl")):
        with file.open() as stream:
            for line in stream:
                d = json.loads(line)
                if not 0 <= d.get("t", 0) - m["start_monotonic_s"] <= rows[-1]["t"]:
                    continue
                nav = d.get("navigation", {})
                feedback += int(bool(nav.get("execution")))
                sequences += int(
                    bool(
                        ((nav.get("collection") or {}).get("selected") or {}).get(
                            "future"
                        )
                    )
                )
                if "navigation_ms" in d.get("timing", {}):
                    planning.append(d["timing"]["navigation_ms"])
    data.update(
        navigation_ms=distribution(planning),
        feedback_cycles=feedback,
        future_cycles=sequences,
        decision_hz=len(cmds) / rows[-1]["t"] if rows[-1]["t"] else None,
    )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    print(json.dumps([report(f) for f in p.parse_args().folders], allow_nan=False))
