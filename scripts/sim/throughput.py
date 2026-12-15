"""Whole-window metrics for the team's MapleSim trials. Offline only."""

import argparse
import json
import math
from pathlib import Path
from collections import Counter

from summarize import distribution
from trial_clock import qualify


def angle(a):
    return math.remainder(a, math.tau)


def analyze(folder):
    f = folder / "trial.json"
    if not f.exists():
        return {"folder": str(folder), "passed": False, "error": "no trial"}
    data = json.loads(f.read_text())
    m, rows = data["metrics"], data["rows"]
    result = dict(folder=str(folder), passed=m["passed"], quality=qualify(rows))
    if len(rows) < 2:
        return result
    first = rows[0]["ticks"]
    duration = 0.004 * (rows[-1]["ticks"] - first)
    if duration <= 0:
        return result
    # Server stamps are a diagnostic of what Java published. They cannot
    # replace host-clock eligibility or identify individual physics substeps.
    published = []
    ages = []
    for row in rows:
        if row.get("tick_server_us", 0) <= 0:
            continue
        stamp = row["tick_server_us"] * 1e-6
        if not published or published[-1]["t"] != stamp:
            published.append(dict(t=stamp, ticks=row["ticks"]))
        ages.append((row["nt_read_us"] - row["tick_nt_us"]) / 1000)
    result["tick_publish_clock"] = qualify(published) if published else None
    result["tick_age_ms"] = distribution(ages)
    pickups = []
    distance = moving = stopped = unknown = 0.0
    reversals = stops = updates = oscillations = jumps = 0
    last_motion = last_heading = last_speed = last_acc = None
    accelerations = []
    jerks = []
    angular = []
    speeds = []
    evidence = Counter()
    samples = []
    coverage = set()
    revisits = 0
    previous_strip = set()
    hopper_time = None
    search_time = isolated_time = 0.0
    rolling_speed = []
    commands = []
    objective_changes = []
    evaluation_ms = []
    previous_objective = None
    start_search = None
    search_spans = []
    evaluations_over_budget = 0
    origin = m.get("start_monotonic_s")
    if origin is not None:
        for log in sorted((folder / "decisions").glob("*.jsonl")):
            for line in log.open():
                record = json.loads(line)
                stamp = record.get("t", 0) - origin
                if 0 <= stamp <= rows[-1]["t"]:
                    nav = record.get("navigation", {})
                    collection = nav.get("collection") or {}
                    if "evaluation_ms" in collection:
                        evaluation_ms.append(collection["evaluation_ms"])
                    evaluations_over_budget += int(bool(collection.get("budget_hit")))
                    key = nav.get("selected")
                    if key and key != previous_objective:
                        entering_search = key.startswith("neutral:")
                        if entering_search and start_search is None:
                            start_search = stamp
                        elif not entering_search and start_search is not None:
                            search_spans.append(
                                dict(start=start_search, end=stamp, resumed=True)
                            )
                            start_search = None
                        previous_objective = key
                        objective_changes.append(
                            dict(
                                host_s=stamp,
                                selected=key,
                                fuel_tracks=record.get("counts", {}).get("fuel"),
                                cells=len(collection.get("density", [])),
                                strategy=(collection.get("selected") or {}).get(
                                    "strategy"
                                ),
                                reason=(nav.get("proposal") or {}).get("reason"),
                            )
                        )
                    commands.append(
                        dict(
                            host_s=stamp,
                            proposal=nav.get("proposal"),
                            target=nav.get("selected"),
                            plan=(nav.get("plan") or {}).get("plan_id"),
                            replan=nav.get("replan_reason"),
                        )
                    )
    if start_search is not None:
        search_spans.append(dict(start=start_search, end=rows[-1]["t"], resumed=False))
    for a, b in zip(rows, rows[1:]):
        t = (b["ticks"] - first) * 0.004
        dt = (b["ticks"] - a["ticks"]) * 0.004
        pickups.extend([t] * max(0, b["collected"] - a["collected"]))
        if a["goal"] and b["goal"] and a["valid"] and b["valid"]:
            change = angle(b["goal"][2] - a["goal"][2])
            updates += int(
                abs(change) > math.radians(1)
                or math.dist(a["goal"][:2], b["goal"][:2]) > 0.01
            )
            if abs(change) > math.radians(3):
                oscillations += int(
                    last_heading is not None and last_heading * change < 0
                )
                last_heading = change
        if b.get("hopper", -1) >= 60 and hopper_time is None:
            hopper_time = t
        if dt <= 0:
            continue
        step = math.dist(a["truth"][:2], b["truth"][:2])
        if (
            a["estimate"]
            and b["estimate"]
            and math.dist(a["estimate"][:2], b["estimate"][:2]) > step + 0.25
        ):
            jumps += 1
        if dt > 0.2 or step > max(0.3, 6 * dt) or not b["speeds"]:
            unknown += dt
            last_speed = last_acc = last_motion = None
            continue
        if b.get("intake") and step < 0.8:
            # Approximate visited intake area from interpolated truth poses.
            strip = set()
            x, y, th = a["truth"]
            bx, by, bth = b["truth"]
            count_steps = max(1, math.ceil((step + 0.61 * abs(angle(bth - th))) / 0.05))
            for i in range(count_steps + 1):
                fraction = i / count_steps
                theta = th + angle(bth - th) * fraction
                c, s = math.cos(theta), math.sin(theta)
                for j in range(-8, 9):
                    strip.add(
                        (
                            round(
                                (x + (bx - x) * fraction + 0.43 * c - 0.05 * j * s) * 10
                            ),
                            round(
                                (y + (by - y) * fraction + 0.43 * s + 0.05 * j * c) * 10
                            ),
                        )
                    )
            revisits += len((strip - previous_strip) & coverage)
            coverage.update(strip)
            previous_strip = strip
        if "search" in b.get("reason", "").lower():
            search_time += dt
        if "single" in b.get("reason", "").lower():
            isolated_time += dt
        distance += step
        vx, vy, w = b["speeds"]
        h = b["truth"][2]
        velocity = (
            vx * math.cos(h) - vy * math.sin(h),
            vx * math.sin(h) + vy * math.cos(h),
            w,
        )
        speed = math.hypot(vx, vy)
        speeds.append(speed)
        if b["collected"] > a["collected"]:
            rolling_speed.append(speed)
        if speed < 0.1:
            stopped += dt
            if last_speed and math.hypot(*last_speed[:2]) >= 0.1:
                stops += 1
            evidence[
                b["reason"] if not b["valid"] else b["state"] + " " + b["mode"]
            ] += dt
        else:
            moving += dt
        if speed > 0.25:
            bearing = math.atan2(velocity[1], velocity[0])
            reversals += int(
                last_motion is not None and math.cos(bearing - last_motion) < -0.5
            )
            last_motion = bearing
        if last_speed is not None:
            accel = tuple((x - y) / dt for x, y in zip(velocity, last_speed))
            angular.append(abs(accel[2]))
            accelerations.append(math.hypot(*accel[:2]))
            if last_acc is not None:
                jerks.append(math.dist(accel[:2], last_acc[:2]) / dt)
            last_acc = accel
        last_speed = velocity
        samples.append(dict(physics_s=t, velocity=velocity, acceleration=last_acc))
    gaps = [b - a for a, b in zip(pickups, pickups[1:])]
    boundaries = [0.0, *pickups, duration]
    count = rows[-1]["collected"]
    result.update(
        seconds=duration,
        objective_changes=objective_changes,
        neutral_objective_spans_host_s=search_spans,
        candidate_ms=distribution(evaluation_ms),
        budget_hits=evaluations_over_budget,
        candidate_cycles=len(evaluation_ms),
        observed_idle_after_release_ms=m.get("release_to_observed_idle_ms"),
        requested_s=m.get("seconds"),
        end_physics_s=m.get("elapsed_physics_s"),
        tail_without_telemetry_s=max(
            0, (m.get("end_ticks", rows[-1]["ticks"]) - rows[-1]["ticks"]) * 0.004
        ),
        first_full_hopper_s=hopper_time,
        speed_at_pickup=distribution(rolling_speed),
        search_label_s=search_time,
        single_label_s=isolated_time,
        intake_area_m2=0.01 * len(coverage),
        repeat_cell_entries=revisits,
        commands=commands,
        collected=count,
        per_second=count / duration,
        pickups=pickups,
        first=pickups[0] if pickups else None,
        longest_dry_s=max(b - a for a, b in zip(boundaries, boundaries[1:])),
        gaps=gaps,
        distance=distance,
        per_meter=count / distance if distance else None,
        translating_pct=100 * moving / duration,
        stationary_pct=100 * stopped / duration,
        unmeasured_pct=100 * unknown / duration,
        stopped_s=evidence,
        stops=stops,
        reversals_per_minute=60 * reversals / duration,
        goal_threshold_crossings=updates,
        heading_sign_changes=oscillations,
        estimate_jumps=jumps,
        speed=distribution(speeds),
        acceleration=distribution(accelerations),
        angular_acceleration=distribution(angular),
        jerk=distribution(jerks),
        samples=samples,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    print(
        json.dumps([analyze(f) for f in parser.parse_args().folders], allow_nan=False)
    )
