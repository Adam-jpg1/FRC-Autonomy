"""Sequence-correlated desktop measurements from instrumented team simulator trials."""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def distribution(xs):
    xs = sorted(xs)
    return dict(
        n=len(xs),
        **{str(p): xs[round((len(xs) - 1) * p / 100)] for p in (50, 95, 99, 100) if xs},
    )


def report(trial):
    rows, m = trial["rows"], trial["metrics"]
    if not rows:
        return {"passed": False}
    stages = {s[0]: s for r in rows for s in r.get("stages", []) if len(s) == 10}
    metrics = defaultdict(list)
    counts = Counter()
    seen = set()
    last = None
    responses = []
    for r in rows:
        for e in r.get("lifecycle", []):
            counts[int(e[2])] += 1
            if e[2] in (1, 2, 3, 7):
                metrics["init_us"].append(e[5])
        for a in r.get("references", []):
            (
                beat,
                stamp,
                accepted,
                request,
                identity,
                short,
                x,
                y,
                h,
                vx,
                vy,
                w,
                k,
                veto,
                mx,
                my,
                mw,
                ctre,
            ) = a[:18]
            if not stamp <= accepted <= request:
                raise ValueError("inconsistent NT clocks")
            if beat not in seen:
                metrics["publish_request_ms"].append((request - stamp) / 1000)
                metrics["poll_request_ms"].append((request - accepted) / 1000)
                metrics["publish_poll_ms"].append((accepted - stamp) / 1000)
                seen.add(beat)
                if beat in stages:
                    _, created, rx, sent, px, py, pw, field, cycle, done = stages[beat]
                    metrics["cycle_to_output_ms"].append((done - cycle) * 1000)
                    metrics["output_to_nt_set_ms"].append((sent - created) * 1000)
                    if rx:
                        metrics["udp_to_bridge_ms"].append((rx - created) * 1000)
                        metrics["bridge_to_set_ms"].append((sent - rx) * 1000)
                    if field:
                        metrics["proposal_request_mps"].append(
                            math.hypot(px - vx * k, py - vy * k)
                        )
                        metrics["proposal_observed_mps"].append(
                            math.hypot(px - mx, py - my)
                        )
                        metrics["proposal_request_radps"].append(abs(pw - w))
            if last is not None:
                if ctre > last[17]:
                    metrics["ctre_sample_interval_ms"].append(1000 * (ctre - last[17]))
                metrics["request_interval_ms"].append((request - last[3]) / 1000)
                if identity != last[4]:
                    metrics["replacement_dxy"].append(
                        math.hypot(x - last[6], y - last[7])
                    )
                    metrics["replacement_degrees"].append(
                        abs(math.degrees(math.remainder(h - last[8], math.tau)))
                    )
            last = a
            metrics["request_observed_mps"].append(math.hypot(vx * k - mx, vy * k - my))
            metrics["veto"].append(veto)
            metrics["request_observed_radps"].append(abs(w - mw))
            metrics["short_request_mps" if short else "path_request_mps"].append(
                math.hypot(vx * k, vy * k)
            )
            wheel = [a[i : i + 4] for i in range(18, 34, 4)]
            for target, angle, speed, actual in wheel:
                metrics["wheel_vector_error_mps"].append(
                    math.hypot(
                        target * math.cos(angle) - speed * math.cos(actual),
                        target * math.sin(angle) - speed * math.sin(actual),
                    )
                )
                metrics["wheel_target_abs"].append(abs(target))
            responses.append(
                (
                    request,
                    math.hypot(vx * k, vy * k),
                    max(abs(z[0]) for z in wheel),
                    max(abs(z[2]) for z in wheel),
                    math.hypot(mx, my),
                )
            )
    start = next((s for s, *v in responses if v[0] > 0.1), None)
    edges = {}
    if start is not None:
        for i, key in enumerate(("target", "wheel", "chassis"), 2):
            edges[key] = next(
                (
                    (p[0] - start) / 1000
                    for p in responses
                    if p[0] >= start and p[i] > 0.08
                ),
                None,
            )
    if last and m.get("stimulus"):
        for r in rows:
            if r["t"] < rows[-1]["t"] - 0.5:
                continue
            x, y, h = r["truth"]
            metrics["final_heading_deg"].append(
                abs(math.degrees(math.remainder(h - last[8], math.tau)))
            )
            metrics["final_xy_m"].append(math.hypot(x - last[6], y - last[7]))
            if m["stimulus"] in (
                "rolling",
                "position",
                "heading",
                "forward",
                "reverse",
                "left",
                "right",
            ):
                metrics["final_cross_m"].append(
                    abs(x - 8) if m["stimulus"] in ("left", "right") else abs(y - 4)
                )
    collected = rows[-1]["collected"]
    return dict(
        passed=m.get("passed"),
        clock=m.get("clock_quality"),
        case=m.get("stimulus") or m["fixture"],
        seed=m["seed"],
        architecture=m.get("architecture"),
        collected=collected,
        last_pickup_s=next(
            (
                0.004 * (r["ticks"] - rows[0]["ticks"])
                for r in rows
                if collected and r["collected"] == collected
            ),
            None,
        ),
        starts=sum(counts[i] for i in (1, 2, 3, 7)),
        events=dict(counts),
        vetoes=sum(metrics["veto"]),
        sampled_response_ms=edges,
        release=m.get("release_to_observed_idle_ms"),
        stick=m.get("stick_to_motion_ms"),
        cut=m.get("cut_to_idle_ms"),
        stats={k: distribution(v) for k, v in metrics.items()},
    )


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return json.load(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            {str(path): report(read(path)) for path in args.paths},
            allow_nan=False,
            indent=2,
        )
    )
