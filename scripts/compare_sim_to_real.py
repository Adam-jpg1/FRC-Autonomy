"""Compare two synchronized trial exports on elapsed seconds from a shared event.

Inputs are trial JSON files containing rows with t (seconds), truth and estimate
(blue-field x,y,theta in m,m,rad), speeds (robot vx,vy,omega), collected and
optional perception_latency_ms. Set t=0 at the same command edge in both logs.
Never use estimator pose as physical truth. Missing channels remain unmeasured.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def channels(rows):
    out = {}
    for field, names in (("truth", ("x_m", "y_m", "yaw_rad")),
                         ("speeds", ("forward_mps", "strafe_mps", "spin_radps"))):
        points = [(row["t"], *row[field]) for row in rows if row.get(field) is not None]
        if points:
            data = np.asarray(points, dtype=float).T
            for name, values in zip(names, data[1:]):
                out[name] = (data[0], np.unwrap(values) if name == "yaw_rad" else values)
    for field in ("collected", "perception_latency_ms", "pose_error_m"):
        points = []
        for r in rows:
            value = r.get(field)
            if field == "pose_error_m" and r.get("estimate") and r.get("truth"):
                value = math.dist(r["estimate"][:2], r["truth"][:2])
            if value is not None:
                points.append((r["t"], value))
        if points:
            out[field] = np.asarray(points, dtype=float).T
    if "forward_mps" in out:
        t, v = out["forward_mps"]
        if len(t) >= 2:
            out["longitudinal_acceleration_mps2"] = (t[1:], np.diff(v)/np.diff(t))
    return out


def load(path):
    rows = json.loads(path.read_text())["rows"]
    t = [r["t"] for r in rows]
    if len(t) < 2 or not np.all(np.isfinite(t)) or min(np.diff(t)) <= 0:
        raise ValueError(f"{path} requires strictly increasing, finite synchronized timestamps")
    return channels(rows)


def compare(sim, real, max_gap):
    result = {}
    for name in sorted(sim.keys() & real.keys()):
        t, x = real[name]
        u, y = sim[name]
        right = np.searchsorted(u, t)
        index = np.clip(right, 0, len(u)-1)
        left = np.clip(right-1, 0, len(u)-1)
        keep = (t >= u[0]) & (t <= u[-1]) & ((u[index]-u[left] <= max_gap) | (u[index] == t))
        if name == "collected":
            prediction = y[np.maximum(0, np.searchsorted(u, t[keep], side="right")-1)]
        else:
            prediction = np.interp(t[keep], u, y)
        err = prediction - x[keep]
        if name == "yaw_rad":
            err = np.arctan2(np.sin(err), np.cos(err))
        if len(err) and np.isfinite(err).all():
            result[name] = dict(samples=len(err), bias=float(np.mean(err)),
                                rmse=float(np.sqrt(np.mean(err**2))),
                                p95_abs=float(np.percentile(np.abs(err), 95)))
    if not result:
        raise ValueError("no overlapping synchronized measurements")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--real", type=Path, required=True)
    p.add_argument("--split", choices=["calibration", "held-out"], required=True)
    p.add_argument("--maneuver", required=True)
    p.add_argument("--max-gap", type=float, default=.1)
    a = p.parse_args()
    if a.sim.samefile(a.real):
        p.error("select separate simulation and measured logs")
    print(json.dumps(dict(split=a.split, maneuver=a.maneuver, sim=str(a.sim), measured=str(a.real),
                          channels=compare(load(a.sim), load(a.real), a.max_gap)), indent=2))


if __name__ == "__main__":
    main()
