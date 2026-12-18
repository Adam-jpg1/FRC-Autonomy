"""Paired desktop microbenchmark, independent of MapleSim and camera inference.

Run from a full Git checkout. Compare the pinned visibility and tactical code to the checkout.
Both arms use the same configuration. Each sample starts with a new
map, two overlapping views and five occluders. Observation and setup are
excluded from timing. Fixed repeats the same pose, varied changes position
and yaw. The randomized stress set changes geometry too and is untimed.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from types import ModuleType

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from frc_perception import visibility, tactical
from frc_perception.config import VisibilityConfig
from frc_perception.tactical import RobotState

BASE = "f03f2a522db2028029be24cd2e289cebdecbdd84"
ANGLES = tuple(2 * math.pi * i / 24 for i in range(24))
ROBOTS = [
    RobotState(x, y, vx, vy, 0.6, moving=True, track_id=i)
    for i, (x, y, vx, vy) in enumerate([
        (8, 2, 0, 1.3), (9, 6, 0.5, -0.7), (4, 1, 1, 0),
        (11, 4, -0.7, 0), (3, 6, -0.9, 0.2)
    ])
]


def original(name):
    # Execute only the pinned, reviewed Git blob, never an arbitrary CLI ref.
    code = subprocess.check_output(
        ["git", "show", BASE + f":frc_perception/{name}.py"], cwd=ROOT)
    module = ModuleType(f"frc_perception._reference_{name}")
    module.__package__ = "frc_perception"
    sys.modules[module.__name__] = module
    exec(compile(code, BASE + f"/{name}.py", "exec"), module.__dict__)
    return module


def planner(engine):
    def walls(x, y):
        return np.minimum(np.minimum(x, 16 - x), np.minimum(y, 8 - y))

    field = walls((np.arange(160)[:, None] + .5) / 10, (np.arange(80) + .5) / 10)
    return engine.TacticalPlanner(engine.TacticalLimits(3, 3.5, .6), walls, engine.CostToGo(field, .1, .6),
                           field_size=(16, 8))


def sample(module, pose, mode, cfg, body, cameras, blockers, now, engine=tactical):
    x, y, heading = pose
    grid = module.VisibilityMap(16, 8, cfg)
    grid.observe(cameras, 1., blockers)
    length, width, side = body

    def cap(angle):
        return grid.speed_cap(x, y, 3 * math.cos(angle), 3 * math.sin(angle),
                              length, width, heading, now, side)

    tactical = planner(engine) if mode == "tactical" else None
    start = time.perf_counter_ns()
    if tactical:
        choice = tactical.choose(pose, (.7, .1), ROBOTS, [(12., 4., 1.)],
                                 speed_cap=lambda a: cap(a).cap_mps)
        result = choice.vx, choice.vy, choice.hold
    else:
        result = [cap(a) for a in (ANGLES if mode == "batch" else (heading,))]
    elapsed = (time.perf_counter_ns() - start) / 1e6
    return elapsed, result if tactical else [vars(c) for c in result]


def fixture(rng, layout):
    pose = (6., 4., 0.)
    cfg = VisibilityConfig()
    body = (.42, .43, .43)
    blockers = [(r.x, r.y, r.radius_m) for r in ROBOTS]
    yaws, fov, now = [-30, 30], 70, 1.02
    if layout == "varied":
        pose = rng.uniform(5, 7), rng.uniform(3, 5), rng.uniform(-math.pi, math.pi)
    elif layout == "stress":
        cfg.cell_m = rng.choice([.075, .1, .125, .15, .2])
        cfg.horizon_m = rng.uniform(1., 5.)
        body = tuple(rng.uniform(.25, .55) for _ in range(3))
        # Exact and adjacent floating-point grid boundaries, including field edges.
        def coordinate(limit):
            x = min(limit, rng.randint(0, math.ceil(limit / cfg.cell_m)) * cfg.cell_m)
            return rng.choice([0., limit, x, math.nextafter(x, 0), rng.uniform(0., limit)])
        pose = coordinate(16), coordinate(8), rng.choice(ANGLES)
        yaws = rng.choice([[], [0], [0, 180], [-30, 30], [-30, 30, 180]])
        blockers = [(rng.uniform(0, 16), rng.uniform(0, 8), rng.uniform(.2, .8))
                    for _ in range(rng.randrange(6))]
        now = rng.choice([1., 1 + cfg.fresh_s, 1 + cfg.fresh_s + 1e-8])
        fov = rng.uniform(40, 130)
    x, y, h = pose
    cams = [visibility.CameraCone(x, y, h + math.radians(yaw), math.radians(fov), .35, 6)
            for yaw in yaws]
    return pose, cfg, body, cams, blockers, now


def allocation_probe(module, seed, layout):
    """Untimed, warm kernel caches. Peak excludes grid creation/observation."""
    class Probe(module.VisibilityMap):
        builds = 0

        def _possible_robot_mask_uncached(self, *args):
            self.builds += 1
            return super()._possible_robot_mask_uncached(*args)

    pose, cfg, body, cameras, blockers, now = fixture(random.Random(seed), layout)
    x, y, heading = pose
    grid = Probe(16, 8, cfg)
    grid.observe(cameras, 1., blockers)
    tracemalloc.start()
    try:
        for a in ANGLES:
            grid.speed_cap(x, y, 3 * math.cos(a), 3 * math.sin(a),
                           body[0], body[1], heading, now, body[2])
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    masks = grid._masks.values() if hasattr(grid, "_masks") else [grid._mask_memo[1]]
    return dict(queries=len(ANGLES), builds=grid.builds, hits=len(ANGLES) - grid.builds,
                retained_masks=len(masks), mask_bytes=sum(m.nbytes for m, _, _ in masks),
                retained_traced_bytes=retained, peak_traced_bytes=peak)


def stats(times):
    return dict(zip(("p50", "p95", "p99", "max"), np.percentile(times, [50, 95, 99, 100])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--stress", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7447)
    args = parser.parse_args()
    if args.samples <= 0 or args.stress < 0:
        parser.error("positive samples and nonnegative stress count required")
    engines = {"original": original("tactical"), "current": tactical}
    arms = {"original": original("visibility"), "current": visibility}
    report = dict(baseline_visibility=BASE, python=platform.python_version(),
                  numpy=np.__version__, **vars(args), milliseconds={}, caps=0, decisions=0)
    for layout in ("fixed", "varied", "stress"):
        for mode in (("batch",) if layout == "stress" else ("single", "batch", "tactical")):
            rng = random.Random(args.seed)
            times = {arm: [] for arm in arms}
            stress = layout == "stress"
            for i in range(0 if stress else -2, args.stress if stress else args.samples):
                pose, *scene = fixture(rng, layout)
                outputs = {}
                for arm in list(arms)[::(-1 if i % 2 else 1)]:
                    ms, outputs[arm] = sample(arms[arm], pose, mode, *scene, engine=engines[arm])
                    if i >= 0:
                        times[arm].append(ms)
                if outputs["original"] != outputs["current"]:
                    raise AssertionError((layout, mode, i, pose, scene, outputs))
                if i >= 0:
                    report["decisions" if mode == "tactical" else "caps"] += (
                        24 if mode == "batch" else 1)
            if not stress:
                report["milliseconds"][layout + "_" + mode] = {
                    arm: stats(values) for arm, values in times.items()}
    report["allocation_probe"] = {
        layout: {name: allocation_probe(module, args.seed, layout)
                 for name, module in arms.items()} for layout in ("fixed", "varied")}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
