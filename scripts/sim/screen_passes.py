"""Synthetic first-decision geometry screening, never a physics pickup count."""

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fixtures import FUEL

from frc_perception.config import load_config
from frc_perception.field_geometry import bounds_only
from frc_perception.goal_output import GoalOutputBuilder, GoalRequest
from frc_perception.navgrid import load_navgrid
from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.types import (
    LocalizationSource,
    ObjectRole,
    Pose2d,
    PoseEstimate,
    Track,
)


def screen(points, enabled):
    cfg = load_config("frc_7447")
    cfg.navigation.collection.enabled = enabled
    field = bounds_only(16.541, 8.069)
    field.navgrid = load_navgrid(str(ROOT / "tests/fixtures/7447-reviewed-grid.json"))
    nav = PlanningNavigator(cfg.navigation, field)
    tracks = [
        Track(i, "fuel", ObjectRole.GAME_PIECE, x, y, confidence=0.9, hit_count=3)
        for i, (x, y) in enumerate(points)
    ]
    pose = Pose2d(6, 3.8, 0)
    est = PoseEstimate(
        pose=pose,
        valid=True,
        source=LocalizationSource.EXTERNAL,
        quality=1.0,
        timestamp=0.0,
    )
    cmd = nav.plan(est, tracks, [], 0.0)
    if cmd.hard_stop or not nav.active or len(nav.active.path) < 2:
        return None
    # Allow up to 12 cm cross-track deviation for grid discretization.
    dx, dy = nav.active.path[-1][0] - pose.x, nav.active.path[-1][1] - pose.y
    if any(
        abs((x - pose.x) * dy - (y - pose.y) * dx) > 0.12 * math.hypot(dx, dy)
        for x, y in nav.active.path
    ):
        return None
    a = nav.active.target
    b = GoalOutputBuilder(
        cfg.jetson_outputs,
        (field.length_m, field.width_m),
        cfg.navigation.own_robot_radius_m,
        field.navgrid,
    )
    out = b.update(
        GoalRequest(
            True,
            pose,
            (a.x, a.y),
            nav.active.path[-2],
            "sweep" if a.sweep else "fuel_pocket",
            a.final_heading,
        ),
        0.0,
    )
    if not out.valid:
        return None
    # Idealized constant heading, straight translation. Do not infer pickup
    # success, drivetrain timing or collision risk from this geometry screen.
    c, s = math.cos(out.goal.theta), math.sin(out.goal.theta)
    dx, dy = out.goal.x - pose.x, out.goal.y - pose.y
    advance = dx * c + dy * s
    intake = cfg.navigation.collection
    if advance <= 0:
        return None
    hits = 0
    for x, y in points:
        u = ((x - pose.x) * c + (y - pose.y) * s - intake.front) / advance
        v = (y - pose.y - dy * u) * c - (x - pose.x - dx * u) * s
        hits += int(0 <= u <= 1 and abs(v) <= intake.opening / 2)
    return hits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=700)
    p.add_argument("--count", type=int, default=20)
    a = p.parse_args()
    report = {}
    for name in ("line", "small", "wide", "competing", "separated", "dense"):
        pairs = []
        for seed in range(a.seed, a.seed + a.count):
            rng = random.Random(seed)
            points = [
                (x + rng.uniform(-0.03, 0.03), y + rng.uniform(-0.03, 0.03))
                for x, y in FUEL[name]
            ]
            pairs.append([seed, screen(points, False), screen(points, True)])
        differences = [b - a for _, a, b in pairs if a is not None and b is not None]
        report[name] = dict(
            pairs=pairs,
            comparable=len(differences),
            mean_delta=statistics.mean(differences) if differences else None,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
