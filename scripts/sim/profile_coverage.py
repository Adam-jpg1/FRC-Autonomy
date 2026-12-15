"""Offline cost sensitivity on recorded perception evidence, without physics feedback."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from frc_perception.config import load_config
from frc_perception.coverage_planner import propose
from frc_perception.field_geometry import bounds_only
from frc_perception.navgrid import load_navgrid
from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.types import Pose2d
from summarize import distribution


def profile(folder):
    cfg = load_config("frc_7447").navigation
    field = bounds_only(16.541, 8.069)
    field.navgrid = load_navgrid(cfg.navgrid_path)
    nav = PlanningNavigator(cfg, field)
    policy = nav.corridors
    outcomes = {k: [] for k in (2.5, 3.5, 4.5)}
    for path in sorted((folder / "decisions").glob("*.jsonl")):
        for i, line in enumerate(path.open()):
            if i % 6:
                continue
            record = json.loads(line)
            points = record.get("navigation", {}).get("collection", {}).get("density")
            pos = record.get("pose", {})
            if not points or not pos.get("valid"):
                continue
            pose = Pose2d(pos["x"], pos["y"], pos["theta"])
            for horizon, values in outcomes.items():
                cfg.collection.sequence_s = horizon
                policy.trace = {}
                start = time.perf_counter()
                choices = propose(
                    policy, nav, pose, [], record["t"], (0.0, 0.0), points, None, start
                )
                values.append(
                    (
                        (time.perf_counter() - start) * 1e3,
                        len(choices[0].sweep["future"]) + 1 if choices else 0,
                        policy.trace.get("budget_hit", False),
                    )
                )
    return {
        h: dict(
            samples=len(values),
            ms=distribution([t for t, n, b in values]),
            multipass=sum(n > 1 for t, n, b in values),
            three_pass=sum(n == 3 for t, n, b in values),
            budget_hits=sum(b for t, n, b in values),
        )
        for h, values in outcomes.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(profile(p.parse_args().folder), indent=2))
