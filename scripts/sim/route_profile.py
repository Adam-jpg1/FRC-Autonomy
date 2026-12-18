"""Profile recorded navigation cycles without rendering or replaying decisions."""
import json
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from .execution_report import distribution
    from .replay import annotate
else:
    from execution_report import distribution
    from replay import annotate


def summarize(snapshots):
    cycles = [s for s in snapshots if "route_budget" in s["navigation"]]
    budgets = [s["navigation"]["route_budget"] for s in cycles]
    return dict(
        snapshots=len(snapshots), instrumented=len(cycles),
        missed=sum(s["navigation"]["deadline_missed"] for s in cycles),
        calls=sum(b["calls"] for b in budgets),
        grid_ms=distribution(b["grid_ms"] for b in budgets),
        deferred=Counter(p for b in budgets for p in b["deferred"]),
        timing={key: distribution(s["timing"][key] for s in cycles
                                  if s.get("timing", {}).get(key) is not None)
                for key in ("navigation_ms", "tracking_ms", "inference_ms")},
    )


if __name__ == "__main__":
    for path in map(Path, sys.argv[1:]):
        run, _, _ = annotate(path)
        print(json.dumps(dict(trial=str(path), **summarize(run["snapshots"])), allow_nan=False))
