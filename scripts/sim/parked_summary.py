#!/usr/bin/env python3
"""Summarise a parked-robot (or any blocked) bench folder: contact and progress.

Usage: python scripts/sim/parked_summary.py BENCH_DIR [--markdown]

Per arm/variant: trials, physical contacts (evaluation-only truth),
contact trials, worst overlap, minimum clearance, closest approach distance
moved, fuel collected.  Reads trial.json + metrics.json of each run folder.
"""

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contact_metrics import trial_contacts  # noqa: E402


def collect(root: Path):
    out = {}
    for trial in sorted(root.glob("live-*/*/trial.json")):
        folder = trial.parent
        try:
            rows = json.loads(trial.read_text())["rows"]
            metrics = json.loads((folder / "metrics.json").read_text())
        except (OSError, ValueError, KeyError):
            continue
        c = trial_contacts(rows)
        out.setdefault(folder.name, []).append({
            "seed": folder.parent.name.rsplit("-", 1)[-1], "contacts": c["contacts"],
            "min_clearance_m": c["min_clearance_m"], "initiated_by_us": c["initiated_by_us"],
            "rel_speed_mps": c["rel_speed_mps"], "moved_m": metrics.get("max_displacement_m"),
            "collected": metrics.get("collected"), "passed": metrics.get("passed"),
        })
    return out


def main():
    root = Path(sys.argv[1])
    data = collect(root)
    print("| arm | trials | trials with contact | contacts we initiated | min clearance p50 | "
          "worst clearance | moved p50 (m) | collected |")
    print("|---|---|---|---|---|---|---|---|")
    for arm, runs in sorted(data.items()):
        clear = [r["min_clearance_m"] for r in runs if r["min_clearance_m"] is not None]
        moved = [r["moved_m"] for r in runs if r["moved_m"] is not None]
        print("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            arm, len(runs), sum(1 for r in runs if r["contacts"]),
            sum(r["initiated_by_us"] for r in runs),
            round(statistics.median(clear), 3) if clear else None,
            round(min(clear), 3) if clear else None,
            round(statistics.median(moved), 2) if moved else None,
            sum(r["collected"] or 0 for r in runs)))
    (root / "parked_summary.json").write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
