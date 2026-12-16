#!/usr/bin/env python3
"""Pack an execution_bench output folder into one small, committable JSON.

Usage: python scripts/sim/archive_metrics.py BENCH_DIR OUT.json [--label TEXT] [--commit SHA]

Keeps, per trial: case, arm/variant, seed, status (completed / failed /
unqualified), metrics.json and the truth-based contact summary.  Replays,
decision logs and trial.json stay out (hundreds of MB); the archive records
where they were so they can be regenerated with the stored argv.

Simulation evaluation only -- never imported by the robot code.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contact_metrics import trial_contacts  # noqa: E402


def trial_status(rec, metrics):
    """Same rule as crowd_summary.py: the bench's clock check decides."""
    if rec.get("status", 1) != 0 or metrics is None:
        return "failed"
    clock = (rec.get("metrics") or {}).get("clock") or metrics.get("clock_quality") or {}
    return "completed" if clock.get("qualified") else "unqualified"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("bench_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--label", default="")
    p.add_argument("--commit", default="")
    a = p.parse_args(argv)
    trials = []
    for line in (a.bench_dir / "results.jsonl").read_text().splitlines():
        rec = json.loads(line)
        out = Path(rec["argv"][rec["argv"].index("--out") + 1])
        mpath, tpath = out / "metrics.json", out / "trial.json"
        metrics = json.loads(mpath.read_text()) if mpath.exists() else None
        contacts = None
        if tpath.exists():
            contacts = trial_contacts(json.loads(tpath.read_text()).get("rows", []))
        trials.append({
            "case": rec.get("case"), "arm": rec.get("arm"), "variant": rec.get("variant"),
            "env": rec.get("env"),
            "seed": rec["argv"][rec["argv"].index("--seed") + 1] if "--seed" in rec["argv"] else None,
            "repeat": rec.get("repeat"),
            "status": trial_status(rec, metrics), "exit_status": rec.get("status"),
            "dir": str(out), "argv": rec.get("argv"),
            "metrics": metrics, "bench_metrics": rec.get("metrics"), "contacts": contacts,
        })
    counts = {}
    for t in trials:
        counts[t["status"]] = counts.get(t["status"], 0) + 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"label": a.label, "commit": a.commit, "source": str(a.bench_dir),
                                 "manifest": counts, "trials": trials}, indent=1))
    print(a.out, counts)


if __name__ == "__main__":
    main()
