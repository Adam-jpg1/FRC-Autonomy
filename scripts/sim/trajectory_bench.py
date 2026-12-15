"""Paired, order-randomized execution benchmark on the trajectory fixtures.

Every repetition runs each (case, arm) once in a freshly shuffled order
through the real Java/MapleSim closed loop (run_full_sim.py --motion
traj:<case>). Every attempt is recorded in results.jsonl, including failed
launches and clock-unqualified trials; nothing is dropped.

Usage:
  trajectory_bench.py --team-repo ../2026-rebuilt --out DIR [--reps 10]
                      [--arms endpoint rolling motion] [--cases ...] [--seed 1]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import trajectory_fixtures  # noqa: E402
from trajectory_report import score  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--team-repo", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--arms", nargs="+", default=["endpoint", "rolling", "motion"])
    p.add_argument("--cases", nargs="+", default=list(trajectory_fixtures.CASES))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--nt", default="direct")
    p.add_argument("--python", default=sys.executable)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    results = (a.out / "results.jsonl").open("a")
    for rep in range(a.reps):
        order = [(c, arm) for c in a.cases for arm in a.arms]
        rng.shuffle(order)
        for case, arm in order:
            run = a.out / f"{case}_{arm}_r{rep}"
            if run.exists():
                continue
            started = time.monotonic()
            proc = subprocess.run(
                [a.python, str(HERE.parent / "run_full_sim.py"), "--team-repo", a.team_repo,
                 "--limited-jit", "--nt", a.nt, "--execution", arm, "--motion", "traj:" + case,
                 "--sync-reset", "--fixture", "empty", "--out", str(run)],
                cwd=HERE.parent.parent, capture_output=True, text=True, timeout=600)
            record = dict(rep=rep, case=case, arm=arm, run=run.name, exit=proc.returncode,
                          wall_s=time.monotonic() - started)
            if proc.returncode != 0:
                record["error"] = (proc.stderr or proc.stdout)[-600:]
            else:
                try:
                    record.update(score(run))
                except Exception as exc:  # recorded, never dropped
                    record["error"] = f"score: {exc!r}"
            results.write(json.dumps(record) + "\n")
            results.flush()
            print(rep, case, arm, record["exit"], record.get("position_err_m", {}).get("p50"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
