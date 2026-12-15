"""Sequential matched trials on existing checkouts, with live NT and safety clocks."""

import argparse
import subprocess
import sys
from pathlib import Path

from benchmark import CASES, RUN
from trial_clock import qualify
import json

p = argparse.ArgumentParser(description=__doc__)
for name in ("original", "sweeps", "team-repo", "out"):
    p.add_argument("--" + name, type=Path, required=True)
p.add_argument(
    "--cases",
    nargs="+",
    choices=CASES,
    default=["empty", "line", "dense", "wide", "competing", "wall", "crowd"],
)
p.add_argument(
    "--trajectory",
    action="store_true",
    help="compare rolling corridor policy in third arm",
)
p.add_argument("--sample-20ms", action="store_true")
p.add_argument("--seed", type=int)
p.add_argument("--seconds", type=float, default=8.0)
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
failed = False
with (args.out / "results.jsonl").open("x", buffering=1) as stream:
    for index, name in enumerate(args.cases):
        seed = (
            args.seed
            if args.seed is not None
            else {"wall": 31, "competing": 97}.get(name, 71)
        )
        arms = [
            ("original", args.original, ["--density"]),
            ("sweeps", args.sweeps, ["--sweeps"]),
            ("trajectory", RUN.parents[1], ["--trajectory"])
            if args.trajectory
            else ("adaptive", RUN.parents[1], ["--adaptive"]),
        ]
        for arm, repo, flags in arms[index % 3 :] + arms[: index % 3]:
            folder = args.out / name / arm
            cmd = [
                sys.executable,
                str(RUN),
                "--team-repo",
                str(args.team_repo.resolve()),
                "--jetson-repo",
                str(repo.resolve()),
                "--nt",
                "direct",
                "--limited-jit",
                "--physics-duration",
                *(["--sample-20ms"] if args.sample_20ms else []),
                "--seconds",
                str(args.seconds),
                "--seed",
                str(seed),
                "--camera-seed",
                "0",
                "--out",
                str(folder),
                "--fixture",
                *CASES[name],
                *flags,
            ]
            status = subprocess.run(cmd, check=False).returncode
            record = dict(case=name, policy=arm, seed=seed, camera_seed=0, exit=status)
            if (folder / "trial.json").exists():
                trial = json.loads((folder / "trial.json").read_text())
                record.update(
                    collected=trial["metrics"].get("collected"),
                    clock=qualify(trial["rows"]),
                )
            record["eligible"] = status == 0 and record.get("clock", {}).get(
                "qualified", False
            )
            failed |= not record["eligible"]
            print(json.dumps(record), file=stream)
if failed:
    raise SystemExit(
        "Trials failed or were outside clock tolerances. See results.jsonl."
    )
