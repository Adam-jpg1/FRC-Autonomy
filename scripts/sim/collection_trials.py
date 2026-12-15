"""Sequential collection trials. Each arm records failures, clock qualification and seed."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from benchmark import CASES, RUN
from trial_clock import qualify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("team", "original", "sweeps", "out"):
        p.add_argument("--" + arg, required=True, type=Path)
    modes = {
        "original": ["--density"],
        "sweeps": ["--sweeps"],
        "corridors": ["--trajectory"],
        "retry": ["--trajectory", "--continuity"],
        "coverage": ["--coverage"],
        "stable": ["--coverage", "--stable"],
        "swerve": ["--coverage", "--swerve"],
        "refined": ["--coverage", "--swerve", "--refine"],
        "forward": ["--coverage", "--stable", "--refine"],
        "dual": ["--coverage", "--swerve", "--refine", "--rear"],
        "rear": ["--coverage", "--swerve", "--rear"],
    }
    p.add_argument(
        "--arms", nargs="+", choices=modes, default=["original", "sweeps", "coverage"]
    )
    p.add_argument("--cases", nargs="+", required=True, choices=CASES)
    p.add_argument("--seeds", nargs="+", type=int, default=[71])
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--camera-seed", type=int, default=0)
    p.add_argument("--sensor", default="normal")
    p.add_argument("--station", default="Blue1")
    p.add_argument("--settle", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    failed = False
    with (a.out / "results.jsonl").open("x", buffering=1) as log:
        for seed in a.seeds:
            for i, case in enumerate(a.cases):
                shift = i % len(a.arms)
                for arm in a.arms[shift:] + a.arms[:shift]:
                    folder = a.out / f"{case}-{seed}" / arm
                    repo = {"original": a.original, "sweeps": a.sweeps}.get(
                        arm, RUN.parents[1]
                    )
                    fixture = CASES[case]
                    if case in ("wall_line", "wall_group"):
                        fixture = [case, "--start", "6", ".7", "0"]
                    cmd = [
                        sys.executable,
                        str(RUN),
                        "--team-repo",
                        str(a.team.resolve()),
                        "--jetson-repo",
                        str(repo.resolve()),
                        "--nt",
                        "bridge" if case in ("drop", "stall") else "direct",
                        *(["--settle"] if a.settle else []),
                        "--limited-jit",
                        "--physics-duration",
                        "--seconds",
                        str(a.seconds),
                        "--seed",
                        str(seed),
                        "--camera-seed",
                        str(a.camera_seed),
                        "--sensor",
                        a.sensor,
                        "--station",
                        a.station,
                        "--out",
                        str(folder),
                        "--fixture",
                        *fixture,
                        *modes[arm],
                    ]
                    status = subprocess.run(cmd, check=False).returncode
                    record = dict(
                        case=case,
                        arm=arm,
                        seed=seed,
                        camera_seed=a.camera_seed,
                        status=status,
                    )
                    if (folder / "trial.json").exists():
                        t = json.loads((folder / "trial.json").read_text())
                        record.update(
                            collected=t["metrics"].get("collected"),
                            clock=qualify(t["rows"]),
                        )
                    record["eligible"] = status == 0 and record.get("clock", {}).get(
                        "qualified", False
                    )
                    failed |= not record["eligible"]
                    print(json.dumps(record), file=log)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
