"""Sequential matched trials. Always keep failing runs. See docs/PHASE3.md."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from fixtures import FUEL

RUN = Path(__file__).resolve().parents[1] / "run_full_sim.py"
CROWD = [
    dict(role="partner", behavior="loop", start=[3, 2, 0], waypoints=[[3, 2], [8, 2]]),
    dict(role="partner", behavior="chaser", start=[4, 6, 0]),
    dict(role="opponent", behavior="defender", start=[9, 4, 3]),
    dict(
        role="opponent", behavior="loop", start=[10, 1, 3], waypoints=[[10, 7], [10, 1]]
    ),
    dict(role="opponent", behavior="chaser", start=[13, 6, 3]),
]
CROSS = dict(
    role="opponent", behavior="loop", start=[7.4, 1, 0], waypoints=[[7.4, 1], [7.4, 7]]
)


def actors(items):
    return ["--actors", json.dumps(items)]


CASES = {name: [name] for name in ["single", "empty", *FUEL]}
CASES.update(
    {
        "standard": ["standard"],
        "distraction": ["distraction","--start","6",".90","0"],
        "recovery": ["recovery","--start","6","3.8","3.14159"],
        "rear_open": ["ahead", "--start", "10.1", "3.8", "0"],
        "side_exit": ["staggered", *actors([dict(role="opponent",behavior="parked",start=[8.7,3.8,0])])],
        "corner": ["corner", "--start", "2", "1", "-2.7"],
        "wall": ["wall", "--start", "6", ".7", "0"],
        "crowd": ["standard", *actors(CROWD)],
        "defender": ["line", *actors(CROWD[2:3])],
        "multi": ["standard", *actors(CROWD[2:])],
        "partner": ["line", *actors(CROWD[:1])],
        "cross": ["line", *actors([CROSS])],
        "repeat": ["dense", *actors([CROSS, CROWD[3]])],
        "parked": [
            "single",
            "--blocked",
            *actors([dict(role="opponent", behavior="parked", start=[7.3, 3.8, 0])]),
        ],
        # Phase 3 visibility scenarios (scripted actors; the planner only
        # sees what the simulated camera detects).
        # Starts facing away from the fuel; a robot crosses the blind side.
        "blind_cross": ["line", "--start", "6", "3.8", "3.14159", *actors([dict(
            role="opponent", behavior="loop", start=[7.2, 6.5, 0], waypoints=[[7.2, 6.5], [7.2, 1.0]],
            speed=1.5)])],
        # Facing +y with a parked robot on the fuel side: lateral travel past it.
        "strafe_parked": ["line", "--start", "6", "3.0", "1.5708", *actors([dict(
            role="opponent", behavior="parked", start=[7.0, 4.4, 0])])],
        # A robot starts behind us, outside the camera's view, and chases fuel.
        "behind_entry": ["line", *actors([dict(role="opponent", behavior="chaser",
                                               start=[3.8, 3.8, 0], speed=2.0)])],
        # Two robots crossing the fuel line in opposite directions.
        "multi_cross": ["line", *actors([CROSS, dict(
            role="opponent", behavior="loop", start=[8.6, 7, 3.14159], waypoints=[[8.6, 7], [8.6, 1]])])],
        # Fuel beyond a 1.7 m gap between two parked robots (0.84 m rover).
        "narrow": ["line", *actors([dict(role="opponent", behavior="parked", start=[7.0, 2.95, 0]),
                                    dict(role="opponent", behavior="parked", start=[7.0, 4.65, 0])])],
        # Repeated collection in a crowded dense pile.
        "crowd_dense": ["dense", *actors(CROWD)],
        "red": ["standard", "--station", "Red1", "--start", "10.54", "4.27", "3.14159"],
        "reset": ["line", "--reset-moving"],
        "override": ["single", "--manual"],
        "sweep_release": ["line", "--manual"],
        "held_release": ["line", "--manual", "--stick-held"],
        "freeze": ["line", "--freeze-at", ".4"],
        "drop": ["line", "--kill-bridge"],
        "stall": ["line", "--stall-bridge"],
        "dark": ["single", "--blackout"],
        "disabled": ["single", "--no-assist"],
        "miss": ["line", "--no-intake"],
        "direct": ["line", "--nt", "direct"],
        **{
            name: ["line", "--sensor", name]
            for name in ["noise", "false-positive", "delay", "drops"]
        },
    }
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--team-repo", type=Path, required=True)
    p.add_argument("--perception-python", required=True)
    p.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--limited-jit", action="store_true")
    p.add_argument("--settle", action="store_true")
    p.add_argument(
        "--direct",
        action="store_true",
        help="use the bridge interpreter and NT directly",
    )
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.direct and any(name in args.cases for name in ("drop", "stall")):
        p.error("bridge fault scenarios require the bridge")
    args.out.mkdir(parents=True, exist_ok=False)
    failures = []
    for seed in args.seeds:
        for name in args.cases:
            pair = args.out / f"{name}-{seed}"
            for mode in ["pass", "base"] if args.reverse else ["base", "pass"]:
                if shutil.disk_usage(args.out).free < 55 * 2**20:
                    raise SystemExit("Insufficient space for another trial")
                folder = pair / mode
                cmd = [
                    sys.executable,
                    str(RUN),
                    "--team-repo",
                    str(args.team_repo),
                    "--perception-python",
                    args.perception_python,
                    "--seconds",
                    str(args.seconds),
                    "--seed",
                    str(seed),
                    "--camera-seed",
                    str(seed),
                    "--fixture",
                    *CASES[name],
                    "--out",
                    str(folder),
                ]
                if args.direct:
                    cmd.extend(["--nt", "direct"])
                if args.limited_jit:
                    cmd.append("--limited-jit")
                if args.settle:
                    cmd.append("--settle")
                if mode == "base":
                    cmd.append("--density")
                if mode == "pass":
                    cmd.append("--sweeps")
                    if (pair / "base" / "replay.html").exists():
                        cmd.extend(["--compare", str(pair / "base")])
                result = subprocess.run(cmd, check=False)
                print(folder, result.returncode, flush=True)
                if result.returncode:
                    failures.append(str(folder))
            if args.reverse and all(
                (pair / x / "replay.html").exists() for x in ("pass", "base")
            ):
                from replay import compare

                compare(pair / "base", pair / "pass")
    if failures:
        raise SystemExit("Failed trials: " + ", ".join(failures))


if __name__ == "__main__":
    main()
