"""Sequential, single-worker execution ablation. Always save failed attempts."""

import argparse
import os
import json
import random
import subprocess
import sys
from pathlib import Path

from benchmark import CASES as LIVE
from benchmark import RUN
from execution_report import read, report
from motion_fixture import CASES as MOTION


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--team", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--motion", nargs="+", choices=MOTION, default=[])
    p.add_argument("--live", nargs="+", choices=LIVE, default=[])
    p.add_argument("--seeds", nargs="+", type=int, default=[71])
    p.add_argument("--nt", choices=("direct", "bridge"), default="direct")
    p.add_argument("--seconds", type=float, default=8)
    p.add_argument("--order-seed", type=int, default=7447)
    p.add_argument("--variant", action="append", default=[],
                   help="LABEL[:KEY=VAL,...] extra environment for one arm variant; "
                        "each arm runs once per variant (default: one unlabelled variant)")
    p.add_argument("--extra", nargs="*", default=[],
                   help="extra run_full_sim.py arguments for every trial")
    p.add_argument("--video", action="store_true")
    p.add_argument("--arms", nargs="+", choices=("endpoint", "rolling", "motion"),
                   default=["endpoint", "rolling"])
    args = p.parse_args()
    if not args.motion and not args.live:
        p.error("select --live or --motion")
    if args.motion and args.nt != "direct":
        p.error("controlled source requires direct NT")
    rng = random.Random(args.order_seed)
    args.out.mkdir(parents=True, exist_ok=False)
    failures = 0
    with (args.out / "results.jsonl").open("x", buffering=1) as log:
        for seed in args.seeds:
            for kind, cases in (("motion", args.motion), ("live", args.live)):
                for case in cases:
                    pair = args.out / f"{kind}-{case}-{seed}"
                    arms = [(arm, v) for arm in args.arms for v in (args.variant or [""])]
                    rng.shuffle(arms)
                    for arm, variant in arms:
                        label, _, spec = variant.partition(":")
                        extra_env = dict(kv.split("=", 1) for kv in spec.split(",") if kv)
                        out = pair / (f"{arm}-{label}" if label else arm)
                        cmd = [
                            sys.executable,
                            str(RUN),
                            "--team-repo",
                            str(args.team.resolve()),
                            "--execution",
                            arm,
                            "--out",
                            str(out.resolve()),
                            "--limited-jit",
                            "--trace-execution",
                            "--nt",
                            args.nt,
                        ]
                        if kind == "motion":
                            cmd += [
                                "--motion",
                                case,
                                "--fixture",
                                "empty",
                                "--sync-reset",
                            ]
                        else:
                            cmd += [
                                "--fixture",
                                *LIVE[case],
                                "--coverage",
                                "--sample-20ms",
                                "--settle",
                                "--physics-duration",
                                "--seed",
                                str(seed),
                                "--seconds",
                                str(args.seconds),
                            ]
                        cmd += list(args.extra)
                        env = dict(os.environ, **extra_env)
                        status = subprocess.run(cmd, check=False, env=env).returncode
                        result = dict(
                            case=case,
                            kind=kind,
                            arm=arm,
                            variant=label,
                            env=extra_env,
                            repeat=seed,
                            status=status,
                            argv=cmd,
                        )
                        try:
                            result["metrics"] = report(read(out / "trial.json"))
                        except (ValueError, OSError, KeyError) as exc:
                            result["error"] = str(exc)
                        ok = status == 0 and (
                            result.get("metrics", {}).get("clock") or {}
                        ).get("qualified", False)
                        result["eligible"] = ok
                        failures += int(not ok)
                        log.write(json.dumps(result, allow_nan=False) + "\n")
                    if args.video and all(
                        (pair / a / "replay.html").exists() for a in ("endpoint", "rolling")
                    ):
                        from replay import compare

                        compare(pair / "endpoint", pair / "rolling", physics=True)
                        subprocess.run(
                            [
                                "node",
                                str(
                                    RUN.parents[1]
                                    / "tools/inspector/collection_video.js"
                                ),
                                str(pair / "rolling/comparison.html"),
                                str(pair / "pair.mp4"),
                                "field",
                            ],
                            check=True,
                        )
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
