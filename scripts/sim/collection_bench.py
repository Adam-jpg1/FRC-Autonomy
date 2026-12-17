#!/usr/bin/env python3
"""Phase 3 closed-loop collection benchmark: resumable, one simulation at a time.

Every trial is the team's Java robot code + MapleSim physics + the Jetson
pipeline (run_full_sim.py), motion-reference execution.  Pickups are the
physical intake counter.  Simulator truth scores the trial afterwards and is
never an autonomy input.

    python scripts/sim/collection_bench.py --team ../team-p2 --out out/p3 \\
        --cases line dense wide crowd --policies coverage corridors \\
        --seeds 101 102 103 --seconds 20

Re-running the same command resumes: trials already ``completed`` (exit 0 and
timing-qualified) are skipped; ``failed`` and ``unqualified`` trials are kept
in the manifest and re-run only with ``--retry``.  The manifest
(``manifest.json``) lists every planned trial and its status; per-trial
metrics go to ``results.jsonl`` (append-only; the newest row per trial wins).

Policies select an existing collection policy (run_full_sim flags):
  coverage   --coverage            (Phase 1/2 default: coverage + corridors + sweeps)
  corridors  --trajectory          (Phase 3A.2 corridors + sweeps)
  sweeps     --sweeps              (bounded rolling passes)
  adaptive   (no flag)             (adaptive pockets)
  density    --density             (legacy pocket ranking)
  refine     --coverage --refine
  swerve     --coverage --swerve
Extra environment per policy variant: ``--variant LABEL:KEY=VAL,...``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmark_storage as storage
from benchmark import CASES, RUN  # noqa: E402

POLICIES = {
    "coverage": ["--coverage"],
    "corridors": ["--trajectory"],
    "sweeps": ["--sweeps"],
    "adaptive": [],
    "density": ["--density"],
    "refine": ["--coverage", "--refine"],
    "swerve": ["--coverage", "--swerve"],
}

STATUSES = ("pending", "completed", "failed", "unqualified")

#: Named case lists.  "uncrowded": collection geometry only.  "traffic":
#: other robots (crossing, crossing + repeat pass, parked beside the exit,
#: five-robot crowd).
SUITES = {
    "uncrowded": ["single", "line", "dense", "wide", "irregular", "concentrations",
                  "competing", "wall_group", "corner", "depleted", "isolated"],
    "traffic": ["cross", "repeat", "side_exit", "crowd"],
}

#: Seeds used while developing ("tuning") and seeds kept for the final,
#: untouched evaluation ("heldout").  Never tune on held-out seeds.
SEEDS = {
    "tuning": [101, 102, 103, 104, 105, 106],
    "heldout": [201, 202, 203, 204, 205, 206, 207, 208],
}


def trial_key(case: str, policy: str, variant: str, seed: int) -> str:
    return f"{case}/{policy}{'-' + variant if variant else ''}/{seed}"


def plan(cases, policies, variants, seeds, order_seed=7447):
    """Planned trials in a reproducible randomized order within each seed."""
    rng = random.Random(order_seed)
    out = []
    for seed in seeds:
        block = [(c, p, v) for c in cases for p in policies for v in (variants or [""])]
        rng.shuffle(block)
        out += [dict(key=trial_key(c, p, v.partition(":")[0], seed), case=c, policy=p,
                     variant=v, seed=seed, status="pending") for c, p, v in block]
    return out


def load_manifest(path: Path, planned):
    """Merge a planned list with an existing manifest (statuses are kept)."""
    old = {}
    if path.exists():
        old = {t["key"]: t for t in json.loads(path.read_text())["trials"]}
    merged = []
    for t in planned:
        prev = old.get(t["key"])
        merged.append(dict(t, **{k: prev[k] for k in ("status", "attempts", "error") if prev and k in prev}))
    return merged


def save_manifest(path: Path, trials, meta):
    counts = {s: sum(1 for t in trials if t["status"] == s) for s in STATUSES}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(meta, counts=counts, trials=trials), indent=1))
    tmp.replace(path)
    return counts


def todo(trials, retry: bool):
    want = ("pending", "failed", "unqualified") if retry else ("pending",)
    return [t for t in trials if t["status"] in want]


def command(args, t, out: Path):
    cmd = [sys.executable, str(RUN), "--team-repo", str(args.team.resolve()), "--execution", "motion",
           "--out", str(out.resolve()), "--limited-jit", "--trace-execution", "--nt", "direct",
           "--fixture", *CASES[t["case"]], *POLICIES[t["policy"]], "--sample-20ms", "--settle",
           "--physics-duration", "--seed", str(t["seed"]), "--seconds", str(args.seconds)]
    return cmd + list(args.extra)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--team", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", nargs="+", choices=sorted(CASES))
    p.add_argument("--suite", choices=sorted(SUITES), help="named case list (adds to --cases)")
    p.add_argument("--policies", nargs="+", default=["coverage"], choices=sorted(POLICIES))
    p.add_argument("--variant", action="append", default=[])
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--seed-set", choices=sorted(SEEDS), help="named seed list (adds to --seeds)")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--retry", action="store_true", help="re-run failed and unqualified trials")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--keep-replays", type=int, default=1,
                   help="full renderings per case/policy/variant/outcome, at least one")
    p.add_argument("--reserve-mib", type=int, default=512)
    p.add_argument("--log-mib", type=int, default=32, help="per-process launcher log budget")
    a = p.parse_args(argv)
    if min(a.keep_replays, a.reserve_mib, a.log_mib) < 1:
        p.error("storage settings must be positive")
    a.cases = list(dict.fromkeys((a.cases or []) + (SUITES[a.suite] if a.suite else [])))
    a.seeds = list(dict.fromkeys((a.seeds or []) + (SEEDS[a.seed_set] if a.seed_set else [])))
    if not a.cases or not a.seeds:
        p.error("give --cases/--suite and --seeds/--seed-set")
    return a


def source_digest(root, patterns):
    """Fingerprint actual inputs, including uncommitted work and applied team patches."""
    digest = hashlib.sha256()
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if path.is_file():
                digest.update(path.relative_to(root).as_posix().encode() + b"\0")
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def main(argv=None) -> int:
    a = parse(argv)
    a.team = a.team.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    mpath = a.out / "manifest.json"
    meta = dict(cases=a.cases, policies=a.policies, variants=a.variant, seeds=a.seeds,
                seconds=a.seconds, extra=a.extra, cwd=os.getcwd())
    meta.update(team_source=source_digest(a.team, ["src/main/**/*", "vendordeps/*.json", "*.gradle"]),
                autonomy_source=source_digest(Path(__file__).resolve().parents[2],
                    ["run.py", "frc_perception/**/*.py", "scripts/**/*.py", "nt_bridge/nt_bridge/*.py"]),
                simulation_env={k: hashlib.sha256(v.encode()).hexdigest() for k, v in os.environ.items()
                                if k.startswith("FRC_SIM_") or k == "FRC_CAMERA_SEED"})
    if mpath.exists():
        previous = json.loads(mpath.read_text())
        changed = [key for key in meta if previous.get(key) != meta[key]]
        if changed:
            raise ValueError(f"incompatible benchmark inputs {changed}, choose a new --out")
    trials = load_manifest(mpath, plan(a.cases, a.policies, a.variant, a.seeds))
    save_manifest(mpath, trials, meta)
    queue = todo(trials, a.retry)
    print(f"{len(queue)} trial(s) to run, {len(trials) - len(queue)} kept", flush=True)
    if a.dry_run:
        return 0
    from execution_report import read, report
    from collection_metrics import trial_metrics

    history = a.out / "results.jsonl"
    stats = {}
    if history.exists():
        with history.open() as stream:
            for line in stream:
                storage.record(stats, json.loads(line))
    with history.open("a", buffering=1) as log:
        for t in queue:
            storage.check_space(a.out, a.reserve_mib)
            storage.check_space(a.team, a.reserve_mib)
            label = t["variant"].partition(":")[0]
            spec = t["variant"].partition(":")[2]
            out = a.out / t["key"].replace("/", "__")
            if out.exists():  # a previous attempt: keep it, start a fresh folder
                out = out.with_name(out.name + f"__{int(time.time())}")
            env = dict(os.environ, **dict(kv.split("=", 1) for kv in spec.split(",") if kv))
            token = uuid.uuid4().hex
            env.update(FRC_BENCH_OWNER=token, FRC_BENCH_RESERVE=str(a.reserve_mib),
                       FRC_BENCH_LOG=str(a.log_mib))
            cmd = command(a, t, out)
            status = subprocess.run(cmd, check=False, env=env).returncode
            row = dict(key=t["key"], case=t["case"], policy=t["policy"], variant=label, seed=t["seed"],
                       status=status, out=str(out), argv=cmd)
            try:
                row["metrics"] = report(read(out / "trial.json"))
                row["collection"] = trial_metrics(out / "trial.json")
            except (ValueError, OSError, KeyError) as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            qualified = (row.get("metrics", {}).get("clock") or {}).get("qualified", False)
            t["attempts"] = t.get("attempts", 0) + 1
            t["status"] = ("completed" if status == 0 and qualified else
                           "unqualified" if status == 0 else "failed")
            t["error"] = row.get("error") or (row.get("metrics") or {}).get("error")
            group = storage.record(stats, row)
            row["representative"] = group["representatives"] < a.keep_replays
            if row["representative"]:
                group["representatives"] += 1
            log.write(json.dumps(row, allow_nan=False, default=str) + "\n")
            os.fsync(log.fileno())
            counts = save_manifest(mpath, trials, meta)
            tmp = a.out / "aggregate.json.tmp"
            tmp.write_text(json.dumps(stats, indent=2))
            tmp.replace(a.out / "aggregate.json")
            if (out / ".benchmark-owner").exists():
                storage.compact(out, token, row["representative"])
            print(f"{t['key']}: {t['status']} {counts}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
