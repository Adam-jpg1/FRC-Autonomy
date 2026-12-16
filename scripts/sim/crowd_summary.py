#!/usr/bin/env python3
"""Paired crowded-field summary across bench folders (simulation only).

Usage: python scripts/sim/crowd_summary.py LABEL=BENCH_DIR [LABEL=BENCH_DIR ...] [--json OUT]

Per arm (label/arm-variant): trials, timing-qualified trials, fuel
collected (median and total), physical contacts (evaluation-only truth from
the physics log), trials with contact, contacts we initiated, worst overlap,
worst relative speed at contact, roboRIO collision vetoes, and the paired
per-seed difference in fuel against the first arm.
"""

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contact_metrics import trial_contacts  # noqa: E402


def load(label, root):
    arms = {}
    for line in (root / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        m = r.get("metrics") or {}
        seed = r["argv"][r["argv"].index("--seed") + 1]
        arm = f"{label}/{r['arm']}" + (f"-{r['variant']}" if r.get("variant") else "")
        out = Path(r["argv"][r["argv"].index("--out") + 1])
        row = {"seed": seed, "ok": bool(m), "qualified": bool((m.get("clock") or {}).get("qualified")),
               "collected": m.get("collected"), "vetoes": m.get("vetoes")}
        try:
            c = trial_contacts(json.loads((out / "trial.json").read_text())["rows"])
            row.update(contacts=c["contacts"], initiated=c["initiated_by_us"],
                       clearance=c["min_clearance_m"], rel=c["rel_speed_mps"])
        except (OSError, ValueError, KeyError):
            row.update(contacts=None, initiated=None, clearance=None, rel=None)
        arms.setdefault(arm, {})[seed] = row
    return arms


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    if out_json in args:
        args.remove(out_json)
    arms = {}
    for spec in args:
        label, _, path = spec.partition("=")
        arms.update(load(label, Path(path)))
    first = next(iter(arms)) if arms else None
    print("| arm | trials | qualified | fuel median | fuel total | contacts | trials w/ contact | "
          "initiated by us | worst overlap m | worst rel speed m/s | vetoes | paired fuel vs " + str(first) + " |")
    print("|---" * 12 + "|")
    for arm, runs in arms.items():
        rs = [r for r in runs.values() if r["ok"] and r["qualified"]]
        fuel = [r["collected"] or 0 for r in rs]
        cont = [r for r in rs if r["contacts"] is not None]
        clear = [r["clearance"] for r in cont if r["clearance"] is not None]
        rel = [r["rel"] for r in cont if r["rel"] is not None]
        paired = []
        for seed, r in runs.items():
            base = arms[first].get(seed)
            if base and r["ok"] and r["qualified"] and base["ok"] and base["qualified"]:
                paired.append((r["collected"] or 0) - (base["collected"] or 0))
        print("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            arm, len(runs), len(rs), statistics.median(fuel) if fuel else None, sum(fuel),
            sum(r["contacts"] for r in cont), sum(1 for r in cont if r["contacts"]),
            sum(r["initiated"] for r in cont), round(min(clear), 3) if clear else None,
            round(max(rel), 2) if rel else None, sum(r["vetoes"] or 0 for r in rs),
            f"median {statistics.median(paired):+g}, {sum(1 for p in paired if p > 0)}+/{sum(1 for p in paired if p < 0)}- (n={len(paired)})" if paired else "-"))
    if out_json:
        Path(out_json).write_text(json.dumps(arms, indent=1))


if __name__ == "__main__":
    main()
