#!/usr/bin/env python3
"""Summarize collection_bench.py results: per case x policy, plus paired deltas.

    python scripts/sim/collection_bench_summary.py out/p3 [out/p3b ...] [--baseline coverage] [--json]

Only trials whose newest attempt is ``completed`` (exit 0, timing-qualified)
enter the medians; every other attempt is counted in the "attempts" column,
never dropped silently.  Paired deltas compare policies on the same case and
seed, with a bootstrap 95% interval on the median difference.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

KEYS = ("final", "at5s", "at10s", "at15s", "at30s", "t50_s", "t80_s", "t90_s", "t100_s",
        "fuel_per_s", "fuel_per_m", "idle_s", "path_m", "heading_reversals_per_s", "replans",
        "no_route_s", "hold_s", "contacts", "contacts_we_started", "min_clearance_m")


def load(dirs):
    rows = {}
    attempts = defaultdict(int)
    for d in dirs:
        for line in (Path(d) / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            label = r["policy"] + (f"-{r['variant']}" if r.get("variant") else "")
            k = (r["case"], label, r["seed"])
            attempts[(r["case"], label)] += 1
            rows[k] = r  # newest attempt wins
    return rows, attempts


def eligible(r):
    q = ((r.get("metrics") or {}).get("clock") or {}).get("qualified")
    return r["status"] == 0 and q and r.get("collection")


def _med(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.median(vals), 3) if vals else None


def _ci(diffs, n=2000, seed=0):
    if len(diffs) < 2:
        return None
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return round(meds[int(0.025 * n)], 3), round(meds[int(0.975 * n)], 3)


def summarize(dirs, baseline):
    rows, attempts = load(dirs)
    groups = defaultdict(dict)
    for (case, label, seed), r in rows.items():
        if eligible(r):
            groups[(case, label)][seed] = r["collection"]
    table = []
    for (case, label), by_seed in sorted(groups.items()):
        entry = dict(case=case, policy=label, n=len(by_seed), attempts=attempts[(case, label)])
        for k in KEYS:
            entry[k] = _med([m.get(k) for m in by_seed.values()])
        reached = sum(1 for m in by_seed.values() if m.get("t100_s") is not None)
        entry["t100_reached"] = f"{reached}/{len(by_seed)}"
        table.append(entry)
    paired = []
    for (case, label), by_seed in sorted(groups.items()):
        base = groups.get((case, baseline))
        if label == baseline or not base:
            continue
        seeds = sorted(set(base) & set(by_seed))
        for k in ("final", "idle_s", "contacts_we_started", "no_route_s"):
            diffs = [by_seed[s][k] - base[s][k] for s in seeds
                     if by_seed[s].get(k) is not None and base[s].get(k) is not None]
            if diffs:
                paired.append(dict(case=case, policy=label, metric=k, n=len(diffs),
                                   median=round(statistics.median(diffs), 3), ci95=_ci(diffs),
                                   better=sum(d > 0 for d in diffs) if k == "final" else sum(d < 0 for d in diffs),
                                   worse=sum(d < 0 for d in diffs) if k == "final" else sum(d > 0 for d in diffs)))
    return dict(table=table, paired=paired, baseline=baseline)


def markdown(rep):
    cols = ("case", "policy", "n", "attempts", "final", "at5s", "at10s", "t50_s", "t90_s", "t100_reached",
            "fuel_per_m", "idle_s", "no_route_s", "hold_s", "heading_reversals_per_s", "contacts_we_started",
            "min_clearance_m")
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for e in rep["table"]:
        out.append("| " + " | ".join("–" if e.get(c) is None else str(e.get(c)) for c in cols) + " |")
    if rep["paired"]:
        out += ["", f"Paired against {rep['baseline']} (same case and seed; 'better' = more fuel or less of the rest):", "",
                "| case | policy | metric | n | median Δ | 95% CI | better / worse |", "|---|---|---|---|---|---|---|"]
        for p in rep["paired"]:
            out.append(f"| {p['case']} | {p['policy']} | {p['metric']} | {p['n']} | {p['median']:+} | "
                       f"{p['ci95'] or '–'} | {p['better']} / {p['worse']} |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--baseline", default="coverage")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rep = summarize(a.dirs, a.baseline)
    print(json.dumps(rep, indent=1) if a.json else markdown(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
