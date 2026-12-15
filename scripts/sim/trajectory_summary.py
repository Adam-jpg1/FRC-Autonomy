"""Aggregate trajectory_bench results.jsonl into a per-case, per-arm table.

Reports medians across repetitions of each per-trial metric, attempt and
qualification counts, and paired differences (same case and repetition)
of each arm against a reference arm with a bootstrap 95% interval of the
median paired difference. Every attempt counts toward ``attempts``; only
exit-0, clock-qualified trials enter the metric medians.

Usage: trajectory_summary.py results.jsonl [--reference endpoint] [--markdown]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict

METRICS = [
    ("position_err_m", "p50", "pos p50 (m)"),
    ("position_err_m", "p95", "pos p95 (m)"),
    ("cross_track_m", "p50", "cross p50 (m)"),
    ("along_track_m", "p50", "along p50 (m)"),
    ("heading_err_deg", "p50", "heading p50 (°)"),
    ("heading_err_deg", "p95", "heading p95 (°)"),
    ("speed_err_mps", "p50", "speed err p50 (m/s)"),
    ("final_err_m", None, "final (m)"),
    ("command_starts", None, "child starts"),
]


def value(record, key, q):
    v = record.get(key)
    if q is not None:
        v = (v or {}).get(q)
    return v


def qualified(r):
    return r.get("exit") == 0 and "error" not in r and (r.get("clock_quality") or {}).get("qualified")


def bootstrap_median(diffs, rng, n=2000):
    if len(diffs) < 3:
        return None
    meds = sorted(statistics.median(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return meds[int(.025 * n)], meds[int(.975 * n) - 1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results")
    p.add_argument("--reference", default="endpoint")
    p.add_argument("--markdown", action="store_true")
    a = p.parse_args()
    rows = [json.loads(line) for line in open(a.results)]
    rng = random.Random(7447)
    by = defaultdict(list)
    for r in rows:
        by[(r["case"], r["arm"])].append(r)
    cases = sorted({r["case"] for r in rows})
    arms = [arm for arm in ("endpoint", "rolling", "motion") if any(r["arm"] == arm for r in rows)]
    out = []
    for case in cases:
        for arm in arms:
            trials = by[(case, arm)]
            ok = [r for r in trials if qualified(r)]
            entry = dict(case=case, arm=arm, attempts=len(trials), qualified=len(ok))
            for key, q, label in METRICS:
                vals = [value(r, key, q) for r in ok if value(r, key, q) is not None]
                entry[label] = statistics.median(vals) if vals else None
            if arm != a.reference:
                ref = {r["rep"]: r for r in by[(case, a.reference)] if qualified(r)}
                diffs = [value(r, "position_err_m", "p50") - value(ref[r["rep"]], "position_err_m", "p50")
                         for r in ok if r["rep"] in ref]
                entry["paired_n"] = len(diffs)
                entry["paired_pos_p50_diff_m"] = statistics.median(diffs) if diffs else None
                entry["paired_ci95"] = bootstrap_median(diffs, rng)
            out.append(entry)
    if not a.markdown:
        for e in out:
            print(json.dumps(e))
        return
    labels = [label for _, _, label in METRICS]
    print("| case | arm | ok/attempts | " + " | ".join(labels) + f" | Δpos p50 vs {a.reference} [95% CI] |")
    print("|" + "---|" * (len(labels) + 4))
    fmt = lambda v: "–" if v is None else (f"{v:.0f}" if isinstance(v, (int,)) or abs(v) >= 100 else f"{v:.3f}")
    for e in out:
        ci = e.get("paired_ci95")
        delta = "" if "paired_n" not in e or e["paired_pos_p50_diff_m"] is None else (
            f"{e['paired_pos_p50_diff_m']:+.3f}" + (f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "") + f" (n={e['paired_n']})")
        print(f"| {e['case']} | {e['arm']} | {e['qualified']}/{e['attempts']} | "
              + " | ".join(fmt(e[label]) for label in labels) + f" | {delta} |")


if __name__ == "__main__":
    main()
