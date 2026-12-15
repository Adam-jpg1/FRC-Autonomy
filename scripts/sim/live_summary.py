"""Paired live-collection summary for execution_bench results.jsonl files.

For each (case, arm): attempts, eligible (exit 0 and clock-qualified),
median pieces collected, median time of the last pickup, median
publication-to-request latency p95, median command starts, and paired
differences against a reference arm on the same seed with bootstrap 95%
intervals. Ineligible attempts are counted, never dropped silently.

Usage: live_summary.py RESULTS.jsonl [...] [--reference endpoint] [--markdown]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict

ARMS = ("endpoint", "rolling", "motion")


def metric(r, name):
    m = r.get("metrics") or {}
    if name == "collected":
        return m.get("collected")
    if name == "last_pickup_s":
        return m.get("last_pickup_s")
    if name == "rate":
        c, t = m.get("collected"), m.get("last_pickup_s")
        return c / t if c and t else None
    if name == "pub_req_p95":
        return ((m.get("stats") or {}).get("publish_request_ms") or {}).get("95")
    if name == "gap_p99":
        return ((m.get("stats") or {}).get("request_interval_ms") or {}).get("99")
    if name == "starts":
        return m.get("starts")
    if name == "vetoes":
        return m.get("vetoes")
    return None


COLUMNS = [("collected", "pieces"), ("last_pickup_s", "last pickup (s)"), ("rate", "pieces/s"),
           ("starts", "child starts"), ("vetoes", "veto samples"), ("pub_req_p95", "pub→req p95 (ms)"),
           ("gap_p99", "request gap p99 (ms)")]


def ci(diffs, rng, n=2000):
    if len(diffs) < 3:
        return None
    meds = sorted(statistics.median(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return meds[int(.025 * n)], meds[int(.975 * n) - 1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="+")
    p.add_argument("--reference", default="endpoint")
    p.add_argument("--markdown", action="store_true")
    a = p.parse_args()
    rows = [json.loads(line) for f in a.results for line in open(f)]
    by = defaultdict(list)
    for r in rows:
        by[(r["case"], r["arm"])].append(r)
    rng = random.Random(7447)
    out = []
    for case in sorted({r["case"] for r in rows}):
        for arm in [x for x in ARMS if (case, x) in by]:
            trials = by[(case, arm)]
            ok = [r for r in trials if r.get("eligible")]
            e = dict(case=case, arm=arm, attempts=len(trials), eligible=len(ok))
            for key, label in COLUMNS:
                vals = [v for v in (metric(r, key) for r in ok) if v is not None]
                e[label] = statistics.median(vals) if vals else None
            if arm != a.reference:
                ref = {r["repeat"]: r for r in by[(case, a.reference)] if r.get("eligible")}
                for key in ("collected", "rate"):
                    d = [metric(r, key) - metric(ref[r["repeat"]], key) for r in ok
                         if r["repeat"] in ref and metric(r, key) is not None
                         and metric(ref[r["repeat"]], key) is not None]
                    e[f"Δ{key}"] = (statistics.median(d) if d else None, ci(d, rng), len(d))
            out.append(e)
    if not a.markdown:
        for e in out:
            print(json.dumps(e))
        return
    labels = [label for _, label in COLUMNS]
    print("| case | arm | eligible/attempts | " + " | ".join(labels)
          + f" | Δpieces vs {a.reference} | Δpieces/s vs {a.reference} |")
    print("|" + "---|" * (len(labels) + 5))

    def f(v):
        return "–" if v is None else (f"{v:.0f}" if abs(v) >= 100 else f"{v:.2f}")

    def d(t):
        if not t or t[0] is None:
            return ""
        med, interval, n = t
        return f"{med:+.2f}" + (f" [{interval[0]:+.2f}, {interval[1]:+.2f}]" if interval else "") + f" n={n}"

    for e in out:
        print(f"| {e['case']} | {e['arm']} | {e['eligible']}/{e['attempts']} | "
              + " | ".join(f(e[x]) for x in labels)
              + f" | {d(e.get('Δcollected'))} | {d(e.get('Δrate'))} |")


if __name__ == "__main__":
    main()
