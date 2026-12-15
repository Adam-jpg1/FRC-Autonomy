"""Collection-curve summary across seeds and all architecture pairs.

Reads execution_bench results.jsonl files, recomputes collection_curve for
every eligible trial (exit 0 and clock-qualified), and reports per case/arm:
median times to 50/80/90/100% of the available pieces (with how many trials
reached each), median pieces at 5/10/15/30 s, median marginal throughput per
5 s window, searching time, the 90%->100% tail, and seed-to-seed spread
(min, IQR, max) of the final count and completion time. Paired differences
on the same seed are given for every pair of arms with bootstrap 95%
intervals. Ineligible attempts are counted, never dropped silently.

Usage: collection_summary.py RESULTS.jsonl [...] [--json]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from collection_curve import CHECKPOINTS, FRACTIONS, curve  # noqa: E402

ARMS = ("endpoint", "rolling", "motion")


def _q(values, p):
    s = sorted(values)
    if not s:
        return None
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _med(values):
    v = [x for x in values if x is not None]
    return statistics.median(v) if v else None


def _ci(diffs, rng, n=2000):
    if len(diffs) < 3:
        return None
    meds = sorted(statistics.median(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return meds[int(.025 * n)], meds[int(.975 * n) - 1]


def _trial_path(record):
    argv = record.get("argv") or []
    return os.path.join(argv[argv.index("--out") + 1], "trial.json") if "--out" in argv else None


def load(paths):
    data = defaultdict(dict)  # (case, arm) -> seed -> curve
    attempts = defaultdict(int)
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            key = (r["case"], r["arm"])
            attempts[key] += 1
            if not r.get("eligible"):
                continue
            tp = _trial_path(r)
            if tp and os.path.exists(tp):
                c = curve(tp)
                if c:
                    data[key][r["repeat"]] = c
    return data, attempts


def completion(c):
    """Completion time if every available piece was collected, else None."""
    return c.get("t100_s")


def summarize(data, attempts):
    rng = random.Random(7447)
    cases = sorted({k[0] for k in attempts})
    report = []
    for case in cases:
        arms = [a for a in ARMS if (case, a) in attempts]
        for arm in arms:
            seeds = data.get((case, arm), {})
            cs = list(seeds.values())
            e = dict(case=case, arm=arm, attempts=attempts[(case, arm)], eligible=len(cs))
            if cs:
                e["available"] = cs[0]["available"]
            for f in FRACTIONS:
                k = f"t{int(f * 100)}_s"
                vals = [c[k] for c in cs if c.get(k) is not None]
                e[k] = _med(vals)
                e[k + "_reached"] = len(vals)
            for cp in CHECKPOINTS:
                k = f"at{int(cp)}s"
                e[k] = _med([c.get(k) for c in cs])
            width = max((len(c["marginal_pps"]) for c in cs), default=0)
            e["marginal_pps"] = [_med([c["marginal_pps"][i] for c in cs if len(c["marginal_pps"]) > i])
                                 for i in range(width)]
            e["search_reason_s"] = _med([c["search_reason_s"] for c in cs])
            e["search_before_complete_s"] = _med([c["search_before_complete_s"] for c in cs])
            e["tail_after_90_s"] = _med([c["tail_after_90_s"] for c in cs])
            finals = [c["final"] for c in cs]
            done = [completion(c) for c in cs if completion(c) is not None]
            e["final_spread"] = (min(finals), _q(finals, .25), _q(finals, .75), max(finals)) if finals else None
            e["completion_spread"] = (min(done), _q(done, .25), _q(done, .75), max(done)) if done else None
            report.append(e)
        pairs = []
        for a, b in itertools.combinations(arms, 2):
            A, B = data.get((case, a), {}), data.get((case, b), {})
            common = sorted(set(A) & set(B))
            entry = dict(case=case, pair=f"{b} - {a}", n=len(common))
            for key in ("final", "t90_s", "t80_s", "t100_s"):
                d = [B[s][key] - A[s][key] for s in common
                     if A[s].get(key) is not None and B[s].get(key) is not None]
                entry[key] = (_med(d), _ci(d, rng), len(d))
            pairs.append(entry)
        report.extend(pairs)
    return report


def markdown(report):
    def f(v, nd=2):
        return "–" if v is None else f"{v:.{nd}f}"

    rows = [e for e in report if "arm" in e]
    print("| case | arm | eligible/attempts | t50 | t80 | t90 | t100 (reached) | @5s | @10s | @15s | @30s "
          "| marginal pieces/s per 5 s | search before complete / whole trial (s) | tail 90→100 (s) | final min/IQR/max | t100 min/IQR/max |")
    print("|" + "---|" * 16)
    for e in rows:
        spread = lambda s, nd: "–" if not s else f"{f(s[0], nd)} / {f(s[1], nd)}–{f(s[2], nd)} / {f(s[3], nd)}"
        print(f"| {e['case']} | {e['arm']} | {e['eligible']}/{e['attempts']} | {f(e['t50_s'])} | {f(e['t80_s'])} "
              f"| {f(e['t90_s'])} | {f(e['t100_s'])} ({e['t100_s_reached']}/{e['eligible']}) "
              f"| {f(e['at5s'], 0)} | {f(e['at10s'], 0)} | {f(e['at15s'], 0)} | {f(e['at30s'], 0)} "
              f"| {' '.join(f(x, 1) for x in e['marginal_pps'])} | {f(e['search_before_complete_s'])} / {f(e['search_reason_s'])} "
              f"| {f(e['tail_after_90_s'])} | {spread(e['final_spread'], 0)} | {spread(e['completion_spread'], 1)} |")
    print()
    print("| case | pair (B − A) | n | Δfinal pieces [95% CI] | Δt80 (s) | Δt90 (s) | Δt100 (s, both complete) |")
    print("|---|---|---|---|---|---|---|")

    def d(t, nd=2):
        med, ci, n = t
        if med is None:
            return "–"
        return f"{med:+.{nd}f}" + (f" [{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]" if ci else "") + (f" n={n}")

    for e in report:
        if "pair" in e:
            print(f"| {e['case']} | {e['pair']} | {e['n']} | {d(e['final'], 1)} | {d(e['t80_s'])} "
                  f"| {d(e['t90_s'])} | {d(e['t100_s'])} |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="+")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    report = summarize(*load(a.results))
    if a.json:
        for e in report:
            print(json.dumps(e))
    else:
        markdown(report)


if __name__ == "__main__":
    main()
