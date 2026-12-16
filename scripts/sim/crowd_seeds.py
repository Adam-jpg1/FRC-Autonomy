"""Per-seed crowd/cross table from simulation truth (EVALUATION ONLY).

Columns per seed: fuel collected, contact episodes, episodes we started,
worst signed clearance (m), total contact time (s), share of cycles whose
sent proposal mentions no route or hold, share of cycles moving.

Usage: python scripts/sim/crowd_seeds.py CASE label=BENCH_DIR [label=BENCH_DIR ...]
(CASE is the live case name, e.g. crowd or cross.)
"""

import glob
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contact_metrics import trial_contacts  # noqa: E402

MOVING = re.compile(r'"v[xy]": ?-?(0\.[1-9]|[1-9])')


def seed_rows(case, bench):
    rows = []
    for seed in range(1, 101):
        files = glob.glob(f"{bench}/live-{case}-{seed}/motion-*/trial.json")
        if not files:
            continue
        try:
            trial = json.load(open(files[0]))
        except (OSError, ValueError):
            continue
        c = trial_contacts(trial["rows"])
        replay = Path(files[0]).with_name("replay.html")
        props = re.findall(r'"proposal":\{[^{}]*\}', replay.read_text()) if replay.exists() else []
        n = max(1, len(props))
        held = sum(1 for p in props if "no_route" in p or "no feasible" in p or "hold" in p.lower())
        moving = sum(1 for p in props if MOVING.search(p))
        rows.append((seed, trial["metrics"].get("collected"), c["contacts"], c["initiated_by_us"],
                     round(c["min_clearance_m"] if c["min_clearance_m"] is not None else 9.0, 3),
                     round(c["contact_s"], 2), round(held / n, 2), round(moving / n, 2)))
    return rows


def main(argv):
    case = argv[0]
    for arg in argv[1:]:
        label, bench = arg.split("=", 1)
        rows = seed_rows(case, bench)
        if not rows:
            print(label, "no trials")
            continue
        print(f"== {label} n={len(rows)} fuel median {st.median(r[1] for r in rows)} "
              f"total {sum(r[1] for r in rows)} contacts {sum(r[2] for r in rows)} "
              f"we started {sum(r[3] for r in rows)} worst {min(r[4] for r in rows)} m "
              f"contact {sum(r[5] for r in rows):.1f} s held median {st.median(r[6] for r in rows)} "
              f"moving median {st.median(r[7] for r in rows)}")
        print("   seed fuel contacts started worst contact_s held moving")
        for r in rows:
            print("  ", *r)


if __name__ == "__main__":
    main(sys.argv[1:])
