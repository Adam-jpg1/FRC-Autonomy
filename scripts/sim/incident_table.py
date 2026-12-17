"""Contact incidents per bench (EVALUATION ONLY; uses simulation truth).

Usage: python scripts/sim/incident_table.py LABEL=BENCH_DIR [LABEL=BENCH_DIR ...] [--json]

BENCH_DIR holds live-<case>-<seed>/<arm>/trial.json.  Prints, per bench:
raw contact episodes and raw "we started" (the old, flicker-sensitive
counts), debounced incidents by class, planner-induced severities, total
contact time and the number of trials with a planner-induced incident.
"""

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contact_metrics import trial_contacts  # noqa: E402


def bench(folder):
    files = sorted(glob.glob(str(Path(folder) / "live-*" / "*" / "trial.json")))
    row = dict(trials=len(files), raw=0, raw_us=0, incidents=0, planner=0, pinning=0,
               incidental=0, contact_s=0.0, planner_trials=0, planner_severe=0,
               planner_max_closing=0.0, planner_worst=0.0)
    for f in files:
        c = trial_contacts(json.loads(Path(f).read_text())["rows"])
        row["raw"] += c["contacts"]
        row["raw_us"] += c["initiated_by_us"]
        row["incidents"] += c["incidents"]
        row["planner"] += c["incidents_planner"]
        row["pinning"] += c["incidents_pinning"]
        row["incidental"] += c["incidents_incidental"]
        row["contact_s"] += c["contact_s"]
        p = [i for i in c["incident_list"] if i["class"] == "planner_induced"]
        row["planner_trials"] += bool(p)
        for i in p:
            row["planner_severe"] += i["severity"] == "severe"
            row["planner_max_closing"] = max(row["planner_max_closing"], i["closing_speed_mps"])
            row["planner_worst"] = min(row["planner_worst"], i["min_clearance_m"])
    return row


def main(argv):
    as_json = "--json" in argv
    out = {}
    for arg in (a for a in argv if a != "--json"):
        label, _, folder = arg.partition("=")
        out[label] = bench(folder)
    if as_json:
        print(json.dumps(out, indent=1))
        return
    cols = ["trials", "raw", "raw_us", "incidents", "planner", "pinning", "incidental",
            "contact_s", "planner_trials", "planner_severe", "planner_max_closing", "planner_worst"]
    print("bench".ljust(28) + "".join(c[:11].rjust(12) for c in cols))
    for label, row in out.items():
        cells = "".join((f"{row[c]:.2f}" if isinstance(row[c], float) else str(row[c])).rjust(12)
                        for c in cols)
        print(label.ljust(28) + cells)


if __name__ == "__main__":
    main(sys.argv[1:])
