"""Build a self-contained replay page from a decision log.

    python -m tools.inspector.build logs/decisions            # newest run
    python -m tools.inspector.build logs/decisions/decisions-<run>-000.jsonl -o replay.html

The output is ONE html file with the log embedded: open it in any browser,
no server, robot, GPU or network needed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from frc_perception.decision_trace import load_run  # noqa: E402

TEMPLATE = os.path.join(HERE, "inspector.html")
MARKER = '<script id="embedded" type="application/json">null</script>'


def build_replay_html(log: str, output: str, max_snapshots: int = 20000, extra_header=None) -> str:
    """``extra_header``: extra keys merged into the header (e.g. the stress
    suite's evaluation events).  They are display annotations, not decisions."""
    run = load_run(log)
    return write_replay(run, output, max_snapshots, extra_header)


def write_replay(run, output, max_snapshots=20000, extra_header=None):
    """Embed a loaded decision run, optionally annotated offline."""
    snaps = run["snapshots"]
    if extra_header:
        run["header"] = dict(run["header"], **extra_header)
    if len(snaps) > max_snapshots:  # keep the page loadable; say so
        step = len(snaps) // max_snapshots + 1
        snaps = snaps[::step]
    data = json.dumps({"header": run["header"], "snapshots": snaps}, separators=(",", ":"))
    data = data.replace("</", "<\\/")  # never close the script tag early
    with open(TEMPLATE, "r", encoding="utf-8") as handle:
        page = handle.read()
    if MARKER not in page:
        raise RuntimeError("inspector template is missing the embed marker")
    page = page.replace(MARKER, f'<script id="embedded" type="application/json">{data}</script>')
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        handle.write(page)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", help="a decisions-*.jsonl file or a directory of them")
    parser.add_argument("-o", "--output", default="replay.html")
    args = parser.parse_args()
    print(build_replay_html(args.log, args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
