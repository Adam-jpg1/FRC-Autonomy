#!/usr/bin/env python3
"""Timing report for a recording made by scripts/record_cameras.py.

    python scripts/camera_timing_report.py data/recordings/garage1 [--fps front=60]

Per camera: frames, measured rate, interval p50/p95/max, timing gaps,
frames the pipeline never saw (seq jumps), reconnects, non-increasing
timestamps, receive-minus-capture latency and timestamp sources; and the
nearest-frame skew between each pair of cameras.  No camera or OpenCV needed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from frc_perception.frame_recording import read_index, read_manifest, timing_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording")
    parser.add_argument("--fps", action="append", default=[], help="NAME=RATE nominal rate")
    parser.add_argument("--gap-factor", type=float, default=1.5)
    args = parser.parse_args()
    manifest = read_manifest(args.recording)
    nominal = {c.get("name"): c.get("fps") for c in manifest.get("cameras", []) if c.get("fps")}
    for item in args.fps:
        name, rate = item.split("=", 1)
        nominal[name] = float(rate)
    report = timing_report(read_index(args.recording), nominal_fps=nominal,
                           gap_factor=args.gap_factor)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
