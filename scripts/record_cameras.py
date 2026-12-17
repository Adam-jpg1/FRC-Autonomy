#!/usr/bin/env python3
"""Record every enabled camera with capture timestamps, then report timing.

    python scripts/record_cameras.py --out data/recordings/garage1 --seconds 30
    python scripts/record_cameras.py --out data/recordings/garage1 --profile practice

Frames are saved losslessly (PNG; mono stays mono) with each frame's capture
timestamp, receive time, timestamp source, seq and reconnect epoch, in the
format read by ``frc_perception.frame_recording``.  At the end it prints the
timing report (measured rate, gaps, frames missed, reconnects, receive
latency, camera-to-camera skew) and writes it to ``timing.json``.

Play a recording back through the real pipeline with ``--replay`` (a
recording directory replays with its recorded timing), or run
``scripts/camera_timing_report.py`` on it later.

Drive output is not touched.  Writing never blocks capture: if the disk
cannot keep up, frames are dropped from the RECORDING and counted; this
shows up as ``dropped`` in the summary, separately from camera drops.
Numbers printed here are measurements of the machine you run it on only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

from frc_perception.camera import ThreadedCamera  # noqa: E402
from frc_perception.config import load_config  # noqa: E402
from frc_perception.frame_recording import RecordingWriter, read_index, timing_report  # noqa: E402


def _encode(image) -> bytes:
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encode failed")
    return data.tobytes()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="new directory for the recording")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--camera", action="append", help="only these camera names")
    parser.add_argument("--max-queue", type=int, default=128)
    args = parser.parse_args()

    cfg = load_config(args.profile)
    cams = [c for c in cfg.enabled_cameras if not args.camera or c.name in args.camera]
    if not cams:
        print("no enabled cameras selected", file=sys.stderr)
        return 2
    writer = RecordingWriter(
        args.out, [dict(vars(c)) for c in cams], _encode, max_queue=args.max_queue,
        notes={"profile": args.profile, "tool": "record_cameras"})
    sources = [ThreadedCamera(c, freshness_s=1.0) for c in cams]
    for s in sources:
        s.start()
    writer.start()
    last = {c.name: None for c in cams}
    end = time.monotonic() + args.seconds
    try:
        while time.monotonic() < end:
            for s in sources:
                f = s.read_latest()
                if f is not None and last[s.name] != (f.epoch, f.seq):
                    last[s.name] = (f.epoch, f.seq)
                    writer.submit(f)
            time.sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        for s in sources:
            s.stop()
        writer.close()
    report = timing_report(read_index(args.out), nominal_fps={c.name: c.fps for c in cams})
    report["recorder"] = writer.stats()
    report["health"] = {s.name: vars(s.health()) for s in sources}
    with open(os.path.join(args.out, "timing.json"), "w") as handle:
        json.dump(report, handle, indent=2, default=str)
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
