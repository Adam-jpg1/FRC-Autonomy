#!/usr/bin/env python3
"""READ-ONLY live view of the robot's decisions, rendered on YOUR laptop.

    python tools/live_bridge.py --team 1234          # NT4 client to the robot
    python tools/live_bridge.py --server 10.12.34.11
    python tools/live_bridge.py --from-log demo_output/decisions   # no robot: replay as if live

then open http://localhost:5810/ in a browser.

It subscribes to ``Perception/viz/snapshot_json`` and ``header_json`` (one
decision record per update, see ``frc_perception/decision_trace.py``) and
streams them to the inspector page as Server-Sent Events.  It never
publishes anything to NetworkTables and never commands the robot.  All
rendering happens in the laptop's browser; the Jetson only publishes the
latest record from a background thread (a dropped display update never
delays driving).

The robot publishes every ``logging.viz_publish_every_n``-th decision; the
full-rate record is in the Jetson's decision log, which replays with
``python -m tools.inspector.build``.

AdvantageScope can show the same NT data natively (see docs/VISUALIZATION.md):
``Perception/viz/robot_pose``, ``plan_poses``, ``trail_poses``,
``robots_poses``, ``fuel_poses`` and ``target_pose`` are number arrays in
its Pose2d array form.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

PAGE = os.path.join(HERE, "inspector", "inspector.html")


class Hub:
    """Fan the newest records out to every connected browser."""

    #: Recent records replayed to a browser that (re)connects, so a viewer
    #: that joins mid-run sees the same evidence as the replay (trail, last
    #: trusted pose). Bounded: the laptop holds at most this many.
    HISTORY = 1500

    def __init__(self) -> None:
        self.header = None
        self.clients = []
        self.lock = threading.Lock()
        self.received = 0
        self.history: "collections.deque" = collections.deque(maxlen=self.HISTORY)

    def publish(self, record: dict) -> None:
        with self.lock:
            if record.get("schema") == "frc-decision-header/1":
                if self.header is None or self.header.get("run_id") != record.get("run_id"):
                    self.history.clear()  # a new run: old records belong to another run
                self.header = record
            else:
                self.received += 1
                self.history.append(record)
            for q in list(self.clients):
                try:
                    q.put_nowait(record)
                except queue.Full:
                    pass  # a slow browser drops updates; it never blocks the source

    def subscribe(self):
        """A queue for new records plus a copy of the recent history."""
        q: "queue.Queue" = queue.Queue(maxsize=500)
        with self.lock:
            self.clients.append(q)
            backlog = list(self.history)
        return q, backlog

    def unsubscribe(self, q) -> None:
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)


def make_handler(hub: Hub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def do_GET(self):  # noqa: N802
            if self.path in ("/", "/index.html"):
                with open(PAGE, "rb") as handle:
                    body = handle.read()
                self._send(200, "text/html; charset=utf-8", body)
            elif self.path == "/header":
                body = json.dumps(hub.header).encode() if hub.header else b"null"
                self._send(200 if hub.header else 404, "application/json", body)
            elif self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                q, backlog = hub.subscribe()
                try:
                    if hub.header:
                        self._event(hub.header)
                    for record in backlog:
                        self._event(record)
                    while True:
                        try:
                            record = q.get(timeout=5.0)
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        self._event(record)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    hub.unsubscribe(q)
            else:
                self._send(404, "text/plain", b"not found")

        def _event(self, record):
            self.wfile.write(b"data: " + json.dumps(record, separators=(",", ":")).encode() + b"\n\n")
            self.wfile.flush()

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def run_nt(hub: Hub, team: int, server: str) -> None:
    try:
        import ntcore
    except ImportError:
        sys.exit("ntcore is not installed on this laptop: pip install pyntcore  (or use --from-log)")
    inst = ntcore.NetworkTableInstance.create()
    inst.startClient4("decision-viewer (read-only)")
    if server:
        inst.setServer(server)
    else:
        inst.setServerTeam(team)
    table = inst.getTable("Perception/viz")
    snap_sub = table.getStringTopic("snapshot_json").subscribe("", ntcore.PubSubOptions(keepDuplicates=False))
    head_sub = table.getStringTopic("header_json").subscribe("")
    last = ""
    print("NT4 client started (read-only); waiting for Perception/viz/snapshot_json ...")
    while True:
        header = head_sub.get()
        if header and (hub.header is None or json.loads(header).get("run_id") != hub.header.get("run_id")):
            hub.publish(json.loads(header))
        for value in snap_sub.readQueueValues():
            if value and value != last:
                last = value
                try:
                    hub.publish(json.loads(value))
                except json.JSONDecodeError:
                    pass
        time.sleep(0.01)


def run_log(hub: Hub, path: str, rate: float) -> None:
    from frc_perception.decision_trace import load_run
    run = load_run(path)
    if run["header"]:
        hub.publish(run["header"])
    previous = None
    for snap in run["snapshots"]:
        if previous is not None:
            time.sleep(max(0.0, (snap["t"] - previous) / rate))
        previous = snap["t"]
        hub.publish(snap)
    print(f"log replay finished ({hub.received} records)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--team", type=int)
    source.add_argument("--server")
    source.add_argument("--from-log", help="replay a decision log as if live (no robot)")
    parser.add_argument("--rate", type=float, default=1.0, help="--from-log playback speed")
    parser.add_argument("--port", type=int, default=5810)
    parser.add_argument("--bind", default="127.0.0.1")
    args = parser.parse_args()

    hub = Hub()
    if args.from_log:
        worker = threading.Thread(target=run_log, args=(hub, args.from_log, args.rate), daemon=True)
    else:
        worker = threading.Thread(target=run_nt, args=(hub, args.team or 0, args.server or ""), daemon=True)
    worker.start()
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(hub))
    print(f"open http://{args.bind}:{args.port}/  (read-only; Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
