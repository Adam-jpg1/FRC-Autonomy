"""The bridge loop: NetworkTables on one side, localhost UDP on the other.

All NT reads and writes go through :class:`frc_perception.nt_io.NetworkTablesIO`
-- the same code the direct (laptop) path uses -- so the two paths cannot
drift apart.  This module only moves messages:

* NT -> perception: robot pose samples (already in Jetson monotonic time),
  the alliance, and a heartbeat carrying the NT link state and the clock
  offset diagnostics.  With ``--sim-truth`` (simulation only) also the
  simulator's ground truth, for the frame-free sim camera.
* perception -> NT: the ``Perception`` diagnostics table, auxiliary tables,
  and perception's heartbeat (tracked so the robot side can tell whether
  perception is alive).
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable, Dict, Optional

from frc_perception import ipc
from frc_perception.config import NetworkTablesConfig
from frc_perception.nt_io import NetworkTablesIO

logger = logging.getLogger("nt_bridge")

#: The bridge's own diagnostics table (inside the existing Perception tree).
STATUS_TABLE = "Perception/bridge"
#: Pose rows per datagram; 7 floats each stays far below ipc.MAX_DATAGRAM.
BATCH = 64


class Bridge:
    def __init__(self, cfg: NetworkTablesConfig, nt: Optional[NetworkTablesIO] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.clock = clock
        self.nt = nt if nt is not None else NetworkTablesIO(cfg)
        self.endpoint = ipc.Endpoint(cfg.bridge_host, cfg.bridge_port,
                                     cfg.bridge_host, cfg.bridge_perception_port)
        self.seq = 0
        self.perception_seq: Optional[int] = None
        self.perception_seen_at: Optional[float] = None
        self.forwarded_samples = 0
        self.forwarded_messages = 0
        self._last_alliance_sent: Optional[float] = None
        self._last_status_published: Optional[float] = None
        self._last_truth_sent: Optional[float] = None
        self.forwarded_truth = 0
        self.last_decision_time = -float("inf")

    def start(self) -> None:
        self.nt.connect()

    def close(self) -> None:
        self.endpoint.close()
        self.nt.close()

    @property
    def perception_alive(self) -> bool:
        return (self.perception_seen_at is not None
                and self.clock() - self.perception_seen_at <= self.cfg.bridge_timeout_s)

    def step(self) -> None:
        now = self.clock()
        latest = None
        # perception -> NT
        for msg in self.endpoint.receive_all():
            kind = msg["type"]
            if kind == "heartbeat":
                self.perception_seq = msg.get("seq")
                self.perception_seen_at = now
            elif kind == "perception_status":
                self.nt.publish_perception(_restore(msg.get("payload", {})))
                self.forwarded_messages += 1
            elif kind == "table":
                self.nt.publish_table(str(msg.get("table", "")), _restore(msg.get("payload", {})))
                self.forwarded_messages += 1
            elif kind == "jetson_outputs":
                outputs = msg.get("outputs") or {}
                if isinstance(outputs, dict) and "topics" in outputs:
                    created = outputs.get("created_at")
                    if (isinstance(created, (int, float)) and created > self.last_decision_time
                            and 0 <= self.clock() - created < 0.2):
                        if "trace" in outputs:
                            outputs["bridge_rx"] = self.clock()
                        latest = outputs
                        self.last_decision_time = created
        if latest is not None:
            self.nt.publish_jetson_outputs(latest, None)
            self.forwarded_messages += 1

        # NT -> perception
        connected = self.nt.poll_connection()
        samples = self.nt.read_pose_samples()
        for i in range(0, len(samples), BATCH):
            rows = [s.to_row() for s in samples[i:i + BATCH]]
            if self.endpoint.send("pose_samples", {"samples": rows}):
                self.forwarded_samples += len(rows)
        if self._last_alliance_sent is None or now - self._last_alliance_sent >= 0.1:
            self.endpoint.send("alliance", {"is_red": self.nt.read_is_red_alliance()})
            self._last_alliance_sent = now
        if self.cfg.read_sim_truth and (self._last_truth_sent is None
                                        or now - self._last_truth_sent >= self.cfg.sim_truth_period_s):
            # SIMULATION ONLY (--sim-truth): ground truth for the sim camera.
            truth = self.nt.read_sim_truth()
            if truth is not None:
                from frc_perception.sim_camera import truth_to_row

                if self.endpoint.send("sim_truth", truth_to_row(truth)):
                    self.forwarded_truth += 1
            self._last_truth_sent = now
        self.seq += 1
        beat: Dict[str, Any] = {
            "seq": self.seq, "nt_connected": bool(connected),
            "perception_alive": self.perception_alive,
            "forwarded_samples": self.forwarded_samples,
        }
        execution = getattr(self.nt, "read_execution", lambda: None)()
        if execution and len(execution) == 10 and all(math.isfinite(v) for v in execution):
            beat["execution"] = execution
        beat.update(self.nt.time_status())
        self.endpoint.send("heartbeat", beat)
        if self._last_status_published is None or now - self._last_status_published >= 0.1:
            # Diagnostics for AdvantageScope: received pose rate (K5), clock
            # offset/drift, and whether perception is alive.
            self.nt.publish_table(STATUS_TABLE, {
                k: (float("nan") if v is None else v) for k, v in beat.items()
                if isinstance(v, (bool, int, float)) or v is None})
            self._last_status_published = now
        self.nt.flush()


def _restore(payload: Dict[str, Any]) -> Dict[str, Any]:
    """JSON None stood in for NaN on the wire; NT publishes NaN for it."""
    out: Dict[str, Any] = {}
    for key, value in payload.items():
        if value is None:
            out[key] = float("nan")
        elif isinstance(value, list):
            out[key] = [float("nan") if v is None else v for v in value]
        else:
            out[key] = value
    return out


def run(bridge: Bridge, period_s: float, stop: Callable[[], bool] = lambda: False) -> None:
    bridge.start()
    try:
        next_t = time.monotonic()
        while not stop():
            bridge.step()
            next_t += period_s
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()
    finally:
        bridge.close()
