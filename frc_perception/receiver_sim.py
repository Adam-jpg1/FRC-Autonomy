"""Reference model of the roboRIO-side virtual-gamepad RECEIVER.

The Jetson is never the safety gate.  The robot project (a separate
WPILib codebase this repository does not contain) must decide, every
robot loop, whether to feed the Jetson's ``VirtualController`` axes to
the drivetrain.  This module is the executable specification of that
decision, so it can be tested here and ported line for line.  See
``docs/RECEIVER_CONTRACT.md`` for the Java version.

The rules, in priority order (the first that fires decides):

1. ``robot_disabled``     -- robot mode is DISABLED / e-stopped: nothing.
2. ``driver_override``    -- any driver stick beyond ``override_threshold``:
                             the DRIVER's axes are applied, never the Jetson's.
3. ``mode_blocked``       -- robot mode is not in ``allowed_modes``.
4. ``deadman_released``   -- the driver's deadman button is not held.
5. ``jetson_disabled``    -- ``VirtualController/enabled`` is false.
6. ``heartbeat_expired``  -- ``VirtualController/heartbeat`` has not CHANGED
                             for ``heartbeat_timeout_s`` of RIO time.  (The
                             value is compared with itself, never with a
                             Jetson clock: the two clocks are unrelated.)
7. ``jetson``             -- apply the Jetson's axes.

Whatever is applied is reported back in ``VirtualControllerFeedback`` so
the Jetson can show "applied" -- and only then.  A requested or published
command is not evidence that the robot moved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Optional, Tuple

#: NetworkTables table the receiver publishes its feedback to.
FEEDBACK_TABLE = "VirtualControllerFeedback"


@dataclass
class ReceiverConfig:
    #: Jetson heartbeat must change at least this often (RIO clock).  At a
    #: 30 Hz Jetson loop, 0.15 s is ~4 missed cycles.
    heartbeat_timeout_s: float = 0.15
    allowed_modes: FrozenSet[str] = frozenset({"autonomous", "teleop_assist"})
    require_deadman: bool = True
    #: |driver axis| above this hands control back to the driver instantly.
    override_threshold: float = 0.15


@dataclass
class ReceiverOutput:
    gate: str
    source: str  # "jetson" | "driver" | "none"
    left_x: float = 0.0
    left_y: float = 0.0
    right_x: float = 0.0
    applied_heartbeat: int = -1

    def feedback(self, rio_time: float) -> Dict[str, Any]:
        """The ``VirtualControllerFeedback`` payload (see the contract)."""
        return {
            "gate": self.gate,
            "source": self.source,
            "applied_left_x": float(self.left_x),
            "applied_left_y": float(self.left_y),
            "applied_right_x": float(self.right_x),
            "applied_heartbeat": int(self.applied_heartbeat),
            "rio_time": float(rio_time),
        }


@dataclass
class ReceiverSim:
    cfg: ReceiverConfig = field(default_factory=ReceiverConfig)
    _last_heartbeat: Optional[int] = None
    _heartbeat_changed_at: Optional[float] = None

    def update(
        self,
        rio_time: float,
        published: Dict[str, Any],
        robot_mode: str,
        deadman_held: bool,
        driver_axes: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> ReceiverOutput:
        """One robot-loop decision.  ``published`` is the VirtualController table."""
        heartbeat = published.get("heartbeat")
        if heartbeat is not None and heartbeat != self._last_heartbeat:
            self._last_heartbeat = int(heartbeat)
            self._heartbeat_changed_at = rio_time

        if robot_mode == "disabled":
            return ReceiverOutput("robot_disabled", "none")
        if any(abs(a) > self.cfg.override_threshold for a in driver_axes):
            lx, ly, rx = driver_axes
            return ReceiverOutput("driver_override", "driver", lx, ly, rx)
        if robot_mode not in self.cfg.allowed_modes:
            return ReceiverOutput("mode_blocked", "none")
        if self.cfg.require_deadman and not deadman_held:
            return ReceiverOutput("deadman_released", "none")
        if not bool(published.get("enabled", False)):
            return ReceiverOutput("jetson_disabled", "none")
        if (
            self._heartbeat_changed_at is None
            or rio_time - self._heartbeat_changed_at > self.cfg.heartbeat_timeout_s
        ):
            return ReceiverOutput("heartbeat_expired", "none")
        return ReceiverOutput(
            "jetson",
            "jetson",
            float(published.get("left_x", 0.0)),
            float(published.get("left_y", 0.0)),
            float(published.get("right_x", 0.0)),
            applied_heartbeat=int(heartbeat),
        )


__all__ = ["FEEDBACK_TABLE", "ReceiverConfig", "ReceiverOutput", "ReceiverSim"]
