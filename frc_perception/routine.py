"""An explicit, testable routine: drive -> acquire -> confirm -> score.

States (each with a timeout; every transition is recorded with a reason)::

    DRIVE_TO_STAGING  -> drive to the named staging pose
    ACQUIRE           -> navigator targets fuel (planner, same safety rules)
    CONFIRM_POSSESSION-> wait for the possession sensor to say "have it"
    DRIVE_TO_SCORE    -> drive to the named scoring pose (arrival heading)
    SCORE             -> request the score action; wait for the sensor to
                         say the piece left
    DONE / FAILED     -> navigator goal cleared; robot holds

Recovery: losing the fuel target in ACQUIRE goes to SEARCH (stationary
search via the navigator) for ``search_timeout_s`` and back; losing
possession while driving to score goes back to ACQUIRE; a timeout anywhere
retries up to ``max_retries`` then FAILS.  Nothing here can move a
mechanism: actions go through ``actuate``, and the app supplies a real one
only when ``MechanismConfig.enabled`` is True with a real possession sensor
and bindings (``validate_config`` refuses otherwise).  The offline demo
supplies a SIMULATED actuator and sensor and says so in every record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .field_geometry import FieldGeometry

DRIVE_TO_STAGING = "DRIVE_TO_STAGING"
ACQUIRE = "ACQUIRE"
SEARCH = "SEARCH"
CONFIRM_POSSESSION = "CONFIRM_POSSESSION"
DRIVE_TO_SCORE = "DRIVE_TO_SCORE"
SCORE = "SCORE"
DONE = "DONE"
FAILED = "FAILED"


@dataclass
class RoutineConfig:
    staging_pose: str = "staging"
    score_pose: str = "score"
    drive_timeout_s: float = 20.0
    acquire_timeout_s: float = 15.0
    search_timeout_s: float = 4.0
    confirm_timeout_s: float = 2.0
    score_timeout_s: float = 3.0
    max_retries: int = 2


@dataclass
class RoutineStatus:
    state: str
    since: float
    reason: str
    retries: int
    simulated: bool
    history: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {"state": self.state, "since": self.since, "reason": self.reason,
                "retries": self.retries, "simulated": self.simulated,
                "history": self.history[-20:]}


class Routine:
    """Drives a :class:`PlanningNavigator` through the routine's states."""

    def __init__(
        self,
        cfg: RoutineConfig,
        navigator,
        geometry: FieldGeometry,
        possession: Callable[[], Optional[bool]],
        actuate: Optional[Callable[[str], bool]],
        simulated: bool,
    ) -> None:
        self.cfg = cfg
        self.navigator = navigator
        self.geometry = geometry
        self.possession = possession
        self.actuate = actuate
        self.simulated = simulated
        self.status = RoutineStatus(DRIVE_TO_STAGING, 0.0, "start", 0, simulated)
        self._started = False

    # -- helpers ---------------------------------------------------------------

    def _go(self, state: str, now: float, reason: str) -> None:
        self.status.history.append({"t": now, "from": self.status.state, "to": state, "reason": reason})
        self.status.state, self.status.since, self.status.reason = state, now, reason
        self.navigator.hold = None
        if state == DRIVE_TO_STAGING:
            self.navigator.set_goal(self.geometry.pose(self.cfg.staging_pose))
        elif state == DRIVE_TO_SCORE:
            self.navigator.set_goal(self.geometry.pose(self.cfg.score_pose))
        elif state == SCORE:
            self.navigator.set_goal(None)
            self.navigator.hold = "scoring"
        elif state in (DONE, FAILED, CONFIRM_POSSESSION):
            self.navigator.set_goal(None)
            self.navigator.hold = {DONE: "routine done", FAILED: f"routine failed: {reason}",
                                   CONFIRM_POSSESSION: "confirming possession"}[state]
        else:
            self.navigator.set_goal(None)

    def _timeout(self, now: float, limit: float, retry_state: str) -> bool:
        if now - self.status.since <= limit:
            return False
        self.status.retries += 1
        if self.status.retries > self.cfg.max_retries:
            self._go(FAILED, now, f"{self.status.state} timed out ({limit:.1f} s); retries exhausted")
        else:
            self._go(retry_state, now, f"{self.status.state} timed out ({limit:.1f} s); retry {self.status.retries}")
        return True

    @property
    def finished(self) -> bool:
        return self.status.state in (DONE, FAILED)

    # -- per cycle -----------------------------------------------------------

    def update(self, now: float, motion, fuel_known: bool) -> RoutineStatus:
        """Advance using the PREVIOUS cycle's navigator outcome."""
        cfg = self.cfg
        if not self._started:
            self._started = True
            self._go(DRIVE_TO_STAGING, now, "start")
            return self.status
        state = self.status.state
        arrived = motion is not None and motion.stop_reason == "arrived"
        has = self.possession()

        if state == DRIVE_TO_STAGING:
            if arrived:
                self._go(ACQUIRE, now, "at staging pose")
            elif motion is not None and motion.stop_reason == "no_route":
                self._timeout(now, cfg.drive_timeout_s * 0.25, DRIVE_TO_STAGING)
            else:
                self._timeout(now, cfg.drive_timeout_s, DRIVE_TO_STAGING)
        elif state == ACQUIRE:
            if has:
                self._go(CONFIRM_POSSESSION, now, "possession sensor reports a piece")
            elif not fuel_known:
                self._go(SEARCH, now, "no fuel target known (lost or never seen)")
            elif arrived:
                self._go(CONFIRM_POSSESSION, now, "arrived at fuel; checking possession")
            else:
                self._timeout(now, cfg.acquire_timeout_s, ACQUIRE)
        elif state == SEARCH:
            if fuel_known:
                self._go(ACQUIRE, now, "fuel re-acquired")
            else:
                self._timeout(now, cfg.search_timeout_s, ACQUIRE)
        elif state == CONFIRM_POSSESSION:
            if has:
                self._go(DRIVE_TO_SCORE, now, "possession confirmed")
            elif has is None:
                self._go(FAILED, now, "no possession sensor: cannot confirm (MUST INPUT)")
            else:
                self._timeout(now, cfg.confirm_timeout_s, ACQUIRE)
        elif state == DRIVE_TO_SCORE:
            if has is False:
                self._go(ACQUIRE, now, "possession LOST while driving to score")
            elif arrived:
                accepted = self.actuate("score") if self.actuate is not None else False
                if not accepted:
                    self._go(FAILED, now, "score action unavailable: mechanisms disabled / not bound")
                else:
                    self._go(SCORE, now, "at scoring pose; score requested"
                             + (" (SIMULATED)" if self.simulated else ""))
            else:
                self._timeout(now, cfg.drive_timeout_s, DRIVE_TO_SCORE)
        elif state == SCORE:
            if has is False:
                self._go(DONE, now, "piece left the robot" + (" (SIMULATED)" if self.simulated else ""))
            else:
                self._timeout(now, cfg.score_timeout_s, SCORE)
        return self.status


__all__ = [
    "ACQUIRE", "CONFIRM_POSSESSION", "DONE", "DRIVE_TO_SCORE", "DRIVE_TO_STAGING",
    "FAILED", "Routine", "RoutineConfig", "RoutineStatus", "SCORE", "SEARCH",
]
