"""Navigation with a planner: target DESIRABILITY separated from route FEASIBILITY.

Per cycle:

1. **Pose gate** -- an invalid pose never translates (same rule, same
   explicit ``translation_inhibited`` semantics, as the legacy navigator).
2. **Obstacles** -- EVERY robot track (opponent, teammate, unknown) becomes
   one or more circles: its observed/predicted position grown by its
   radius; stale tracks grow with time (bounded); moving tracks add a
   bounded number of predicted positions.
3. **Candidates and desirability** -- fuel pockets scored on density,
   freshness, distance and heading ONLY.  Obstacles do not enter the
   score: whether a target can be reached is a separate question.
4. **Feasibility** -- the best few candidates are planned with grid A*
   (:mod:`planner`); unreachable ones are rejected with the planner's
   reason; the final score adds the detour penalty.  Target-switch
   hysteresis keeps the current target unless another beats it by a margin
   after a minimum dwell.
5. **Search / staging** -- with no feasible target: drive to the search
   point through the SAME planner, or rotate/hold in place per the two
   explicit settings.
6. **Follow** -- the holonomic or differential follower consumes EXACTLY
   the stored path (``plan_id`` is carried into the command and the
   decision record), then acceleration and stopping-distance limits.
7. **Stop explicitly** -- every non-driving outcome is a
   ``DesiredMotion`` with ``hard_stop``/``translation_inhibited`` and a
   machine-readable ``stop_reason``.

``last_decision`` holds everything the decision display shows.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import NavigationConfig
from .collection import Sweeps
from .corridors import Corridors
from .crossing import CrossingEvaluator, MovingRobot, moving_robots, robot_radius
from .field_geometry import FieldGeometry, NamedPose
from .follower import FollowCommand, make_follower, stopping_speed
from .geometry import wrap_angle
from .navigation import FuelPocket, cluster_fuel, fuel_density, pocket_count, search_rotation
from .planner import CircleObstacle, GridPlanner, PlanResult, path_length, remaining_path
from .tactical import CostToGo, RobotState, TacticalLimits, TacticalPlanner
from .types import DesiredMotion, PoseEstimate, Track

Point = Tuple[float, float]


@dataclass
class Candidate:
    key: str
    kind: str  # "fuel_pocket" | "goal" | "search_point"
    x: float
    y: float
    count: int = 0
    track_ids: List[int] = field(default_factory=list)
    mean_confidence: float = 0.0
    distance_m: float = 0.0
    heading_error_rad: float = 0.0
    terms: Dict[str, float] = field(default_factory=dict)
    desirability: float = 0.0
    planned: bool = False
    feasible: Optional[bool] = None  # None == not evaluated this cycle
    path_length_m: Optional[float] = None
    detour_m: Optional[float] = None
    score: Optional[float] = None
    rejected: str = ""
    selected: bool = False
    final_heading: Optional[float] = None
    tolerance_m: float = 0.3
    sweep: Optional[Dict[str, Any]] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key, "kind": self.kind, "x": self.x, "y": self.y,
            "count": self.count, "track_ids": list(self.track_ids),
            "distance_m": self.distance_m, "heading_error_rad": self.heading_error_rad,
            "terms": dict(self.terms), "desirability": self.desirability,
            "planned": self.planned, "feasible": self.feasible,
            "path_length_m": self.path_length_m, "detour_m": self.detour_m,
            "score": self.score, "rejected": self.rejected, "selected": self.selected,
        }


@dataclass
class ActivePlan:
    plan_id: int
    target: Candidate
    path: List[Point]
    created: float
    result: PlanResult


def inside_any(nav, pose, cands, now: float, need: float) -> bool:
    """Is our footprint already within some lost robot's plausible area?"""
    for t in cands:
        x0, y0, r0 = nav._lost_disc(t, now - t.last_seen + nav.cfg.unseen_guard_latency_s)
        if math.hypot(pose.x - x0, pose.y - y0) - r0 - need < 0.0:
            return True
    return False


class PlanningNavigator:
    """Drop-in replacement for :class:`navigation.Navigator` (same ``plan``)."""

    def __init__(
        self,
        cfg: NavigationConfig,
        geometry: FieldGeometry,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.cfg = cfg
        self.corridors = Corridors(self.cfg.collection)
        self.sweeps = Sweeps(cfg.collection)
        self.search_visits = {}
        self.search_seen = {}
        self.search_density = {}
        self.geometry = geometry
        self.clock = clock
        self._route_deadline = math.inf
        #: kind -> measured crossing speed; anything else is impassable.
        self.terrain_limits: Dict[str, float] = {
            k: float(v) for k, v in (cfg.terrain_crossing_speed_mps or {}).items()
            if v is not None and float(v) > 0.0
        }
        self.planner = GridPlanner(
            geometry, cfg.grid_resolution_m, cfg.own_robot_radius_m, cfg.safety_margin_m,
            cfg.wall_margin_extra_m, clock=clock, passable_terrain=frozenset(self.terrain_limits),
            terrain_speed_mps=self.terrain_limits, cruise_speed_mps=cfg.max_speed_mps,
            escape_min_outward_ratio=cfg.escape_min_outward_ratio,
        )
        self.last_terrain: Optional[Dict[str, Any]] = None
        #: Unseen-robot look in progress: {"track_id", "facing_since"}.
        self._look: Optional[Dict[str, Any]] = None
        #: track_id -> last_seen of robots we already looked for and did not
        #: find at their last position (not guarded again until re-detected).
        self._looked: Dict[int, float] = {}
        #: track_id -> latest last_seen at which it was estimated MOVING.
        self._last_moving: Dict[int, float] = {}
        self.follower = make_follower(cfg)
        self.drive_profile = cfg.drive_profile
        #: Explicit drive-to-pose goal (routine / taped-goal trial).  When set,
        #: fuel is ignored and this is the only candidate.
        self.goal: Optional[NamedPose] = None
        #: When set, the navigator holds still (hard stop) with this reason --
        #: e.g. a routine that is scoring or finished.  Pose rule still first.
        self.hold: Optional[str] = None
        self.active: Optional[ActivePlan] = None
        self._next_plan_id = 1
        self._last_plan_time = -math.inf
        self._target_since = -math.inf
        self._target_seen = -math.inf
        self._last_cmd: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_time: Optional[float] = None
        #: Kept for the legacy debugging tools / harness.
        self.last_pockets: List[FuelPocket] = []
        self.last_decision: Dict[str, Any] = {}
        # Statistics (planning time is wall clock, ``clock``).
        self.plan_times_s: List[float] = []
        self.cycle_plan_times_s: List[float] = []
        self.deadline_misses = 0
        self.plans_total = 0
        self.replans: Dict[str, int] = {}
        self.last_route_hysteresis: Optional[Dict[str, Any]] = None
        self._obstruction_replan_time = -math.inf
        #: Timing-aware crossing (crossing_mode "timed"); None == "swept".
        if cfg.crossing_mode not in ("timed", "swept"):
            raise ValueError(f"navigation.crossing_mode must be 'timed' or 'swept', got {cfg.crossing_mode!r}")
        self.crossing: Optional[CrossingEvaluator] = (
            CrossingEvaluator(cfg) if cfg.crossing_mode == "timed" else None)
        self._robot_tracks: Sequence[Track] = ()

    # -- goal control --------------------------------------------------------

    @property
    def pursuing_fuel(self) -> bool:
        return self.active is not None and self.active.target.kind == "fuel_pocket"

    def set_goal(self, pose: Optional[NamedPose]) -> None:
        if pose is not None and (self.goal is None or self.goal != pose):
            self.active = None
        if pose is None and self.goal is not None:
            self.active = None
        self.goal = pose

    def execution_update(self, report, now):
        if not self.active or self.active.target.key != report["key"]:
            return
        if report["state"] not in ("arrived", "exhausted"):
            return
        target = self.active.target
        if target.sweep:
            self.corridors.failed.append(((target.x, target.y), now + self.cfg.collection.revisit_s))
            self.corridors.failed = self.corridors.failed[-16:]
            self.active = None
            self._pending_replan = "receiver_" + report["state"]
        elif target.key.startswith("neutral:"):
            self.search_visits[int(target.key.split(":")[1])] = now
            self.active = None

    def invalidate_route(self, reason: str) -> None:
        """Forget the current route and any motion history derived from it.

        Called when the field frame itself changed (shove recovery reset the
        odometry-to-field correction): a route planned in the old frame
        leads somewhere else now.  The next plan() is a fresh plan whose
        ``replan_reason`` names ``reason``.
        """
        self.active = None
        self.search_visits.clear()
        self.search_seen.clear()
        self.search_density.clear()
        self.corridors = Corridors(self.cfg.collection)
        self.sweeps = Sweeps(self.cfg.collection)
        if self.crossing is not None:
            self.crossing.reset()
        self._look = None
        self._last_cmd = (0.0, 0.0, 0.0)
        self._pending_replan = reason

    # -- main entry ----------------------------------------------------------

    def own_speed(self) -> float:
        """Speed for braking/timing envelopes: the larger of the last
        command and the measured speed (K7), so neither can understate it."""
        return max(math.hypot(*self._last_cmd[:2]), getattr(self, "_measured_speed", 0.0))

    def plan(
        self,
        pose_estimate: PoseEstimate,
        fuel_tracks: Sequence[Track],
        robot_tracks: Sequence[Track],
        now: float,
    ) -> DesiredMotion:
        # One monotonic deadline for all grid searches, including recovery.
        # Cooperative only: mandatory safety checks always run to completion.
        self._cycle_start = self.clock()
        self._route_deadline = (self._cycle_start + min(self.cfg.max_plan_time_s, self.cfg.planning_deadline_s)
                                if self.cfg.shared_route_budget else math.inf)
        self._plans_before = self.plans_total
        dt = 0.0 if self._last_time is None else max(0.0, now - self._last_time)
        self._last_time = now
        # K7: the robot's MEASURED velocity (DriveState/Speeds) when the
        # pose stream carries it.  Under Option A PathPlanner drives, so
        # the Jetson's last command is not the robot's speed.
        measured = getattr(pose_estimate, "velocity_field", None) if pose_estimate.valid else None
        self._measured_xy = None if measured is None else tuple(measured[:2])
        self._measured_speed = 0.0 if measured is None else math.hypot(measured[0], measured[1])
        self._hold_ctx = None
        if not hasattr(self, "_hold_commit"):
            self._hold_commit = None
        decision: Dict[str, Any] = {
            "mode": "planner", "drive_profile": self.drive_profile,
            "goal": None if self.goal is None else self.goal.as_dict(),
            "candidates": [], "selected": None, "obstacles": [],
            "plan": None, "replan_reason": "", "follower": None,
            "planning_ms": 0.0, "deadline_missed": False,
            "route_budget": {"calls": 0, "deferred": [], "grid_ms": 0.0},
        }
        # Our stopping envelope from the speed we last commanded: we keep it for
        # the assumed latency, then brake at max_decel (both stated assumptions).
        v_prev = math.hypot(self._last_cmd[0], self._last_cmd[1])
        lat = self.cfg.unseen_guard_latency_s
        decision["stopping"] = {
            "speed_mps": round(v_prev, 3), "decel_mps2": self.cfg.max_decel_mps2, "latency_s": lat,
            "distance_m": round(v_prev * lat + v_prev * v_prev / (2.0 * max(1e-6, self.cfg.max_decel_mps2)), 3),
            "basis": "last commanded speed; latency and decel are configured assumptions, not measured",
        }
        self.last_decision = decision
        self.last_pockets = []
        self.last_terrain = None

        # ---- RULE 1: no valid pose => no translation. Stays first. ----
        if not pose_estimate.valid:
            self.active = None
            if self.crossing is not None:
                self.crossing.reset()
            self._look = None
            omega = (
                self.cfg.search_rotation_radps
                if self.cfg.allow_search_rotation_when_pose_invalid else 0.0
            )
            return self._emit(decision, DesiredMotion(
                0.0, 0.0, omega,
                reason=f"pose invalid ({pose_estimate.invalid_reason or 'unknown'}): translation suppressed",
                confidence=0.0, field_relative=False, translation_inhibited=True,
                stop_reason="pose_invalid", stamp=now,
            ), now)

        if self.hold:
            self.active = None
            if self.crossing is not None:
                self.crossing.reset()
            self._look = None
            return self._emit(decision, DesiredMotion.stopped(f"holding: {self.hold}", "hold"), now)

        pose = pose_estimate.pose
        self._robot_tracks = robot_tracks
        self._hold_ctx = (pose, robot_tracks, now)
        timed = self.crossing is not None
        # In "timed" mode a MOVING robot is not a static wall for the route
        # planner: the crossing check compares positions at the same instant.
        obstacles = self.obstacles(robot_tracks, now, exclude_moving=timed, own=(pose.x, pose.y))
        self._start_obstacles = self.physical_obstacles(robot_tracks, now)
        # The last-resort stopping-distance check still sees every robot
        # where it is now.
        moving_now = self.moving_now(robot_tracks, now) if timed else []
        safety_obstacles = list(obstacles) + moving_now
        decision["obstacles"] = [o.__dict__ for o in obstacles + moving_now]
        decision["crossing_mode"] = self.cfg.crossing_mode

        if self.cfg.collection.enabled and self.drive_profile == "holonomic" and self.goal is None:
            policy = self.corridors if self.cfg.collection.trajectory else self.sweeps
            candidates = policy.propose(self, pose, fuel_tracks, robot_tracks, now, measured)
            if self.cfg.collection.refine:
                policy.trace["views"] = [[x,y,now-self.search_seen[i] if i in self.search_seen else None]
                    for i,(x,y) in enumerate(self.cfg.collection.search_regions)]
            decision["collection"] = policy.trace
        else:
            candidates = self._candidates(pose, fuel_tracks)
            self._remember_target(candidates, now)
        if self.cfg.collection.adaptive and self.goal is None and self.drive_profile == "holonomic":
            # Wide groups only benefit from a stripe when it covers most
            # of the distribution. Compare coverage with a density pocket.
            pockets = self._candidates(pose, fuel_tracks)
            for idx,(x,y) in enumerate(self.cfg.collection.search_regions):
                nearby = sum(t.confidence for t in fuel_tracks if math.hypot(t.x-x,t.y-y) < 1.5)
                if nearby:
                    self.search_density[idx] = (now, nearby)
            for pocket in ([] if self.cfg.collection.trajectory else pockets):
                matching = [c for c in candidates if c.sweep and set(c.track_ids) & set(pocket.track_ids)]
                if matching and pocket.count >= 4 and all(
                    not c.sweep["wall"] and c.sweep["region"]["width"] > self.cfg.collection.opening * .45
                    and len(c.track_ids) < .85 * len(pocket.track_ids) for c in matching
                ):
                    candidates = [c for c in candidates if c not in matching]
                    candidates.append(pocket)
            if not candidates:
                candidates = self._central_search(pose, now)
        if self.cfg.collection.swerve and self.goal is None and robot_tracks:
            from .swerve import traffic_options
            candidates = traffic_options(self, pose, candidates, robot_tracks, now)
        cycle_started = self.clock()
        selected, replan_reason = self._select(pose, candidates, obstacles, now)
        pending = getattr(self, "_pending_replan", "")
        if pending and replan_reason:
            replan_reason = pending
            self._pending_replan = ""
        cycle_plan_s = self.clock() - cycle_started
        decision["planning_ms"] = cycle_plan_s * 1000.0
        decision["replan_reason"] = replan_reason
        if replan_reason and self.last_route_hysteresis:
            decision["route_hysteresis"] = self.last_route_hysteresis
        decision["candidates"] = [c.as_dict() for c in candidates]

        if selected is None:
            motion = self._no_target(pose, candidates, obstacles, now)
            if (self.cfg.no_route_look and motion.stop_reason == "no_route"
                    and abs(motion.omega_radps) < 1e-9 and abs(motion.vx_mps) + abs(motion.vy_mps) < 1e-9):
                look = self._stale_look(pose, robot_tracks, now)
                decision["no_route_look"] = look
                if look is not None:
                    motion = DesiredMotion(
                        0.0, 0.0, look["omega_radps"],
                        reason=(f"{motion.reason}; looking toward robot #{look['track_id']} "
                                f"(remembered at ({look['last_xy'][0]:.1f}, {look['last_xy'][1]:.1f}), "
                                f"unseen {look['unseen_s']:.1f} s) to see whether it is still there"),
                        confidence=motion.confidence, field_relative=False, stop_reason="no_route",
                        stamp=now, drive_profile=self.drive_profile)
            return self._emit(decision, motion, now)

        decision["selected"] = selected.key
        if selected.sweep:
            decision["collection"]["selected"] = selected.sweep
        active = self.active
        assert active is not None
        decision["plan"] = self._plan_dict(active)
        face = (selected.x, selected.y) if selected.kind == "fuel_pocket" else None
        follow = self._follow(pose, active, selected, face, obstacles)
        decision["follower"] = _follow_dict(follow)
        crossing_cap: Optional[float] = None
        crossing = None
        if self.crossing is not None and follow.phase != "arrived":
            crossing = self.crossing.evaluate(
                pose, follow.path or active.path, self.own_speed(), robot_tracks, now,
                lambda: self._detour_path(pose, selected, obstacles, robot_tracks, now))
            decision["crossing"] = crossing.record
            if crossing.action == "detour" and crossing.detour_path:
                if True:  # a NEW detour route (the evaluator only returns one then)
                    # Adopt the detour as THE plan: the follower, the record and
                    # the display all use this exact path from now on.
                    result = PlanResult(True, list(crossing.detour_path), reason="crossing_detour",
                                        length_m=path_length(crossing.detour_path))
                    self.active = ActivePlan(self._next_plan_id, selected, list(crossing.detour_path), now, result)
                    self._next_plan_id += 1
                    self._last_plan_time = now
                    self.replans["crossing_detour"] = self.replans.get("crossing_detour", 0) + 1
                    decision["replan_reason"] = "crossing_detour"
                    active = self.active
                    decision["plan"] = self._plan_dict(active)
                    follow = self.follower.command(pose, active.path, selected.tolerance_m,
                                                   selected.final_heading, face)
                    decision["follower"] = _follow_dict(follow)
            elif crossing.action in ("yield", "hold"):
                crossing_cap = crossing.speed_cap_mps

        if follow.phase == "arrived":
            arrived = DesiredMotion.stopped(f"arrived at {selected.kind} {selected.key}", "arrived")
            arrived.target = (selected.x, selected.y)
            arrived.plan_id = active.plan_id
            arrived.stamp = now
            arrived.confidence = pose_estimate.quality
            return self._emit(decision, arrived, now)

        guard = self._unseen_guard(pose, follow, robot_tracks, now, active, selected, obstacles)
        decision["unseen_guard"] = guard
        guard_omega = None
        if guard is not None and guard.get("action") == "detour":
            result = PlanResult(True, list(guard["detour_path"]), reason="unseen_detour",
                                length_m=path_length(guard["detour_path"]))
            self.active = ActivePlan(self._next_plan_id, selected, list(guard["detour_path"]), now, result)
            self._next_plan_id += 1
            self._last_plan_time = now
            self.replans["unseen_detour"] = self.replans.get("unseen_detour", 0) + 1
            decision["replan_reason"] = "unseen_detour"
            active = self.active
            decision["plan"] = self._plan_dict(active)
            follow = self.follower.command(pose, active.path, selected.tolerance_m, selected.final_heading, face)
            decision["follower"] = _follow_dict(follow)
        if guard is not None and guard.get("action") in ("slow", "look_moving", "detour"):
            cap = guard.get("speed_cap_mps")
            if cap is not None:
                crossing_cap = cap if crossing_cap is None else min(crossing_cap, cap)
            if guard.get("action") == "look_moving":
                guard_omega = guard.get("omega_radps")
        elif guard is not None and guard.get("action", "stop_look") == "stop_look":
            # Stop translating (the plan is kept) and turn to look.
            self._last_cmd = (0.0, 0.0, guard["omega_radps"])
            look = DesiredMotion(
                0.0, 0.0, guard["omega_radps"],
                reason=(f"waiting: robot #{guard['track_id']} out of view {guard['unseen_s']:.1f} s; it could be "
                        f"within {guard['reach_m']:.2f} m of where it was, on our route; "
                        + ("turning to look" if guard["omega_radps"] else "looking")),
                target=(selected.x, selected.y), confidence=pose_estimate.quality, field_relative=False,
                stop_reason="unseen_robot", stamp=now, plan_id=active.plan_id, drive_profile=self.drive_profile,
            )
            return self._emit(decision, look, now)

        if selected.sweep:
            cap = selected.sweep["speed"]
            crossing_cap = min(cap, crossing_cap) if crossing_cap is not None else cap
        vx, vy, omega = self._limit(follow, pose, safety_obstacles, dt, crossing_cap)
        if vx is not None and guard_omega is not None:
            omega = guard_omega   # holonomic: translate along the route while turning to look
        if vx is None:
            stop = DesiredMotion.stopped(
                "obstacle inside stopping distance; stopping and replanning", "imminent_collision")
            stop.target, stop.plan_id, stop.stamp = (selected.x, selected.y), active.plan_id, now
            self.active = None
            return self._emit(decision, stop, now)

        words = {"fuel_pocket": f"approach fuel pocket ({selected.count} piece(s)",
                 "goal": f"drive to goal pose {selected.key} (", "search_point": "move to search point ("}[selected.kind]
        sep = ", " if selected.kind == "fuel_pocket" else ""
        reason = (f"{words}{sep}{follow.remaining_m:.1f} m) [{follow.phase}, plan #{active.plan_id}, "
                  f"{self.drive_profile}]")
        if selected.key.startswith("bypass:"):
            reason = "Lateral bypass of predicted robot traffic"
        if selected.sweep:
            reason = f"Collecting {selected.sweep['strategy']} · {selected.count} expected contacts"
        if self.cfg.collection.trajectory and selected.sweep:
            reason = "Continuing sweep" if self.corridors.trace["transition"] == "continue" else "Passing through "+selected.sweep["strategy"]
        if self.cfg.collection.trajectory and selected.kind == "search_point" and not selected.key.startswith("bypass:"):
            reason = "Searching while moving toward neutral zone"
        if replan_reason:
            reason += f" (replanned: {replan_reason})"
        if crossing is not None and crossing.action in ("yield", "hold", "detour"):
            reason += f" [crossing: {crossing.action} -- {crossing.reason}]"
        if guard is not None and guard.get("action") in ("slow", "look_moving", "detour"):
            reason += f" [lost robot #{guard['track_id']}: {guard['action']} -- {guard['why']}]"
        motion = DesiredMotion(
            vx, vy, omega, reason=reason, target=(selected.x, selected.y),
            confidence=pose_estimate.quality, field_relative=follow.field_relative,
            stamp=now, plan_id=active.plan_id, drive_profile=self.drive_profile,
        )
        if selected.kind == "search_point":
            moving_omega, _ = search_rotation(self.cfg)
            if moving_omega and self.drive_profile == "holonomic":
                omega, why = self._moving_search_omega(pose, vx, vy, follow.field_relative, moving_omega, dt)
                motion.omega_radps = omega
                if why:
                    motion.reason += why
        if (crossing is not None and crossing.action in ("hold", "yield")
                and math.hypot(motion.vx_mps, motion.vy_mps) < 0.05):
            # Braked to a stop for crossing traffic: the keep-moving layer may
            # find a move that stays clear of it instead of waiting.
            motion.stop_reason = "crossing_hold"
        return self._emit(decision, motion, now)

    def _moving_search_omega(self, pose, vx, vy, field_relative, rate, dt):
        """Search rotation added while translating, and a note when held.

        Like the stationary search turn, it holds the heading while a robot
        is within turning reach: rotating swings our corners toward it.
        """
        close = self._robot_in_turning_reach(pose)
        if close is not None:
            return 0.0, f"; holding heading: robot #{close[0]} {close[1]:.2f} m away is within turning reach"
        if self.cfg.search_moving_mode == "scan" and (vx or vy):
            return self._scan_omega(pose, vx, vy, field_relative, rate, dt), ""
        return rate, ""

    def _scan_omega(self, pose, vx: float, vy: float, field_relative: bool, rate: float, dt: float) -> float:
        """Moving search, "scan" mode: sweep the heading within the configured
        amplitude of the travel direction at the search rate.  Outside the
        band (e.g. just after selecting a search point behind us) turn toward
        the travel direction first."""
        if not field_relative:
            c, s = math.cos(pose.theta), math.sin(pose.theta)
            vx, vy = c * vx - s * vy, s * vx + c * vy
        amp = math.radians(self.cfg.search_scan_amplitude_deg)
        offset = wrap_angle(pose.theta - math.atan2(vy, vx))
        sign = getattr(self, "_scan_sign", 1.0)
        if abs(offset) > amp:
            sign = -1.0 if offset > 0 else 1.0
        else:
            # Reverse before the next step would leave the band.
            step = rate * max(dt, 0.0)
            if offset + sign * step > amp:
                sign = -1.0
            elif offset + sign * step < -amp:
                sign = 1.0
        self._scan_sign = sign
        return sign * abs(rate)

    def _follow(self, pose, active: ActivePlan, selected: Candidate, face, obstacles) -> FollowCommand:
        """Follower command; while ESCAPING (inside the clearance margin) aim
        along the first verified leg only.

        Pure pursuit aims at a look-ahead point further along the path; from
        a pinned start that cut back toward the obstacle and the stopping
        check halted us every cycle.  The recorded ``follow.path`` is the
        path actually consumed.
        """
        # Only when genuinely pinned (footprints within 5 cm of touching).
        # Applied to every intrusion into the margin, it followed long,
        # loosely-checked first legs past swept predictions (contact in
        # crossing_scenarios clears/swept).
        pinned = self.cfg.own_robot_radius_m + 0.05
        present = [o for o in obstacles if o.kind != "predicted"]
        if float(self.planner.clearance_at(pose.x, pose.y, present)) < pinned:
            rest, _ = remaining_path(active.path, pose.x, pose.y)
            if len(rest) >= 3 and math.hypot(rest[1][0] - pose.x, rest[1][1] - pose.y) > 0.15:
                leg = [(pose.x, pose.y), tuple(rest[1])]
                follow = self.follower.command(pose, leg, 0.0, None, None)
                if follow.phase != "arrived":
                    if self.drive_profile == "differential":
                        # A differential rover moves along its HEADING: align
                        # with the escape leg before translating, or the first
                        # metre bends back toward what we are escaping from.
                        err = math.atan2(leg[1][1] - pose.y, leg[1][0] - pose.x) - pose.theta
                        err = math.atan2(math.sin(err), math.cos(err))
                        if abs(err) > self.cfg.escape_align_rad:
                            omega = math.copysign(min(self.cfg.max_omega_radps, max(0.3, 2.0 * abs(err))), err)
                            return FollowCommand(0.0, 0.0, omega, False, "turn_in_place", follow.remaining_m,
                                                 err, leg[1], [list(p) for p in leg])
                    return follow
        return self.follower.command(pose, active.path, selected.tolerance_m, selected.final_heading, face)

    def _unseen_guard(self, pose, follow, robot_tracks: Sequence[Track], now: float,
                      active=None, selected=None, obstacles=None) -> Optional[Dict[str, Any]]:
        if self.cfg.unseen_guard_policy == "stop_look":
            return self._unseen_guard_stop_look(pose, follow, robot_tracks, now)
        return self._unseen_guard_risk(pose, follow, robot_tracks, now, active, selected, obstacles)

    def _unseen_guard_stop_look(self, pose, follow, robot_tracks: Sequence[Track], now: float) -> Optional[Dict[str, Any]]:
        """Recently-seen robot out of view whose reach meets our next motion.

        Uses only what the tracker reported (last position and when it was
        last seen); nothing about where the robot really is.
        """
        cfg = self.cfg
        if not cfg.unseen_guard or not follow.path:
            self._look = None
            return None
        by_id = {t.track_id: t for t in robot_tracks}
        # "Moving" exactly as the crossing check means it: fast enough AND
        # beyond the estimate's own noise (a parked robot's jitter is not motion).
        for t in moving_robots(cfg, robot_tracks, now, ignore_age=True):
            self._last_moving[t.track_id] = max(self._last_moving.get(t.track_id, -math.inf), t.t0)
        for tid in [k for k in self._last_moving if k not in by_id]:
            del self._last_moving[tid]
        for tid in [k for k, seen in self._looked.items() if tid_gone(by_id, k, seen)]:
            del self._looked[tid]
        if self._look is not None:
            # A look in progress continues whatever the follower wants, until
            # the robot is seen again, forgotten, or we have faced its last
            # position for long enough to know it is not there.
            track = by_id.get(self._look["track_id"])
            unseen = None if track is None else now - track.last_seen
            if track is None or unseen < cfg.unseen_guard_after_s or unseen > cfg.unseen_guard_max_age_s:
                self._look = None
            else:
                bearing = _bearing(pose, track.x, track.y)
                if abs(bearing) <= cfg.unseen_look_half_angle_rad:
                    if self._look.get("facing_since") is None:
                        self._look["facing_since"] = now
                    elif now - self._look["facing_since"] >= 0.5:
                        self._looked[track.track_id] = track.last_seen
                        self._look = None
                        track = None
                if track is not None:
                    return self._look_record(track, unseen, bearing, "continuing look")
        speed = max(self.own_speed(), math.hypot(follow.vx, follow.vy))
        if speed < 1e-3:
            return None
        ahead = (speed * speed / (2.0 * cfg.max_decel_mps2) + cfg.stopping_buffer_m
                 + cfg.max_speed_mps * cfg.unseen_guard_lookahead_s)
        rest, _ = remaining_path(follow.path, pose.x, pose.y)
        pts = [(pose.x, pose.y)] + list(rest[1:])
        samples: List[Point] = []
        acc = 0.0
        for a, b in zip(pts, pts[1:]):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            n = max(1, int(math.ceil(seg / 0.1)))
            for k in range(1, n + 1):
                if acc + seg * k / n > ahead:
                    break
                samples.append((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n))
            acc += seg
            if acc > ahead:
                break
        if not samples:
            return None
        worst = None
        for track in robot_tracks:
            unseen = now - track.last_seen
            if unseen < cfg.unseen_guard_after_s or unseen > cfg.unseen_guard_max_age_s:
                continue
            if self._looked.get(track.track_id) == track.last_seen:
                continue  # looked for it already; not at its last position
            if self._last_moving.get(track.track_id, -math.inf) < track.last_seen - cfg.unseen_guard_recent_motion_s:
                continue  # last seen parked: ordinary staleness growth only
            reach = min(cfg.unseen_robot_speed_mps * unseen, cfg.unseen_guard_max_reach_m)
            keep_out = robot_radius(track, cfg) + reach + cfg.own_robot_radius_m
            here = math.hypot(pose.x - track.x, pose.y - track.y)
            dists = [math.hypot(x - track.x, y - track.y) for x, y in samples]
            nearest = min(dists)
            if here < keep_out:
                # Already inside the area it could have reached: only a route
                # that clearly moves AWAY may continue (never closer, and at
                # least 0.3 m further by the end of the look-ahead).
                conflict = nearest < here - 0.02 or dists[-1] < here + 0.3
            else:
                conflict = nearest < keep_out
            if conflict:
                if worst is None or nearest - keep_out < worst["margin_m"]:
                    worst = {"track_id": track.track_id, "last_xy": [round(track.x, 3), round(track.y, 3)],
                             "unseen_s": round(unseen, 3), "reach_m": round(reach, 3),
                             "margin_m": round(nearest - keep_out, 3), "_xy": (track.x, track.y)}
        if worst is None:
            return None
        track = by_id[worst["track_id"]]
        self._look = {"track_id": track.track_id, "facing_since": None, "xy": (track.x, track.y)}
        rec = self._look_record(track, now - track.last_seen, _bearing(pose, track.x, track.y), "route meets its reach")
        rec["margin_m"] = worst["margin_m"]
        return rec

    def _unseen_guard_risk(self, pose, follow, robot_tracks: Sequence[Track], now: float,
                           active=None, selected=None, obstacles=None) -> Optional[Dict[str, Any]]:
        """Respond to a lost robot only as much as it threatens OUR maneuver.

        Uses only what the tracker reported (last estimate, its velocity, when
        it was last seen) plus stated assumptions (``unseen_robot_accel_mps2``,
        ``unseen_robot_speed_mps``, ``unseen_guard_latency_s``).  Its plausible
        area at time ``tau`` after it was last seen is a disc: centre = last
        estimate moved at its last velocity; radius = robot radius + deviation
        min(0.5 a tau^2, (v_max + |v_last|) tau, max_reach).  Our footprint is
        rolled along the route we are following at a candidate speed cap: we
        keep that speed for the latency plus one control period, then brake at
        ``max_decel_mps2``; every position of that stopping envelope, at the time
        we would be there, must clear the disc by ``unseen_guard_margin_m``.
        Options, fastest first: continue; slow while progressing (largest cap
        that passes); turn to look while moving (holonomic only); a clear
        detour; otherwise stop and turn to look.  Re-evaluated every cycle, so
        an imminent conflict is answered in the same cycle.
        """
        cfg = self.cfg
        if not cfg.unseen_guard or not follow.path:
            self._look = None
            return None
        by_id = {t.track_id: t for t in robot_tracks}
        for t in moving_robots(cfg, robot_tracks, now, ignore_age=True):
            self._last_moving[t.track_id] = max(self._last_moving.get(t.track_id, -math.inf), t.t0)
        for tid in [k for k in self._last_moving if k not in by_id]:
            del self._last_moving[tid]
        for tid in [k for k, seen in self._looked.items() if tid_gone(by_id, k, seen)]:
            del self._looked[tid]
        if not hasattr(self, "_parked_ok"):
            self._parked_ok = {}
        if self._look is not None:
            # A stop-and-look in progress continues until the robot is seen,
            # forgotten, or its plausible area is clear of our stopping envelope.
            track = by_id.get(self._look["track_id"])
            if track is None and self._look.get("xy") is not None:
                # Re-detected under a NEW id at the spot we were looking at.
                lx, ly = self._look["xy"]
                near = [t for t in robot_tracks if math.hypot(t.x - lx, t.y - ly) <= 0.5
                        and now - t.last_seen < cfg.unseen_guard_after_s and not self._is_moving(t, now)]
                if near:
                    self._parked_ok[near[0].track_id] = (near[0].x, near[0].y, now)
            unseen = None if track is None else now - track.last_seen
            if track is not None and unseen < cfg.unseen_guard_after_s and not self._is_moving(track, now):
                # Looked, and it is still parked where it was: go.  Without
                # this, a robot parked beside the lane drops out of view as we
                # turn back to the route and we look again, forever
                # (stress parked_lost:stays).
                # Keyed by PLACE as well as id: a robot re-detected after a gap
                # can come back with a new track id (crossing "brakes": the look
                # loop restarted with ids 2, 3, 4 for the same parked robot).
                self._parked_ok[track.track_id] = (track.x, track.y, now)
            if track is None or unseen < cfg.unseen_guard_after_s or unseen > cfg.unseen_guard_max_age_s:
                self._remember_look_place(now)
                self._look = None
            else:
                bearing = _bearing(pose, track.x, track.y)
                if abs(bearing) <= cfg.unseen_look_half_angle_rad:
                    if self._look.get("facing_since") is None:
                        self._look["facing_since"] = now
                    elif now - self._look["facing_since"] >= 0.5:
                        self._looked[track.track_id] = track.last_seen
                        self._remember_look_place(now)
                        self._look = None
                        track = None
                if track is not None:
                    rec = self._look_record(track, unseen, bearing, "continuing look")
                    rec.update(action="stop_look", policy="risk")
                    return rec

        cands = []
        self._lost_kind = {}
        for track in robot_tracks:
            unseen = now - track.last_seen
            if unseen < cfg.unseen_guard_after_s or unseen > cfg.unseen_guard_max_age_s:
                continue
            if self._looked.get(track.track_id) == track.last_seen:
                continue
            if self._last_moving.get(track.track_id, -math.inf) >= track.last_seen - cfg.unseen_guard_recent_motion_s:
                kind = "moving"
            elif self._looked_parked_here(track, now):
                continue  # just looked: a parked robot is still there (accepted residual risk)
            elif not track.velocity_valid:
                if not cfg.unseen_guard_unknown:
                    continue
                kind = "unknown"
            elif cfg.unseen_guard_parked:
                kind = "parked"
            else:
                continue
            self._lost_kind[track.track_id] = kind
            cands.append(track)
        if not cands:
            return None
        rest, _ = remaining_path(follow.path, pose.x, pose.y)
        path = [(pose.x, pose.y)] + [tuple(p) for p in rest[1:]]
        v_now = self.own_speed()
        options = []
        envs = []
        best = None
        for frac in cfg.unseen_guard_speed_fractions:
            cap = cfg.max_speed_mps * frac
            ok, worst, info = self._lost_envelope_clear(path, pose, v_now, cap, cands, now)
            options.append({"name": "continue" if frac >= 1.0 else f"slow {cap:.2f} m/s", "cap_mps": round(cap, 3),
                            "worst_margin_m": round(worst, 3), "ok": ok, "track_id": info.get("track_id")})
            if ok and best is None:
                best = (frac, cap, worst, info)
            envs.append((frac, cap, worst, info))
        exposed = None
        if best is None and envs and not envs[0][3].get("inside"):
            # Nothing keeps a positive margin.  If the robot could reach us even
            # if we brake now, stopping is not safer: keep the fastest speed that
            # is never closer to it than holding would be at the same instant.
            _, hold_worst, hold_info = self._lost_envelope_clear(path, pose, v_now, 0.0, cands, now)
            options.append({"name": "hold (brake now)", "cap_mps": 0.0, "worst_margin_m": round(hold_worst, 3),
                            "ok": hold_worst >= 0.0, "track_id": hold_info.get("track_id")})
            if hold_worst < 0.0:
                for frac, cap, worst, info in envs:
                    if self._no_worse_than_holding(info["env"], hold_info["env"], cands, now):
                        exposed = (frac, cap, worst, info, hold_worst)
                        break
        worst_info = min((o for o in options), key=lambda o: o["worst_margin_m"])
        tid = (best[3] if best else {}).get("track_id") or worst_info.get("track_id") or cands[0].track_id
        track = by_id[tid]
        unseen = now - track.last_seen
        bearing = _bearing(pose, track.x, track.y)
        rec = self._look_record(track, unseen, bearing, "")
        rec.update(policy="risk", options=options, regions=self._lost_regions(cands, now),
                   envelope=None, latency_s=cfg.unseen_guard_latency_s,
                   assumed_accel_mps2=cfg.unseen_robot_accel_mps2, assumed_speed_mps=cfg.unseen_robot_speed_mps)
        if best is not None and best[0] >= 1.0:
            rec.update(action="continue", speed_cap_mps=None, omega_radps=0.0,
                       why=f"its plausible area stays {best[2]:.2f} m clear of our stopping envelope",
                       envelope=best[3].get("envelope"))
            return rec
        if best is not None:
            rec.update(action="slow", speed_cap_mps=round(best[1], 3),
                       why=(f"full speed would bring our stopping envelope within "
                            f"{options[0]['worst_margin_m']:.2f} m of where it could be; "
                            f"{best[1]:.2f} m/s keeps {best[2]:.2f} m"),
                       envelope=best[3].get("envelope"))
            if self.drive_profile == "holonomic" and abs(bearing) > cfg.unseen_look_half_angle_rad:
                rec.update(action="look_moving")   # omega from _look_record: turn toward it while translating
            else:
                rec["omega_radps"] = 0.0
            return rec
        if exposed is not None:
            frac, cap, worst, info, hold_worst = exposed
            rec.update(action="continue" if frac >= 1.0 else "slow",
                       speed_cap_mps=None if frac >= 1.0 else round(cap, 3), omega_radps=0.0, exposed=True,
                       why=(f"it could reach us even if we brake now (holding margin {hold_worst:.2f} m); "
                            f"{cap:.2f} m/s is never closer to it than stopping"),
                       envelope=info.get("envelope"))
            if frac < 1.0 and self.drive_profile == "holonomic" and abs(bearing) > cfg.unseen_look_half_angle_rad:
                rec.update(action="look_moving", omega_radps=self._look_record(track, unseen, bearing, "")["omega_radps"])
            return rec
        # nothing on this route is safe: a clear detour, or stop and look
        if active is not None and selected is not None and obstacles is not None:
            det = self._lost_detour(pose, selected, obstacles, cands, now, v_now)
            if det is not None:
                rec.update(action="detour", detour_path=det["path"], speed_cap_mps=det["cap"], omega_radps=0.0,
                           why=f"route around where it could be keeps {det['margin']:.2f} m",
                           envelope=det.get("envelope"))
                return rec
        self._look = {"track_id": track.track_id, "facing_since": None, "xy": (track.x, track.y)}
        rec.update(action="stop_look",
                   why=(f"even {cfg.max_speed_mps * min(cfg.unseen_guard_speed_fractions):.2f} m/s would bring our "
                        f"stopping envelope within {worst_info['worst_margin_m']:.2f} m of where it could be; "
                        "no clear detour"))
        return rec

    def _remember_look_place(self, now: float) -> None:
        """A look just ended, however it ended (re-detected, faced the spot
        for 0.5 s without a detection, or the track aged out).  Remember the
        PLACE: the robot can come back under a new track id after dropped
        detections, and looking again there would loop (stress degraded:all,
        final seed 302 of the shove/lost-robot round: nine looks and a
        timeout).  A robot that comes back MOVING is still guarded: kind
        "moving" is checked before this memory."""
        look = self._look or {}
        if look.get("xy") is not None:
            self._parked_ok[("looked", look.get("track_id"))] = (look["xy"][0], look["xy"][1], now)

    def _looked_parked_here(self, track, now: float) -> bool:
        """Did a look within ``unseen_guard_parked_recheck_s`` find a parked
        robot at (about) this track's position?  Any track id."""
        if not self.cfg.unseen_guard_parked:
            return False
        win = self.cfg.unseen_guard_parked_recheck_s
        self._parked_ok = {k: v for k, v in self._parked_ok.items() if now - v[2] <= win}
        return any(math.hypot(track.x - x, track.y - y) <= 0.25 for x, y, _ in self._parked_ok.values())

    def _is_moving(self, track, now: float) -> bool:
        return any(r.track_id == track.track_id for r in moving_robots(self.cfg, [track], now, ignore_age=True))

    def _lost_disc(self, track, tau: float) -> Tuple[float, float, float]:
        cfg = self.cfg
        kind = getattr(self, "_lost_kind", {}).get(track.track_id, "moving")
        if kind == "unknown":
            # Seen too briefly for a velocity: it may already be moving at up
            # to the assumed top speed, in any direction.
            dev = min(cfg.unseen_robot_speed_mps * tau, cfg.unseen_guard_max_reach_m)
            return track.x, track.y, robot_radius(track, cfg) + dev
        vx, vy = (track.vx, track.vy) if (track.velocity_valid and kind == "moving") else (0.0, 0.0)
        v0 = math.hypot(vx, vy)
        dev = min(0.5 * cfg.unseen_robot_accel_mps2 * tau * tau, (cfg.unseen_robot_speed_mps + v0) * tau,
                  cfg.unseen_guard_max_reach_m)
        return track.x + vx * tau, track.y + vy * tau, robot_radius(track, cfg) + dev

    def _lost_regions(self, cands, now: float) -> List[Dict[str, Any]]:
        out = []
        for t in cands:
            base = now - t.last_seen + self.cfg.unseen_guard_latency_s
            discs = []
            for h in (0.0, 0.5, 1.0):
                x, y, r = self._lost_disc(t, base + h)
                discs.append([round(x, 3), round(y, 3), round(r, 3), h])
            out.append({"track_id": t.track_id, "last_xy": [round(t.x, 3), round(t.y, 3)],
                        "unseen_s": round(now - t.last_seen, 3), "discs": discs})
        return out

    def _envelope(self, path, v0: float, cap: float) -> List[Tuple[float, float, float]]:
        """(t, x, y) of our footprint if we keep ``cap`` (reached at the accel /
        decel limits) for latency + one control period, then brake to a stop."""
        cfg = self.cfg
        hold = cfg.unseen_guard_latency_s + 0.1
        dt = 0.05
        pts = list(path)
        seg_i, sx, sy = 0, pts[0][0], pts[0][1]
        out = [(0.0, sx, sy)]
        t, v = 0.0, v0
        while t < 5.0:
            if t < hold:
                v = min(cap, v + cfg.max_accel_mps2 * dt) if v < cap else max(cap, v - cfg.max_decel_mps2 * dt)
            else:
                v = max(0.0, v - cfg.max_decel_mps2 * dt)
            step = v * dt
            while step > 1e-9 and seg_i < len(pts) - 1:
                bx, by = pts[seg_i + 1]
                d = math.hypot(bx - sx, by - sy)
                if d <= step:
                    sx, sy, step = bx, by, step - d
                    seg_i += 1
                else:
                    sx += (bx - sx) * step / d
                    sy += (by - sy) * step / d
                    step = 0.0
            t += dt
            out.append((t, sx, sy))
            if t >= hold and v <= 0.0:
                break
        return out

    def _lost_envelope_clear(self, path, pose, v0: float, cap: float, cands, now: float):
        """Does our stopping envelope at ``cap`` keep clear of every lost robot's
        plausible area at the time we would be there?  Returns (ok, worst margin,
        info).  If we are ALREADY inside an area (it could be next to us), the
        only acceptable motion is one that never closes on its centre."""
        cfg = self.cfg
        env = self._envelope(path, v0, cap)
        need = cfg.own_robot_radius_m + cfg.unseen_guard_margin_m
        worst, worst_tid = math.inf, None
        for t in cands:
            base = now - t.last_seen + cfg.unseen_guard_latency_s
            x0, y0, r0 = self._lost_disc(t, base)
            inside = math.hypot(pose.x - x0, pose.y - y0) - r0 - need < 0.0
            prev = None
            for tt, x, y in env:
                cx, cy, r = self._lost_disc(t, base + tt)
                d = math.hypot(x - cx, y - cy)
                if inside:
                    gap = 0.0 if prev is None or d >= prev - 1e-3 else -1.0
                    prev = d
                else:
                    gap = d - r - need
                if gap < worst:
                    worst, worst_tid = gap, t.track_id
        return worst >= 0.0, worst, {"track_id": worst_tid, "inside": inside_any(self, pose, cands, now, need),
                                     "env": env,
                                     "envelope": [[round(tt, 2), round(x, 3), round(y, 3)] for tt, x, y in env[::2]]}

    def _gap_series(self, env, cands, now: float, n: int) -> List[float]:
        """Worst gap to any lost robot's plausible area at each envelope sample;
        the envelope is held at its final (stopped) position out to ``n`` samples."""
        cfg = self.cfg
        need = cfg.own_robot_radius_m + cfg.unseen_guard_margin_m
        out = []
        for k in range(n):
            tt, x, y = env[min(k, len(env) - 1)]
            tt = k * 0.05
            g = math.inf
            for t in cands:
                cx, cy, r = self._lost_disc(t, now - t.last_seen + cfg.unseen_guard_latency_s + tt)
                g = min(g, math.hypot(x - cx, y - cy) - r - need)
            out.append(g)
        return out

    def _no_worse_than_holding(self, opt_env, hold_env, cands, now: float) -> bool:
        """Where moving leaves us exposed to a lost robot's plausible area, is
        braking now any safer at the same instant?  True when, at every time
        sample, the moving envelope's gap is >= min(0, the holding gap): i.e.
        the robot could reach us whether we stop or not, and moving never puts
        us closer to it than stopping would."""
        n = max(len(opt_env), len(hold_env))
        go = self._gap_series(opt_env, cands, now, n)
        gh = self._gap_series(hold_env, cands, now, n)
        return all(a >= min(0.0, b) - 0.02 for a, b in zip(go, gh))

    def _lost_detour(self, pose, selected, obstacles, cands, now: float, v0: float) -> Optional[Dict[str, Any]]:
        """A route around the lost robots' plausible areas one second ahead."""
        cfg = self.cfg
        extra = []
        for t in cands:
            x, y, r = self._lost_disc(t, now - t.last_seen + cfg.unseen_guard_latency_s + 1.0)
            extra.append(CircleObstacle(x, y, r + cfg.unseen_guard_margin_m, t.track_id, "lost"))
        result = self._grid_plan((pose.x, pose.y), (selected.x, selected.y), list(obstacles) + extra,
                                   kind=selected.kind, goal_tolerance_m=selected.tolerance_m, max_expansions=cfg.max_expansions,
                                   purpose="lost_detour")
        if not result.ok:
            return None
        path = [(pose.x, pose.y)] + [tuple(p) for p in result.path[1:]]
        for frac in cfg.unseen_guard_speed_fractions:
            cap = cfg.max_speed_mps * frac
            ok, worst, info = self._lost_envelope_clear(path, pose, v0, cap, cands, now)
            if ok:
                return {"path": list(result.path), "cap": round(cap, 3), "margin": worst,
                        "envelope": info.get("envelope")}
        return None

    def _stale_look(self, pose, robot_tracks: Sequence[Track], now: float) -> Optional[Dict[str, Any]]:
        """While stopped for no_route: turn toward the remembered robot we
        have not seen for longest (within camera range), so the world
        model's in-view clearing can confirm or drop it.  Rotation only."""
        cfg = self.cfg
        best = None
        for t in robot_tracks:
            unseen = now - t.last_seen
            if unseen < cfg.unseen_guard_after_s:
                continue
            if math.hypot(t.x - pose.x, t.y - pose.y) > cfg.no_route_look_range_m:
                continue
            bearing = _bearing(pose, t.x, t.y)
            if abs(bearing) <= cfg.unseen_look_half_angle_rad:
                continue  # already looking at it
            if best is None or unseen > best[0]:
                best = (unseen, t, bearing)
        if best is None:
            return None
        return self._look_record(best[1], best[0], best[2], "no route: checking a remembered blocker")

    def _look_record(self, track, unseen: float, bearing: float, why: str) -> Dict[str, Any]:
        cfg = self.cfg
        omega = 0.0
        if abs(bearing) > cfg.unseen_look_half_angle_rad:
            omega = math.copysign(min(cfg.max_omega_radps, max(0.3, 2.0 * abs(bearing))), bearing)
        return {"track_id": track.track_id, "last_xy": [round(track.x, 3), round(track.y, 3)],
                "unseen_s": round(unseen, 3),
                "last_seen_as": getattr(self, "_lost_kind", {}).get(track.track_id, "moving"),
                "reach_m": round(min(cfg.unseen_robot_speed_mps * unseen, cfg.unseen_guard_max_reach_m), 3),
                "bearing_rad": round(bearing, 3), "omega_radps": omega, "why": why}

    # -- obstacles -----------------------------------------------------------

    def obstacles(self, robot_tracks: Sequence[Track], now: float,
                  exclude_moving: bool = False, own: Optional[Point] = None) -> List[CircleObstacle]:
        """Every robot, grown for staleness and swept along its prediction.

        ``exclude_moving``: leave out robots the timing-aware crossing check
        handles (moving, fresh estimate) -- see :mod:`crossing`.

        ``own``: our position.  Staleness growth ("it may have moved") is
        capped so the circle never grows into the clearance we need where we
        stand: a robot that had moved into us would be in contact, not
        hidden.  Without the cap, a robot that left a narrow camera's view
        while we turned to drive around it grew until every route was
        ``start_in_collision`` or ``path_obstructed`` at our own position.
        """
        cfg = self.cfg
        circles: List[CircleObstacle] = []
        skip = {r.track_id for r in moving_robots(cfg, robot_tracks, now)} if exclude_moving else set()
        for track in robot_tracks:
            if track.track_id in skip:
                continue
            staleness = max(0.0, now - track.last_seen)
            growth = min(staleness * cfg.stale_robot_growth_mps, cfg.max_stale_growth_m)
            x, y = track.x, track.y
            if own is not None and growth > 0.0:
                # Never grow into the clearance we need where we stand now:
                # otherwise our own position "obstructs" every route.
                room = (math.hypot(own[0] - x, own[1] - y) - robot_radius(track, cfg)
                        - cfg.own_robot_radius_m - cfg.safety_margin_m)
                growth = max(0.0, min(growth, room))
            radius = robot_radius(track, cfg) + growth
            kind = "stale" if growth > 0.05 else "observed"
            if track.velocity_valid:
                # Bring the track to the present (bounded), then sweep forward.
                lead = min(staleness, cfg.prediction_horizon_s)
                x, y = track.x + track.vx * lead, track.y + track.vy * lead
            circles.append(CircleObstacle(x, y, radius, track.track_id, kind))
            if track.velocity_valid and cfg.prediction_steps > 0:
                for k in range(1, cfg.prediction_steps + 1):
                    t = cfg.prediction_horizon_s * k / cfg.prediction_steps
                    circles.append(CircleObstacle(
                        x + track.vx * t, y + track.vy * t, radius, track.track_id, "predicted"))
        return circles

    def physical_obstacles(self, robot_tracks: Sequence[Track], now: float) -> List[CircleObstacle]:
        """Every robot where it was last actually seen: no staleness growth,
        no lead to the present, no predicted sweep.  The planner's refusal to
        start from inside an obstacle is judged on these (a real overlap or a
        sensor error), never on a prediction over our own position.

        A robot only ever seen cut by the image edge has a wide extent that
        bounds where it could be, not where it is; its measured visible
        surface point is the physical evidence (parked run, seed 2: a
        side-clipped robot 0.44 m from our bumper froze the rover at its
        start).  Planning still keeps clear of the wide extent.
        """
        out = []
        for t in robot_tracks:
            if getattr(t, "extent_partial", False) and t.visible_x is not None and t.visible_y is not None:
                out.append(CircleObstacle(t.visible_x, t.visible_y, 0.0, t.track_id, "observed"))
            else:
                out.append(CircleObstacle(t.x, t.y, robot_radius(t, self.cfg), t.track_id, "observed"))
        return out

    def _grid_plan(self, start, goal, obstacles, *, purpose, kind=None, **kw) -> PlanResult:
        budget = self.last_decision.get("route_budget")
        remaining = self._route_deadline - self.clock()
        if remaining <= 0.0:
            if budget is not None:
                budget["deferred"].append(purpose)
            return PlanResult(False, reason="planning_budget_exceeded")
        kw["deadline_s"] = min(remaining, kw.get("deadline_s", self.cfg.max_plan_time_s))
        kw.setdefault("start_obstacles", getattr(self, "_start_obstacles", None))
        if kind == "search_point":
            kw.setdefault("escape_ratio", self.cfg.search_escape_min_outward_ratio)
        result = self.planner.plan(start, goal, obstacles, **kw)
        self.plans_total += 1
        self.plan_times_s.append(result.plan_time_s)
        if budget is not None:
            budget["calls"] += 1
            budget["grid_ms"] += result.plan_time_s * 1000.0
        return result

    def moving_now(self, robot_tracks: Sequence[Track], now: float) -> List[CircleObstacle]:
        """Moving robots at their current estimated position (no sweep)."""
        out = []
        for r in moving_robots(self.cfg, robot_tracks, now):
            x, y = r.at(now)
            out.append(CircleObstacle(x, y, r.radius_m, r.track_id, "moving"))
        return out

    def _detour_path(self, pose, target, obstacles, robot_tracks, now) -> Optional[List[Point]]:
        """A route that avoids the moving robots' swept positions (the old,
        time-unaware rule) -- a candidate the crossing check then times."""
        swept = list(obstacles) + [o for o in self.obstacles(robot_tracks, now)
                                   if o.track_id in {r.track_id for r in moving_robots(self.cfg, robot_tracks, now)}]
        result = self._grid_plan((pose.x, pose.y), (target.x, target.y), swept,
                                   goal_tolerance_m=target.tolerance_m, max_expansions=self.cfg.max_expansions,
                                   purpose="crossing_detour")
        return list(result.path) if result.ok else None

    # -- candidates ----------------------------------------------------------

    def _candidates(self, pose, fuel_tracks: Sequence[Track]) -> List[Candidate]:
        cfg = self.cfg
        if self.goal is not None:
            g = self.goal
            c = Candidate(f"goal:{g.name}", "goal", g.x, g.y, final_heading=g.theta,
                          tolerance_m=g.tolerance_m)
            c.distance_m = math.hypot(g.x - pose.x, g.y - pose.y)
            c.desirability = 0.0
            return [c]

        candidates: List[Candidate] = []
        density = fuel_density(fuel_tracks, cfg.pocket_cell_m)
        for cluster in cluster_fuel(fuel_tracks, cfg.cluster_radius_m):
            weights = [max(t.confidence, 1e-6) for t in cluster]
            total = sum(weights)
            x = sum(t.x * w for t, w in zip(cluster, weights)) / total
            y = sum(t.y * w for t, w in zip(cluster, weights)) / total
            ids = sorted(t.track_id for t in cluster)
            count = max(1, pocket_count(density, cfg.pocket_cell_m, x, y, cfg.cluster_radius_m))
            c = Candidate("fuel:" + ",".join(map(str, ids)), "fuel_pocket", x, y,
                          count=count, track_ids=ids,
                          tolerance_m=cfg.arrive_tolerance_m)
            c.mean_confidence = sum(t.confidence for t in cluster) / len(cluster)
            c.distance_m = math.hypot(x - pose.x, y - pose.y)
            c.heading_error_rad = abs(wrap_angle(math.atan2(y - pose.y, x - pose.x) - pose.theta))
            # Desirability: NO obstacle terms.  Feasibility is separate.
            c.terms = {
                "density": cfg.weight_density * (count - 1),
                "freshness": cfg.weight_freshness * c.mean_confidence,
                "distance": -cfg.weight_distance * c.distance_m,
                "heading": -cfg.weight_heading * c.heading_error_rad,
            }
            c.desirability = sum(c.terms.values())
            if not self.geometry.contains(x, y, cfg.wall_margin_m):
                c.rejected = "too_close_to_wall"
            elif float(self.geometry.static_distance(x, y)) < 0.0:
                c.rejected = "inside_static_structure"
            elif c.distance_m > cfg.max_target_distance_m:
                c.rejected = "too_far"
            candidates.append(c)
            self.last_pockets.append(FuelPocket(
                x=x, y=y, count=c.count, mean_confidence=c.mean_confidence,
                distance_m=c.distance_m, heading_error_rad=c.heading_error_rad,
                path_clearance_m=math.inf, blocked=False, score=c.desirability, track_ids=ids,
            ))
        candidates.sort(key=lambda c: c.desirability, reverse=True)
        self.last_pockets.sort(key=lambda p: p.score, reverse=True)
        return candidates

    def _central_search(self, pose, now):
        config = self.cfg.collection
        options = []
        for i, (x,y) in enumerate(config.search_regions):
            distance = math.hypot(x-pose.x, y-pose.y)
            if distance < max(.65, self.cfg.arrive_tolerance_m):
                self.search_visits[i] = now
                self.search_density.pop(i,None)
                continue
            age = now - self.search_visits.get(i, -math.inf)
            penalty = max(0., config.search_memory_s-age)
            c = Candidate(f"neutral:{i}", "search_point", x, y,
                          final_heading=math.atan2(y-pose.y,x-pose.x),
                          tolerance_m=self.cfg.arrive_tolerance_m)
            if config.refine:
                # Scan an older neighboring sector during travel. Keep the
                # endpoint fixed and let the regular unseen guard veto it.
                unseen = now - self.search_seen.get(i, -math.inf)
                penalty += max(0., 3. - unseen)
                choices = [(now-self.search_seen.get(j,-math.inf),math.atan2(v-y,u-x))
                           for j,(u,v) in enumerate(config.search_regions)
                           if i != j and abs(wrap_angle(math.atan2(v-y,u-x)-c.final_heading)) < .9]
                if choices:
                    c.final_heading = max(choices)[1]
            # Java replaces its child at a one-degree change. Keep the
            # camera bearing fixed through a committed search leg.
            if config.trajectory and self.active and self.active.target.key == c.key:
                c.final_heading = self.active.target.final_heading
            c.distance_m = distance
            seen,count = self.search_density.get(i, (now,0.))
            density = min(count,6.)*math.exp(-max(0.,now-seen)/config.search_memory_s)
            bearing = math.atan2(y-pose.y,x-pose.x)
            turn = abs(wrap_angle(bearing-pose.theta))
            c.desirability = density-distance-penalty-.35*turn
            c.terms = dict(density=density,travel=-distance,revisit=-penalty,turn=-.35*turn)
            options.append(c)
        return options

    def _remember_target(self, candidates: List[Candidate], now: float) -> None:
        """Bounded object permanence for the COMMITTED fuel target."""
        active = self.active
        if self.goal is not None or active is None or active.target.kind != "fuel_pocket":
            return
        if self._match_current(candidates) is not None:
            self._target_seen = now
            return
        unseen = now - self._target_seen
        if unseen > self.cfg.target_memory_s:
            return
        old = active.target
        remembered = Candidate(old.key, old.kind, old.x, old.y, count=old.count,
                               track_ids=list(old.track_ids), tolerance_m=old.tolerance_m)
        remembered.desirability = old.desirability
        remembered.terms = dict(old.terms, remembered_unseen_s=unseen)
        remembered.distance_m = old.distance_m
        candidates.append(remembered)

    def _match_current(self, candidates: Sequence[Candidate]) -> Optional[Candidate]:
        if self.active is None:
            return None
        current = self.active.target
        for c in candidates:
            if c.kind != current.kind or c.rejected:
                continue
            if c.key == current.key:
                return c
            if not current.sweep and not c.sweep and c.kind == "fuel_pocket" and (
                set(c.track_ids) & set(current.track_ids)
                or math.hypot(c.x - current.x, c.y - current.y) <= self.cfg.cluster_radius_m
            ):
                return c
        return None

    # -- feasibility, hysteresis, replanning -------------------------------

    def _plan_to(self, pose, c: Candidate, obstacles, budget_left: float) -> PlanResult:
        if c.sweep and c.sweep["wall"]:
            # Only a direct, checked pass. Retain the full rotational radius,
            # wall buffer and normal robot/structure clearance.
            start, end = (pose.x, pose.y), (c.x, c.y)
            safe = self._wall_leg(start, end, obstacles)
            self.plans_total += 1
            result = PlanResult(safe, [start,end] if safe else [], reason="" if safe else "wall_clearance",
                                length_m=math.dist(start,end))
        else:
            result = self._grid_plan(
                (pose.x, pose.y), (c.x, c.y), obstacles, kind=c.kind, purpose=c.kind,
                goal_tolerance_m=0. if c.sweep else c.tolerance_m,
                max_expansions=self.cfg.max_expansions,
                deadline_s=max(budget_left, 0.0),
            )
        c.planned = True
        c.feasible = result.ok
        if result.ok:
            c.path_length_m = result.length_m
            c.detour_m = max(0.0, result.length_m - c.distance_m)
            c.score = c.desirability - self.cfg.weight_distance * c.detour_m
        else:
            c.rejected = f"no_route:{result.reason}"
        return result

    def _wall_leg(self, start, end, obstacles):
        # For a straight segment in a rectangular field the minimum wall
        # clearance occurs at an endpoint. If already inside the extra wall
        # buffer, only recover outwards. The full rotational disc always fits.
        radius = self.cfg.own_robot_radius_m
        if not self.geometry.contains(*start, radius):
            return False
        if not self.geometry.contains(*end, radius + self.planner.wall_extra):
            return False
        t = np.linspace(0., 1., max(2, math.ceil(math.dist(start,end)/.025)+1))
        x,y = (a+(b-a)*t for a,b in zip(start,end))
        if self.geometry.navgrid is not None and np.any(self.geometry.navgrid.blocked_at(x,y)):
            return False
        clearance = self.geometry.blocking_distance(x,y,self.planner.passable_terrain)
        for o in obstacles:
            clearance = np.minimum(clearance,np.hypot(x-o.x,y-o.y)-o.radius_m)
        return float(np.min(clearance)) >= self.planner.required_clearance

    def _path_still_valid(self, pose, obstacles) -> Tuple[bool, str]:
        active = self.active
        if active is None:
            return False, "no_plan"
        if active.target.sweep and active.target.sweep["wall"]:
            safe = self._wall_leg((pose.x,pose.y),active.path[-1],obstacles)
            return safe, "" if safe else "path_obstructed(wall)"
        rest, _ = remaining_path(active.path, pose.x, pose.y)
        path = [(pose.x, pose.y)] + rest
        # Tolerate shrinking into half the margin (predictions jitter) but
        # never toward contact.
        floor = self.cfg.own_robot_radius_m + 0.5 * self.cfg.safety_margin_m
        # "Pinned" is judged against where robots ARE (observed / stale),
        # never against predicted copies: in swept mode those routinely
        # cover our position, and relaxing the check there kept routes that
        # skim the predictions valid (crossing_scenarios clears/swept).
        start_clear = float(self.planner.clearance_at(
            pose.x, pose.y, [o for o in obstacles if o.kind != "predicted"]))
        while len(path) >= 2 and math.hypot(path[1][0] - path[0][0], path[1][1] - path[0][1]) < 1e-3:
            path.pop(1)  # the projection onto the path duplicates our position
        if start_clear < floor and len(path) >= 3:
            # We are already inside the margin (something stopped or parked
            # against us).  The ESCAPE LEG only has to keep -- never lose --
            # the clearance we have (holding it to the normal floor made every
            # escape plan "obstructed" on the next cycle); everything after
            # it is held to the normal floor.
            leg = self.planner.segment_clearance(path[0], path[1], obstacles)
            if leg < start_clear - 0.02:
                return False, f"path_obstructed(escape leg {leg:.2f} m)"
            # The planner's escape leg may end still inside the margin; from
            # there on the path must not get any closer than that point.
            leg_end = float(self.planner.clearance_at(path[1][0], path[1][1], obstacles))
            floor = min(floor, leg_end - 0.02)
            clearance = self.planner.path_clearance(path[1:], obstacles)
        else:
            clearance = self.planner.path_clearance(path, obstacles)
        if clearance < floor:
            return False, f"path_obstructed(clearance {clearance:.2f} m)"
        return True, ""

    def _select(self, pose, candidates: List[Candidate], obstacles, now: float):
        cfg = self.cfg
        current = self._match_current(candidates)
        valid, invalid_why = self._path_still_valid(pose, obstacles) if current else (False, "")
        if current is not None and current.kind == "fuel_pocket":
            # The pocket's centroid moves as tracks update; follow it.
            moved = math.hypot(current.x - self.active.target.x, current.y - self.active.target.y)
            if moved > max(0.25, current.tolerance_m):
                valid, invalid_why = False, f"target_moved({moved:.2f} m)"

        since_plan = now - self._last_plan_time
        if current is not None and valid:
            if since_plan < cfg.replan_period_s:
                # Hold: nothing invalidated the plan.
                current.selected = True
                current.feasible = True
                for c in candidates:
                    if c is not current and not c.rejected:
                        c.rejected = "not_evaluated:holding_current_target"
                self.active.target = current
                return current, ""
            replan_reason = "periodic"
        elif current is None:
            replan_reason = "target_lost" if self.active is not None else "no_plan"
        else:
            replan_reason = invalid_why
            if since_plan < cfg.min_replan_interval_s and invalid_why.startswith("target_moved"):
                current.selected = True
                self.active.target = current
                return current, ""

        self.replans[replan_reason.split("(")[0]] = self.replans.get(replan_reason.split("(")[0], 0) + 1
        started = self.clock()
        best: Optional[Candidate] = None
        best_result: Optional[PlanResult] = None
        current_result: Optional[PlanResult] = None
        planned = 0
        ordered = sorted(candidates, key=lambda c: (c is not current, -c.desirability))
        for c in ordered:
            if c.rejected:
                continue
            if planned >= cfg.max_candidates_planned:
                c.rejected = "not_planned:candidate_limit"
                continue
            budget_left = min(self._route_deadline, started + cfg.max_plan_time_s) - self.clock()
            if budget_left <= 0:
                c.rejected = "not_planned:planning_time_budget"
                self.last_decision["route_budget"]["deferred"].append(c.kind)
                continue
            result = self._plan_to(pose, c, obstacles, budget_left)
            planned += 1
            if not result.ok:
                continue
            if c is current:
                current_result = result
            if best is None or (c.score or 0.0) > (best.score or 0.0):
                best, best_result = c, result

        # Hysteresis: keep the current target unless the best one is clearly
        # better AND we have held the current one long enough.
        if current_result is not None and best is not None and best is not current:
            held = now - self._target_since
            if held < cfg.target_min_dwell_s or (best.score or 0) < (current.score or 0) + cfg.target_switch_margin:
                best.rejected = (
                    f"hysteresis:kept_current(margin {((best.score or 0) - (current.score or 0)):.2f}"
                    f" < {cfg.target_switch_margin}, held {held:.2f}s)"
                )
                best = current
                best_result = current_result

        # A periodic refresh can be deferred only for an identical target
        # whose existing path passed this tick's clearance checks. Leave
        # _last_plan_time unchanged so we retry on the next tick.
        if (best is None and valid and current is not None
                and current.rejected in ("not_planned:planning_time_budget",
                                         "no_route:planning_budget_exceeded", "no_route:planning_timeout")
                and (current.key, current.x, current.y, current.final_heading) ==
                    (self.active.target.key, self.active.target.x, self.active.target.y,
                     self.active.target.final_heading)):
            current.selected = current.feasible = True
            current.rejected = ""
            self.last_route_hysteresis = {"kept_plan_id": self.active.plan_id,
                                          "why": "periodic refresh deferred by route deadline"}
            return current, replan_reason

        self._last_plan_time = now
        if best is None:
            self.active = None
            return None, replan_reason
        self.last_route_hysteresis = None
        if (replan_reason == "periodic" and self.active is not None and valid
                and self.active.target.key == best.key and best_result is not None):
            rest, _ = remaining_path(self.active.path, pose.x, pose.y)
            # Compared as travel cost (== length on flat floor; slow terrain
            # weighted by cruise/limit), the same measure A* minimised.
            current_left = (self.planner.path_cost([(pose.x, pose.y)] + list(rest[1:]))
                            if len(rest) > 1 else 0.0)
            new_len = self.planner.path_cost(best_result.path)
            committed = now - self._obstruction_replan_time < cfg.route_commit_after_obstruction_s
            crossing_detour = self.crossing is not None and self.crossing.maneuver == "detour"
            if crossing_detour:
                committed = True
            if committed or new_len > current_left - cfg.route_switch_margin_m:
                # The current route is still clear and the new one is not
                # clearly shorter: keep following the same path (same plan id).
                self.last_route_hysteresis = {
                    "kept_plan_id": self.active.plan_id, "current_left_m": round(current_left, 3),
                    "candidate_m": round(new_len, 3), "margin_m": cfg.route_switch_margin_m,
                    "why": ("keeping the crossing detour while the robot is still moving" if crossing_detour
                            else "committed after obstruction" if committed else "new route not clearly shorter"),
                }
                best.selected = True
                for c in candidates:
                    if c is not best and c.feasible and not c.rejected:
                        c.rejected = "lower_score"
                self.active.target = best
                return best, replan_reason
        for c in candidates:
            if c is not best and c.feasible and not c.rejected:
                c.rejected = "lower_score"
        best.selected = True
        if self.active is None or self.active.target.key != best.key:
            self._target_since = now
            self._target_seen = now
        self.active = ActivePlan(self._next_plan_id, best, list(best_result.path), now, best_result)
        self._next_plan_id += 1
        if self.crossing is not None and self.crossing.maneuver == "detour":
            self.crossing.maneuver = "continue"  # a new route replaces the detour
        if replan_reason.startswith("path_obstructed"):
            self._obstruction_replan_time = now
        return best, replan_reason

    # -- no target -----------------------------------------------------------

    def _stage_motion(self, pose, candidates, obstacles, now) -> Optional[DesiredMotion]:
        """Drive to a clear point near the best fuel a robot blocks, or None.

        The staging point is the planner's own nearest free cell within
        ``stage_near_blocked_fuel_m`` of the fuel (full clearance, same
        follower); the heading faces the fuel so the camera keeps watching
        the robot that blocks it.  None when staging is off, nothing is
        goal_blocked, no such point exists, or it is not at least
        ``stage_min_progress_m`` closer to the fuel than we are.
        """
        cfg = self.cfg
        reach = cfg.stage_near_blocked_fuel_m
        if reach <= 0.0 or self.goal is not None:
            return None
        blocked = [c for c in candidates
                   if c.kind == "fuel_pocket" and c.rejected.endswith("goal_blocked")]
        if not blocked:
            return None
        fuel = max(blocked, key=lambda c: c.desirability)
        here = math.hypot(fuel.x - pose.x, fuel.y - pose.y)
        started = self.clock()
        result = self._grid_plan((pose.x, pose.y), (fuel.x, fuel.y), obstacles, kind="search_point",
                                 goal_tolerance_m=reach, max_expansions=cfg.max_expansions,
                                 purpose="stage")
        decision = self.last_decision
        decision["planning_ms"] = decision.get("planning_ms", 0.0) + (self.clock() - started) * 1000.0
        if not result.ok or not result.path:
            return None
        end = result.path[-1]
        if math.hypot(fuel.x - end[0], fuel.y - end[1]) > here - cfg.stage_min_progress_m:
            return None
        stage = Candidate(f"stage:{fuel.key}", "search_point", end[0], end[1],
                          final_heading=math.atan2(fuel.y - end[1], fuel.x - end[0]),
                          tolerance_m=cfg.arrive_tolerance_m)
        stage.selected = True
        if self.active is None or self.active.target.key != stage.key:
            self._target_since = now
        self.active = ActivePlan(self._next_plan_id, stage, list(result.path), now, result)
        self._next_plan_id += 1
        self._last_plan_time = now
        decision.setdefault("candidates", []).append(stage.as_dict())
        decision["selected"] = stage.key
        decision["plan"] = self._plan_dict(self.active)
        follow = self.follower.command(pose, self.active.path, stage.tolerance_m, stage.final_heading)
        decision["follower"] = _follow_dict(follow)
        vx, vy, omega = self._limit(follow, pose, obstacles, 0.0)
        if vx is None:
            return DesiredMotion.stopped("staging move blocked inside stopping distance", "imminent_collision")
        return DesiredMotion(vx, vy, omega,
                             reason=f"staging near blocked fuel {fuel.key} "
                                    f"({math.hypot(fuel.x - end[0], fuel.y - end[1]):.1f} m from it)",
                             target=(fuel.x, fuel.y), confidence=0.0, field_relative=follow.field_relative,
                             stamp=now, plan_id=self.active.plan_id, drive_profile=self.drive_profile)

    def _no_target(self, pose, candidates, obstacles, now) -> DesiredMotion:
        cfg = self.cfg
        moving_omega, stationary_omega = search_rotation(cfg)
        decision = self.last_decision
        reasons = sorted({c.rejected for c in candidates if c.rejected})
        if self.goal is not None:
            why = reasons[0] if reasons else "unknown"
            vp = self._viewpoint_motion(pose, candidates, obstacles, now)
            if vp is not None:
                return vp
            return DesiredMotion.stopped(f"no route to goal {self.goal.name}: {why}", "no_route")

        staged = self._stage_motion(pose, candidates, obstacles, now)
        if staged is not None:
            return staged

        point = cfg.search_point_field
        if point is not None and math.hypot(point[0] - pose.x, point[1] - pose.y) > cfg.arrive_tolerance_m:
            c = Candidate("search_point", "search_point", point[0], point[1], tolerance_m=cfg.arrive_tolerance_m)
            started = self.clock()
            result = self._plan_to(pose, c, obstacles, cfg.max_plan_time_s)
            decision["planning_ms"] += (self.clock() - started) * 1000.0
            decision["candidates"].append(c.as_dict())
            if result.ok:
                c.selected = True
                self.active = ActivePlan(self._next_plan_id, c, list(result.path), now, result)
                self._next_plan_id += 1
                self._last_plan_time = now
                decision["selected"] = c.key
                decision["plan"] = self._plan_dict(self.active)
                follow = self.follower.command(pose, self.active.path, c.tolerance_m)
                decision["follower"] = _follow_dict(follow)
                vx, vy, omega = self._limit(follow, pose, obstacles, 0.0)
                if vx is None:
                    return DesiredMotion.stopped("search move blocked inside stopping distance", "imminent_collision")
                held = ""
                if moving_omega and self.drive_profile == "holonomic":
                    omega, held = self._moving_search_omega(pose, vx, vy, follow.field_relative,
                                                            moving_omega, 0.0)
                return DesiredMotion(vx, vy, omega,
                                     reason="no reachable fuel; moving to search point" +
                                     (f" ({', '.join(reasons)})" if reasons else "") + held,
                                     target=point, confidence=0.0, field_relative=follow.field_relative,
                                     stamp=now, plan_id=self.active.plan_id, drive_profile=self.drive_profile)
            reasons.append(f"search_point:{result.reason}")

        detail = f" ({', '.join(reasons)})" if reasons else ""
        if any(r.startswith("no_route") for r in reasons):
            vp = self._viewpoint_motion(pose, candidates, obstacles, now)
            if vp is not None:
                return vp
        stationary_omega, toward = self._search_direction(pose, stationary_omega, now)
        if toward:
            detail += f" (turning toward lost robot #{toward})"
        if stationary_omega:
            close = self._robot_in_turning_reach(pose)
            if close is not None:
                return DesiredMotion.stopped(
                    f"holding heading: robot #{close[0]} {close[1]:.2f} m away is within turning reach{detail}",
                    "no_route" if any(r.startswith("no_route") or r.startswith("search_point") for r in reasons)
                    else "idle_no_target")
        if any(r.startswith("no_route") or r.startswith("search_point") for r in reasons):
            # There WAS something to go for and no way to reach it.
            if stationary_omega:
                return DesiredMotion(0.0, 0.0, stationary_omega,
                                     reason=f"no feasible route; rotating in place to search{detail}",
                                     field_relative=False, translation_inhibited=True,
                                     stop_reason="no_route", stamp=now, drive_profile=self.drive_profile)
            return DesiredMotion.stopped(f"no feasible route; stopped{detail}", "no_route")
        if stationary_omega:
            return DesiredMotion(0.0, 0.0, stationary_omega,
                                 reason=f"no fuel known; rotating in place to search{detail}",
                                 field_relative=False, translation_inhibited=True,
                                 stop_reason="searching_in_place", stamp=now, drive_profile=self.drive_profile)
        return DesiredMotion.stopped(f"no fuel known; holding (stationary search rotation disabled){detail}",
                                     "idle_no_target")

    # -- reachable viewpoint -----------------------------------------------------

    def set_cameras(self, cams, track_expiry_s: float, seen_empty_after_s: Optional[float]) -> None:
        """``cams``: (mount x, mount y, yaw, horizontal FOV) per object camera."""
        self._cams = list(cams)
        self._track_expiry_s = track_expiry_s
        self._seen_empty_after_s = seen_empty_after_s

    def line_of_sight_blocked(self, ax: float, ay: float, bx: float, by: float,
                              track_id: Optional[int] = None) -> bool:
        """Does a mapped structure or another robot block the view a->b?"""
        n = max(2, int(math.hypot(bx - ax, by - ay) / 0.05))
        xs = np.linspace(ax, bx, n)[1:-1]
        ys = np.linspace(ay, by, n)[1:-1]
        if len(xs) and float(np.min(self.planner.geometry.static_distance(xs, ys))) < 0.0:
            return True
        ctx = getattr(self, "_hold_ctx", None)
        for t in (ctx[1] if ctx else ()):
            if t.track_id == track_id:
                continue
            # A robot within 0.5 m of the target is the target's neighbour, not a screen.
            if math.hypot(t.x - bx, t.y - by) < 0.5:
                continue
            if len(xs) and float(np.min(np.hypot(xs - t.x, ys - t.y))) < self.cfg.opponent_radius_m * 0.8:
                return True
        return False

    def _can_observe(self, x: float, y: float, heading: float, px: float, py: float, tid) -> bool:
        cfg = self.cfg
        for mx, my, yaw, hfov in getattr(self, "_cams", ()) or [(0.0, 0.0, 0.0, math.radians(70.0))]:
            cx = x + mx * math.cos(heading) - my * math.sin(heading)
            cy = y + mx * math.sin(heading) + my * math.cos(heading)
            rng = math.hypot(px - cx, py - cy)
            b = abs(wrap_angle(math.atan2(py - cy, px - cx) - heading - yaw))
            if 0.5 <= rng <= cfg.viewpoint_range_m and b <= hfov / 2 - math.radians(cfg.viewpoint_edge_margin_deg) \
                    and not self.line_of_sight_blocked(cx, cy, px, py, tid):
                return True
        return False

    def _viewpoint_motion(self, pose, candidates, obstacles, now) -> Optional[DesiredMotion]:
        """No route: is it only a robot we cannot see any more?  Then compare
        waiting for its track to expire with driving somewhere we can look."""
        cfg = self.cfg
        ctx = getattr(self, "_hold_ctx", None)
        expiry = getattr(self, "_track_expiry_s", None)
        if not cfg.viewpoint_search or ctx is None or expiry is None or self._seen_empty_after_s is None:
            self._vp = None
            return None
        tracks = ctx[1]
        decision = self.last_decision
        if self.goal is not None:
            target = Candidate("goal", "goal", self.goal.x, self.goal.y, tolerance_m=self.goal.tolerance_m)
        else:
            blocked = [c for c in candidates if c.rejected.startswith("no_route")]
            if not blocked:
                return None
            target = max(blocked, key=lambda c: c.desirability)
        stale = [t for t in tracks if now - t.last_seen >= self._seen_empty_after_s]
        rec: Dict[str, Any] = {"target": target.key, "options": [], "chosen": "wait"}
        decision["viewpoint"] = rec
        started = self.clock()
        # Even a zero-length new viewpoint needs an observation interval.
        # Skip counterfactual A* when every candidate expires sooner.
        if stale and all(expiry-(now-t.last_seen) < self._seen_empty_after_s for t in stale):
            rec["why"] = "waiting for tracks to expire before a new viewpoint could clear them"
            self._vp = None
            return None
        exhausted = False
        disputed = None
        for t in sorted(stale, key=lambda t: math.hypot(t.x - pose.x, t.y - pose.y))[:3]:
            without = [o for o in obstacles if o.track_id != t.track_id]
            r = self._grid_plan((pose.x, pose.y), (target.x, target.y), without,
                                  goal_tolerance_m=target.tolerance_m, max_expansions=cfg.max_expansions,
                                  purpose="counterfactual")
            if r.ok:
                disputed = (t, r)
                break
            exhausted |= r.reason in ("planning_timeout", "planning_budget_exceeded")
        if disputed is None:
            rec["why"] = ("waiting: viewpoint search budget exhausted" if exhausted else
                          "no route even without the robots we cannot see: nothing to check")
            self._vp = None
            return None
        track, opened = disputed
        unseen = now - track.last_seen
        wait_s = max(0.0, expiry - unseen)
        rec.update(track_id=track.track_id, last_xy=[round(track.x, 3), round(track.y, 3)],
                   unseen_s=round(unseen, 2), opened_route_m=round(opened.length_m, 2))
        rec["options"].append({"name": "wait for its track to expire", "time_s": round(wait_s, 2)})
        rec["options"].append({"name": "another route", "time_s": None, "why": "none: every route is blocked"})
        if self._can_observe(pose.x, pose.y, pose.theta, track.x, track.y, track.track_id):
            rec.update(chosen="look from here",
                       why="its last position is in view from here; it clears if it stays unseen")
            decision["planning_ms"] += (self.clock() - started) * 1000.0
            return DesiredMotion.stopped(f"no route; checking robot #{track.track_id}'s last position (in view)",
                                         "no_route")
        v = cfg.max_speed_mps * 0.7
        w = max(0.3, cfg.max_omega_radps * 0.8)
        cands = []
        prev = getattr(self, "_vp", None)
        for radius in (cfg.viewpoint_range_m - 0.4, cfg.viewpoint_range_m - 1.4, 2.0):
            for k in range(24):
                a = k * math.pi / 12
                x, y = track.x + radius * math.cos(a), track.y + radius * math.sin(a)
                if not (0.0 < x < self.planner.geometry.length_m and 0.0 < y < self.planner.geometry.width_m):
                    continue
                face = math.atan2(track.y - y, track.x - x)
                if float(self.planner.clearance_at(x, y, obstacles)) < cfg.own_robot_radius_m + cfg.safety_margin_m:
                    continue
                if not self._can_observe(x, y, face, track.x, track.y, track.track_id):
                    continue
                cands.append((math.hypot(x - pose.x, y - pose.y), x, y, face))
        cands.sort()
        if prev is not None and prev[0] == track.track_id:
            cands.insert(0, (0.0, prev[1], prev[2], prev[3]))
        best = None
        for _, x, y, face in cands[:cfg.viewpoint_max_candidates]:
            r = self._grid_plan((pose.x, pose.y), (x, y), obstacles, goal_tolerance_m=0.15,
                                  max_expansions=cfg.max_expansions, purpose="viewpoint")
            if not r.ok:
                continue
            last = r.path[-2] if len(r.path) >= 2 else (pose.x, pose.y)
            arrive = math.atan2(y - last[1], x - last[0]) if len(r.path) >= 2 else pose.theta
            turns = abs(wrap_angle(arrive - pose.theta)) + abs(wrap_angle(face - arrive))
            t_go = r.length_m / v + turns / w + self._seen_empty_after_s
            if best is None or t_go < best[0]:
                best = (t_go, x, y, face, r)
        decision["planning_ms"] += (self.clock() - started) * 1000.0
        if best is None:
            rec["options"].append({"name": "drive to a viewpoint", "time_s": None,
                                   "why": "no reachable spot sees its last position"})
            rec["why"] = ("waiting: viewpoint search budget exhausted"
                          if "viewpoint" in decision["route_budget"]["deferred"]
                          else "waiting: no reachable viewpoint")
            self._vp = None
            return None
        t_go, x, y, face, r = best
        rec["options"].append({"name": "drive to a viewpoint", "time_s": round(t_go, 2),
                               "xy": [round(x, 2), round(y, 2)], "heading_deg": round(math.degrees(face))})
        if t_go + cfg.viewpoint_min_gain_s > wait_s and not (prev and prev[0] == track.track_id):
            rec["why"] = f"waiting ({wait_s:.1f} s) is no slower than looking ({t_go:.1f} s)"
            self._vp = None
            return None
        self._vp = (track.track_id, x, y, face)
        rec.update(chosen="drive to a viewpoint",
                   why=(f"robot #{track.track_id} was last seen {unseen:.1f} s ago in the only gap; its track "
                        f"expires in {wait_s:.1f} s, looking from ({x:.1f}, {y:.1f}) takes about {t_go:.1f} s"))
        c = Candidate("viewpoint", "viewpoint", x, y, tolerance_m=0.15, final_heading=face)
        self.active = ActivePlan(self._next_plan_id, c, list(r.path), now, r)
        self._next_plan_id += 1
        self._last_plan_time = now
        decision["plan"] = self._plan_dict(self.active)
        follow = self.follower.command(pose, self.active.path, c.tolerance_m, face)
        decision["follower"] = _follow_dict(follow)
        vx, vy, omega = self._limit(follow, pose, obstacles, 0.0)
        if vx is None:
            return DesiredMotion.stopped("viewpoint move blocked inside stopping distance", "imminent_collision")
        return DesiredMotion(vx, vy, omega,
                             reason=f"no route; driving to a viewpoint to check robot #{track.track_id}'s last "
                                    f"position ({unseen:.1f} s unseen)",
                             target=(x, y), confidence=0.0, field_relative=follow.field_relative,
                             stamp=now, plan_id=self.active.plan_id, drive_profile=self.drive_profile,
                             stop_reason="viewpoint")

    def _robot_in_turning_reach(self, pose) -> Optional[Tuple[int, float]]:
        """(track id, centre distance) of the nearest robot a turn in place
        could swing our corners into, or None."""
        ctx = getattr(self, "_hold_ctx", None)
        if ctx is None:
            return None
        cfg = self.cfg
        best = None
        for t in ctx[1]:
            d = math.hypot(t.x - pose.x, t.y - pose.y)
            if d < cfg.own_robot_radius_m + robot_radius(t, cfg) + cfg.search_turn_reach_margin_m:
                if best is None or d < best[1]:
                    best = (t.track_id, d)
        return best

    def _search_direction(self, pose, omega: float, now: float) -> Tuple[float, Optional[int]]:
        """Spin toward a robot we are looking for, never away from it.

        A fixed search direction undid a stop-to-look turn on the next cycle
        that had no route (crowded_fuel:geom seed 101).  The look target is a
        tracker estimate, nothing more.
        """
        if not omega or self._look is None:
            return omega, None
        ctx = getattr(self, "_hold_ctx", None)
        tracks = ctx[1] if ctx else ()
        track = next((t for t in tracks if t.track_id == self._look["track_id"]), None)
        if track is None:
            return omega, None
        bearing = _bearing(pose, track.x, track.y)
        if abs(bearing) <= self.cfg.unseen_look_half_angle_rad:
            return omega, None
        return math.copysign(abs(omega), bearing), track.track_id

    # -- limits ----------------------------------------------------------------

    def terrain_cap(self, pose, path, speed_now: float) -> Optional[Dict[str, Any]]:
        """Speed limit from passable terrain along the path being followed.

        The footprint is the planner's circle of radius ``own_robot_radius_m``
        (conservative for a rectangular robot): its leading edge touches a
        zone when the centre is within that radius of the zone, and its
        trailing edge has cleared once the centre is further than that
        again.  While touching: cap = the measured crossing speed.  Before:
        cap = sqrt(v_lim^2 + 2 a s), s = path distance until first touch,
        less one command latency of travel, so the robot is AT the limit
        when its front reaches the ramp.
        """
        zones = [z for z in self.geometry.terrain if z.kind in self.terrain_limits]
        if not zones or not path:
            return None
        cfg = self.cfg
        r = cfg.own_robot_radius_m
        decel = min(cfg.terrain_decel_mps2, cfg.max_decel_mps2)
        best: Optional[Dict[str, Any]] = None
        for zone in zones:
            limit = self.terrain_limits[zone.kind]
            if float(zone.distance(pose.x, pose.y)) <= r:
                info = {"zone": zone.name, "kind": zone.kind, "limit_mps": limit, "state": "on",
                        "distance_m": 0.0, "cap_mps": limit}
            else:
                horizon = cfg.max_speed_mps ** 2 / (2.0 * decel) + 1.0
                s_touch = _distance_until(path, (pose.x, pose.y), horizon,
                                          lambda x, y, z=zone: float(z.distance(x, y)) <= r)
                if s_touch is None:
                    continue
                lead = speed_now * 0.06  # one publish->apply latency of travel
                cap = math.sqrt(limit * limit + 2.0 * decel * max(0.0, s_touch - lead))
                info = {"zone": zone.name, "kind": zone.kind, "limit_mps": limit,
                        "state": "approaching", "distance_m": s_touch, "cap_mps": cap}
            if best is None or info["cap_mps"] < best["cap_mps"]:
                best = info
        return best

    def _limit(self, follow: FollowCommand, pose, obstacles, dt: float,
               speed_cap: Optional[float] = None):
        """Acceleration + stopping-distance limits.  (None, ...) == stop now.

        ``speed_cap`` (crossing yield/hold) is reached at the braking limit,
        like any other slowdown, so the command matches what the crossing
        check assumed.
        """
        cfg = self.cfg
        vx, vy, omega = follow.vx, follow.vy, follow.omega
        if speed_cap is not None:
            speed = math.hypot(vx, vy)
            if speed > speed_cap:
                k = speed_cap / speed if speed > 1e-9 else 0.0
                vx, vy = vx * k, vy * k
        terrain = self.terrain_cap(pose, follow.path, self.own_speed())
        self.last_terrain = terrain
        if terrain is not None:
            speed = math.hypot(vx, vy)
            if speed > terrain["cap_mps"] > 0:
                vx, vy = vx * terrain["cap_mps"] / speed, vy * terrain["cap_mps"] / speed
        step = dt if dt > 0 else 0.02
        pvx, pvy, pomega = self._last_cmd
        # Compare in the same frame: convert a robot-relative command to field.
        if follow.field_relative:
            fvx, fvy = vx, vy
        else:
            fvx = vx * math.cos(pose.theta) - vy * math.sin(pose.theta)
            fvy = vx * math.sin(pose.theta) + vy * math.cos(pose.theta)
        dvx, dvy = fvx - pvx, fvy - pvy
        change = math.hypot(dvx, dvy)
        speeding_up = math.hypot(fvx, fvy) > math.hypot(pvx, pvy)
        limit = (cfg.max_accel_mps2 if speeding_up else cfg.max_decel_mps2) * step
        if change > limit > 0:
            scale = limit / change
            fvx, fvy = pvx + dvx * scale, pvy + dvy * scale
        domega = omega - pomega
        if abs(domega) > cfg.max_alpha_radps2 * step:
            omega = pomega + math.copysign(cfg.max_alpha_radps2 * step, domega)

        speed = math.hypot(fvx, fvy)
        if speed > 1e-6:
            # Stopping distance along the direction of travel must be free of
            # contact (footprint radius, no margin) right now.
            reach = speed * speed / (2.0 * cfg.max_decel_mps2) + cfg.stopping_buffer_m
            end = (pose.x + fvx / speed * reach, pose.y + fvy / speed * reach)
            clearance = self.planner.segment_clearance((pose.x, pose.y), end, obstacles)
            start_clear = float(self.planner.clearance_at(pose.x, pose.y, obstacles))
            dip_ok = 1e-6
            if start_clear < self.planner.required_clearance:
                # Escaping from inside the margin: a path perpendicular to a
                # robot parked against us dips by millimetres before it opens
                # up.  Allow a 1 cm transient only if the stop point ends
                # further away than we are now.
                probe = max(reach, 0.4)
                end_clear = float(self.planner.clearance_at(pose.x + fvx / speed * probe,
                                                            pose.y + fvy / speed * probe, obstacles))
                if end_clear > start_clear + 0.01:
                    dip_ok = 0.01
            if clearance < cfg.own_robot_radius_m and clearance < start_clear - dip_ok:
                self._last_cmd = (0.0, 0.0, 0.0)
                return None, None, None
        if terrain is not None and math.hypot(fvx, fvy) > terrain["cap_mps"]:
            # Never above the cap, even if the accel limiter lagged it.
            k = terrain["cap_mps"] / math.hypot(fvx, fvy)
            fvx, fvy = fvx * k, fvy * k
        self._last_cmd = (fvx, fvy, omega)
        if follow.field_relative:
            return fvx, fvy, omega
        # Back to robot frame; a differential command stays strafe-free.
        rvx = fvx * math.cos(pose.theta) + fvy * math.sin(pose.theta)
        return rvx, 0.0, omega

    #: Escape moves within this heading error drive while correcting the heading;
    #: larger ones turn in place first (differential drive).
    TURN_FIRST_RAD = 0.5
    HOLD_GUARD_SKIP = ("hold", "pose_invalid", "no_field", "localization_recovery", "geometry_unverified",
                       "disabled", "stale_command")

    def _hold_guard(self, decision: Dict[str, Any], motion: DesiredMotion, now: float) -> DesiredMotion:
        """While not translating, keep clear of traffic that is coming at us."""
        cfg = self.cfg
        ctx = getattr(self, "_hold_ctx", None)
        # A planner-side "no translation" (no route, searching in place) still
        # gets the guard; safety inhibits (pose, recovery, geometry) never do.
        speed_now = math.hypot(motion.vx_mps, motion.vy_mps)
        committed = (getattr(self, "_hold_commit", None) is not None
                     and now - self._hold_commit[1] <= cfg.hold_guard_commit_s)
        if (not cfg.hold_guard or ctx is None
                or (speed_now > cfg.hold_guard_apply_below_mps and not committed)
                or (motion.stop_reason or "") in self.HOLD_GUARD_SKIP):
            self._hold_commit = None
            return motion
        pose, tracks, _ = ctx
        # Robots seen moving, including ones that left the view: their last
        # velocity still predicts where they are going (uncertainty grows).
        robots = [r for r in moving_robots(cfg, tracks, now, ignore_age=True)
                  if now - r.t0 <= cfg.unseen_guard_max_age_s]
        # A robot just re-detected after a gap has no confident velocity yet
        # (the tracker refuses to fit one across the gap).  Until it has, assume it
        # still moves as it did when we last had a velocity for it
        # (turn_traffic:approach seed 2: the guard dropped a robot driving at
        # us the moment it came back into view).
        last_v = getattr(self, "_guard_last_v", {})
        seen_ids = {r.track_id for r in robots}
        for r in robots:
            last_v[r.track_id] = (r.vx, r.vy, now)
        for t in tracks:
            lv = last_v.get(t.track_id)
            # (Also while its new velocity is still too uncertain to count as
            # "moving": right after a re-detection the fit is only a few frames.)
            if t.track_id in seen_ids or lv is None or now - lv[2] > 1.5:
                continue
            robots.append(MovingRobot(t.track_id, t.x, t.y, lv[0], lv[1], t.last_seen,
                                      robot_radius(t, cfg), True))
        live = {t.track_id for t in tracks}
        self._guard_last_v = {k: v for k, v in last_v.items() if k in live and now - v[2] <= 3.0}
        if not robots:
            self._hold_commit = None
            return motion
        own = cfg.own_robot_radius_m
        H, step = cfg.hold_guard_horizon_s, 0.05
        n = int(H / step) + 1

        def robot_at(r, t):
            age = max(0.0, now - r.t0)
            return r.x + r.vx * (age + t), r.y + r.vy * (age + t), r.radius_m + cfg.hold_guard_growth_mps * (age + t)

        def clearance(path_fn) -> Tuple[float, float]:
            worst, when = math.inf, 0.0
            for i in range(n):
                t = i * step
                x, y = path_fn(t)
                for r in robots:
                    rx, ry, rr = robot_at(r, t)
                    c = math.hypot(x - rx, y - ry) - own - rr
                    if c < worst:
                        worst, when = c, t
            return worst, when

        if speed_now > 0.05:
            # The command as given, held for the horizon (field frame).
            if motion.field_relative:
                fvx, fvy = motion.vx_mps, motion.vy_mps
            else:
                c_, s_ = math.cos(pose.theta), math.sin(pose.theta)
                fvx, fvy = c_ * motion.vx_mps - s_ * motion.vy_mps, s_ * motion.vx_mps + c_ * motion.vy_mps
            cap = cfg.hold_guard_max_m / max(speed_now, 1e-6)
            here_name = "as commanded (slow)"
            here_fn = lambda t: (pose.x + fvx * min(t, cap), pose.y + fvy * min(t, cap))  # noqa: E731
        else:
            here_name = "hold" if abs(motion.omega_radps) < 1e-6 else "finish turn"
            here_fn = lambda t: (pose.x, pose.y)  # noqa: E731
        hold_c, hold_t = clearance(here_fn)
        record: Dict[str, Any] = {"robots": [r.track_id for r in robots], "horizon_s": H,
                                  "hold_clearance_m": round(hold_c, 3), "hold_closest_t": round(hold_t, 2),
                                  "options": [{"name": here_name, "clearance_m": round(hold_c, 3)}],
                                  "action": here_name}
        decision["hold_guard"] = record
        if hold_c >= cfg.hold_guard_margin_m:
            record["why"] = f"{here_name} keeps {hold_c:.2f} m from the predicted traffic"
            self._hold_commit = None
            return motion
        v = cfg.max_speed_mps * (1.0 if (hold_c < 0 and cfg.hold_guard_escape_full_speed)
                                 else cfg.hold_guard_speed_frac)
        a = max(1e-3, cfg.max_accel_mps2)
        diff = self.drive_profile == "differential"
        w = max(0.3, cfg.max_omega_radps * 0.8)
        static_obs = self.obstacles([t for t in tracks if t.track_id not in {r.track_id for r in robots}], now,
                                    own=(pose.x, pose.y))
        # Where we stand may already be inside a parked robot's margin (or a
        # stale duplicate of the robot driving at us): judging escapes by an
        # absolute threshold our own start point fails rejected every
        # direction, including straight away (cross seed 4).  An escape is
        # infeasible only if it ends up deeper in static clearance than now.
        here_static = float(self.planner.clearance_at(pose.x, pose.y, static_obs)) - own
        static_need = min(cfg.safety_margin_m * 0.5, here_static - 1e-3)
        best = kept = None
        commit = getattr(self, "_hold_commit", None)
        if commit is not None and now - commit[1] > cfg.hold_guard_commit_s:
            commit = None
        for k in range(8):
            ang = k * math.pi / 4
            ux, uy = math.cos(ang), math.sin(ang)
            sign, turn, t_turn, face = 1.0, 0.0, 0.0, ang
            if diff:
                # A differential rover drives along its heading: forward or in
                # reverse, whichever needs the smaller turn first.
                err_f = wrap_angle(ang - pose.theta)
                err_b = wrap_angle(ang + math.pi - pose.theta)
                sign, err = (1.0, err_f) if abs(err_f) <= abs(err_b) else (-1.0, err_b)
                turn, face = err, wrap_angle(pose.theta + err)
                t_turn = abs(err) / w if abs(err) > self.TURN_FIRST_RAD else 0.0

            def along(t, ux=ux, uy=uy, t_turn=t_turn):
                t = max(0.0, t - t_turn)
                ta = v / a
                d = 0.5 * a * t * t if t < ta else 0.5 * a * ta * ta + v * (t - ta)
                d = min(d, cfg.hold_guard_max_m)
                return pose.x + ux * d, pose.y + uy * d
            name = f"{'forward' if sign > 0 else 'reverse'} toward {int(round(math.degrees(ang))) % 360} deg" \
                if diff else f"move {int(round(math.degrees(ang))) % 360} deg"
            if diff and abs(turn) > self.TURN_FIRST_RAD:
                name += f" (turn {math.degrees(turn):+.0f} deg first)"
            end = along(H + t_turn)
            static_c = self.planner.segment_clearance((pose.x, pose.y), end, static_obs) - own
            c, _ = clearance(along)
            ok = static_c >= static_need and self._navgrid_move_ok(pose, end, end)
            record["options"].append({"name": name, "clearance_m": round(c, 3),
                                      "static_clearance_m": round(static_c, 3), "feasible": ok})
            if ok and (best is None or c > best[1]):
                best = (name, c, ux, uy, sign, turn, face)
            if ok and commit is not None and k == commit[0]:
                kept = (name, c, ux, uy, sign, turn, face)
        if kept is not None and best is not None and best[1] - kept[1] < cfg.hold_guard_min_gain_m \
                and kept[1] >= hold_c:
            best = kept  # keep the escape we chose unless another is clearly better
            record["kept_previous"] = True
        if best is not None and best[1] >= hold_c + cfg.hold_guard_min_gain_m \
                or (kept is not None and best is kept):
            name, c, ux, uy, sign, turn, face = best
            # (Re)start the commitment every cycle we make room: it lapses
            # only hold_guard_commit_s after the guard stops choosing a move.
            self._hold_commit = (int(round(math.atan2(uy, ux) / (math.pi / 4))) % 8, now)
            record.update(action=name, why=(f"holding would leave {hold_c:.2f} m to robot traffic in {hold_t:.1f} s; "
                                            f"'{name}' keeps {c:.2f} m"))
            if diff and abs(turn) > self.TURN_FIRST_RAD:
                out = DesiredMotion(0.0, 0.0, math.copysign(w, turn), field_relative=False)
            elif diff:
                out = DesiredMotion(sign * v, 0.0, max(-w, min(w, 2.0 * turn)), field_relative=False)
            else:
                out = DesiredMotion(ux * v, uy * v, 0.0, field_relative=True)
            out.reason = f"making room: {record['why']} (was: {motion.reason})"
            out.confidence, out.stop_reason, out.stamp = motion.confidence, "making_room", now
            out.target, out.plan_id = motion.target, motion.plan_id
            self._last_cmd = (out.vx_mps, out.vy_mps, out.omega_radps)
            return out
        self._hold_commit = None
        record["why"] = (f"holding leaves {hold_c:.2f} m in {hold_t:.1f} s and no feasible move does "
                         f"{cfg.hold_guard_min_gain_m:.2f} m better"
                         + ("; contact may be unavoidable from what we can see" if hold_c < 0 else ""))
        return motion

    def _navgrid_move_ok(self, pose, end, reach) -> bool:
        """Does a straight move stay out of the team navgrid's blocked cells?

        ``reach`` is the farthest point checked (the end plus braking).  From
        a blocked start only the end has to be free (moving out is allowed).
        PathPlanner and the goal publisher enforce the same grid."""
        navgrid = getattr(self.planner.geometry, "navgrid", None)
        if navgrid is None:
            return True
        m = max(2, int(math.hypot(reach[0] - pose.x, reach[1] - pose.y) / 0.1) + 1)
        xs, ys = np.linspace(pose.x, reach[0], m), np.linspace(pose.y, reach[1], m)
        cells = np.asarray(navgrid.blocked_at(xs, ys), dtype=bool)
        start_blocked = bool(navgrid.blocked_at(pose.x, pose.y))
        if start_blocked and getattr(self, "navgrid_slide", False):
            # Placed inside a keep-out buffer: slide along it or out of it,
            # never deeper (velocity-reference execution only; see app).
            here = float(navgrid.signed_distance(pose.x, pose.y))
            depth = np.asarray(navgrid.signed_distance(xs, ys), float)
            return bool(np.all(depth >= here - 1e-3))
        if bool(navgrid.blocked_at(end[0], end[1])):
            return False
        return start_blocked or not cells.any()

    #: Planner-side stops the keep-moving layer may replace with a safe move.
    #: Everything else (pose, geometry, stale data, imminent collision,
    #: arrival, recovery) stays a stop.
    KEEP_MOVING_ON = ("no_route", "idle_no_target", "searching_in_place", "crossing_hold")

    def _keep_moving(self, decision: Dict[str, Any], motion: DesiredMotion, now: float) -> DesiredMotion:
        """Replace a planning stop with the most useful safe short move."""
        cfg = self.cfg
        ctx = getattr(self, "_hold_ctx", None)
        if (cfg.keep_moving and ctx is not None and self.drive_profile == "holonomic"
                and cfg.keep_moving_mode == "tactical" and self._visibility_throttled(ctx[0], motion)):
            # The route runs into space we have not looked at: the follower
            # would crawl.  Let the tactical layer compare that crawl with
            # moving through observed space instead (it keeps the route's
            # target as its goal; if nothing beats the crawl it keeps it).
            return self._keep_moving_tactical(decision, motion, now, ctx[0], ctx[1], throttled=True)
        if (not cfg.keep_moving or ctx is None or self.drive_profile != "holonomic"
                or (motion.stop_reason or "") not in self.KEEP_MOVING_ON
                or math.hypot(motion.vx_mps, motion.vy_mps) > 0.05):
            self._km_commit = None
            return motion
        pose, tracks, _ = ctx
        if cfg.keep_moving_mode == "tactical":
            return self._keep_moving_tactical(decision, motion, now, pose, tracks)
        own = cfg.own_robot_radius_m
        geometry = self.planner.geometry
        moving = [r for r in moving_robots(cfg, tracks, now, ignore_age=True)
                  if now - r.t0 <= cfg.unseen_guard_max_age_s]
        moving_ids = {r.track_id for r in moving}
        static_obs = self.obstacles([t for t in tracks if t.track_id not in moving_ids], now,
                                    own=(pose.x, pose.y))
        here_static = float(self.planner.clearance_at(pose.x, pose.y, static_obs)) - own
        # Targets: the planner's own candidates, most desirable first.  One
        # whose goal is itself blocked counts for less: driving toward fuel
        # a robot sits on is not progress.
        cands = [c for c in decision.get("candidates") or () if c.get("x") is not None]
        cands.sort(key=lambda c: -(c.get("desirability") or -1e9))
        targets = []
        for c in cands[:4]:
            w = 0.3 if str(c.get("rejected", "")).endswith("goal_blocked") else 1.0
            targets.append((c["x"], c["y"], w, c.get("key")))
        if not any(t[2] >= 1.0 for t in targets):
            # Everything known is blocked where it lies (or nothing is known):
            # go and look somewhere else, least recently visited first.
            regions = []
            for i, (x, y) in enumerate(self.cfg.collection.search_regions or ()):
                if math.hypot(x - pose.x, y - pose.y) < 1.0:
                    continue
                age = now - self.search_visits.get(i, -math.inf)
                regions.append((-min(age, 60.0), math.hypot(x - pose.x, y - pose.y), x, y, i))
            for _, _, x, y, i in sorted(regions)[:2]:
                targets.append((x, y, 0.8, f"explore:{i}"))
        route_target = next((t for t in targets if t[2] >= 0.8), None)
        rec: Dict[str, Any] = {"was": motion.stop_reason, "here_static_m": round(here_static, 3),
                               "targets": [t[3] for t in targets], "options": [], "chosen": None}
        decision["keep_moving"] = rec
        H, step = cfg.keep_moving_horizon_s, 0.1
        v = cfg.max_speed_mps * cfg.keep_moving_speed_frac
        a = max(1e-3, cfg.max_accel_mps2)

        def dist_at(t):
            ta = v / a
            d = 0.5 * a * t * t if t < ta else 0.5 * a * ta * ta + v * (t - ta)
            return min(d, cfg.keep_moving_max_m)

        def dyn_clear(ux, uy):
            worst = math.inf
            for i in range(int(H / step) + 1):
                t = i * step
                d = dist_at(t)
                x, y = pose.x + ux * d, pose.y + uy * d
                for r in moving:
                    age = max(0.0, now - r.t0)
                    rx, ry = r.x + r.vx * (age + t), r.y + r.vy * (age + t)
                    rr = r.radius_m + cfg.hold_guard_growth_mps * (age + t)
                    worst = min(worst, math.hypot(x - rx, y - ry) - own - rr)
            return worst

        hold_dyn = dyn_clear(0.0, 0.0) if moving else math.inf
        # As much room from moving robots as the crossing check demands (or no
        # less than holding would leave, if holding is already tighter).
        dyn_need = min(cfg.crossing_margin_m, hold_dyn)
        # Outside every margin: stay outside.  Inside one: never go deeper.
        static_need = (cfg.safety_margin_m if here_static >= cfg.safety_margin_m
                       else here_static - 1e-3)
        brake = v * v / (2.0 * max(1e-3, cfg.max_decel_mps2))
        n_dir = max(4, int(cfg.keep_moving_directions))
        options = []
        for k in range(n_dir):
            ang = 2.0 * math.pi * k / n_dir
            ux, uy = math.cos(ang), math.sin(ang)
            d = dist_at(H)
            ex, ey = pose.x + ux * d, pose.y + uy * d
            bx, by = ex + ux * brake, ey + uy * brake
            inside = (own <= bx <= geometry.length_m - own and own <= by <= geometry.width_m - own)
            seg_c = float(self.planner.segment_clearance((pose.x, pose.y), (ex, ey), static_obs)) - own
            end_c = float(self.planner.clearance_at(ex, ey, static_obs)) - own
            dc = dyn_clear(ux, uy) if moving else math.inf
            grid_ok = self._navgrid_move_ok(pose, (ex, ey), (bx, by))
            feasible = inside and grid_ok and seg_c >= static_need and dc >= dyn_need
            score = 0.0
            if here_static < cfg.safety_margin_m:
                score += 2.0 * max(0.0, min(end_c, cfg.safety_margin_m) - here_static)
            for tx, ty, w, _ in targets[:3]:
                score += 0.6 * w * (math.hypot(tx - pose.x, ty - pose.y) - math.hypot(tx - ex, ty - ey))
            if not targets:
                score += 0.4 * min(end_c, 1.5)
            if moving:
                score += 0.3 * min(dc, 1.0)
            opt = {"deg": int(round(math.degrees(ang))) % 360, "feasible": feasible,
                   "static_clearance_m": round(seg_c, 3), "end_edge_m": round(end_c, 3),
                   "dynamic_clearance_m": None if dc == math.inf else round(dc, 3),
                   "score": round(score, 3), "_k": k, "_u": (ux, uy), "_end": (ex, ey)}
            options.append(opt)
        feas = sorted((o for o in options if o["feasible"]), key=lambda o: -o["score"])
        started = self.clock()
        if route_target is not None:
            obs_all = static_obs + self.moving_now(tracks, now)
            for o in feas[:max(0, int(cfg.keep_moving_route_checks))]:
                r = self._grid_plan(o["_end"], (route_target[0], route_target[1]), obs_all,
                                    goal_tolerance_m=0.3, max_expansions=cfg.max_expansions,
                                    purpose="keep_moving")
                o["route_from_end"] = bool(r.ok)
                if r.ok:
                    o["score"] = round(o["score"] + 1.5, 3)
            feas.sort(key=lambda o: -o["score"])
        decision["planning_ms"] = decision.get("planning_ms", 0.0) + (self.clock() - started) * 1000.0
        best = feas[0] if feas else None
        commit = getattr(self, "_km_commit", None)
        if commit is not None and now - commit[1] <= cfg.keep_moving_commit_s and best is not None:
            kept = next((o for o in feas if o["_k"] == commit[0]), None)
            if kept is not None and best["score"] - kept["score"] < cfg.keep_moving_min_gain:
                best = kept
                rec["kept_previous"] = True
        rec["options"] = [{k: v for k, v in o.items() if not k.startswith("_")} for o in options]
        if best is None or (best["score"] <= 0.0 and here_static >= cfg.safety_margin_m and targets):
            self._km_commit = None
            rec["why"] = ("no safe move: every direction goes deeper into a margin or into predicted traffic"
                          if best is None else "no move makes progress; holding")
            return motion
        self._km_commit = (best["_k"], now)
        ux, uy = best["_u"]
        omega = 0.0
        if self._robot_in_turning_reach(pose) is None:
            err = wrap_angle(math.atan2(uy, ux) - pose.theta)
            omega = max(-cfg.max_omega_radps * 0.8, min(cfg.max_omega_radps * 0.8, 3.0 * err))
        rec["chosen"] = best["deg"]
        rec["why"] = (f"{motion.stop_reason}: moving {best['deg']} deg instead of waiting "
                      f"(score {best['score']:.2f}"
                      + (", a route opens from there" if best.get("route_from_end") else "")
                      + (f", out of a margin we start {here_static:.2f} m into"
                         if here_static < cfg.safety_margin_m else "") + ")")
        out = DesiredMotion(ux * v, uy * v, omega, field_relative=True)
        out.reason = f"repositioning: {rec['why']} (was: {motion.reason})"
        out.confidence, out.stop_reason, out.stamp = motion.confidence, "repositioning", now
        out.target, out.plan_id, out.drive_profile = motion.target, motion.plan_id, self.drive_profile
        return out

    #: Set by the app each cycle: travel direction (field rad) -> the
    #: observed-space speed cap for that direction, or None.
    direction_speed_cap: Optional[Callable[[float], float]] = None
    #: Set by the app: may a move that starts inside a blocked navgrid cell
    #: stay inside it if it goes no deeper?  Only with velocity references.
    navgrid_slide: bool = False

    def _tactical(self) -> TacticalPlanner:
        tp = getattr(self, "_tactical_planner", None)
        if tp is not None:
            return tp
        cfg, planner = self.cfg, self.planner
        free_clear = np.array(planner.static_clearance, dtype=float)
        navgrid = getattr(planner.geometry, "navgrid", None)
        if navgrid is not None:
            blocked = np.asarray(navgrid.blocked_at(planner._gx, planner._gy), dtype=bool)
            free_clear = np.where(blocked, -1.0, free_clear)
        c2g = CostToGo(free_clear, planner.resolution, cfg.own_robot_radius_m)
        lim = TacticalLimits(
            max_speed_mps=cfg.max_speed_mps, max_accel_mps2=cfg.max_accel_mps2,
            own_radius_m=cfg.own_robot_radius_m, react_s=cfg.tactical_react_s,
            brake_mps2=cfg.tactical_brake_mps2, hard_margin_m=cfg.tactical_hard_margin_m,
            growth_accel_mps2=cfg.tactical_growth_accel_mps2, growth_rate_mps=cfg.crossing_uncertainty_mps,
            # The same room the route planner and crossing check keep: the
            # veto's 0.10 m is the floor, never the target.
            parked_margin_m=cfg.safety_margin_m, moving_margin_m=cfg.crossing_margin_m,
            static_margin_m=cfg.safety_margin_m,
            horizon_s=cfg.tactical_horizon_s, directions=cfg.tactical_directions)
        geometry = planner.geometry

        def static_clearance(x, y):
            # Edge distance from our centre to walls/structures (no robots).
            return planner.clearance_at(x, y, ())

        def navgrid_ok(x0, y0, x1, y1):
            from types import SimpleNamespace
            return self._navgrid_move_ok(SimpleNamespace(x=x0, y=y0), (x1, y1), (x1, y1))

        tp = TacticalPlanner(lim, static_clearance, c2g, navgrid_ok if navgrid is not None else None,
                             field_size=(geometry.length_m, geometry.width_m))
        self._tactical_planner = tp
        return tp

    #: Hand over to the tactical layer when the observed-space cap would cut
    #: the follower below this fraction of its speed and below this speed.
    THROTTLE_FRAC, THROTTLE_MPS = 0.5, 0.6

    def _visibility_throttled(self, pose, motion: DesiredMotion) -> bool:
        cap_fn = self.direction_speed_cap
        if (cap_fn is None or motion.hard_stop or motion.translation_inhibited
                or (motion.stop_reason or "") not in ("", None)):
            return False
        vx, vy = motion.vx_mps, motion.vy_mps
        if math.hypot(vx, vy) < 0.01:
            return False
        if not motion.field_relative:
            c, s_ = math.cos(pose.theta), math.sin(pose.theta)
            vx, vy = c * vx - s_ * vy, s_ * vx + c * vy
        # Compare with the speed the follower is heading for (it ramps up
        # from rest at the acceleration limit), not this cycle's ramp value.
        cap = cap_fn(math.atan2(vy, vx))
        return cap < self.THROTTLE_FRAC * self.cfg.max_speed_mps and cap < self.THROTTLE_MPS

    def _keep_moving_tactical(self, decision, motion: DesiredMotion, now: float, pose, tracks,
                              throttled: bool = False) -> DesiredMotion:
        cfg = self.cfg
        tp = self._tactical()
        moving_ids = {r.track_id: r for r in moving_robots(cfg, tracks, now, ignore_age=True)
                      if now - r.t0 <= cfg.unseen_guard_max_age_s}
        robots = []
        for t in tracks:
            m = moving_ids.get(t.track_id)
            robots.append(RobotState(t.x, t.y, m.vx if m else 0.0, m.vy if m else 0.0, robot_radius(t, cfg),
                                     max(0.0, now - t.last_seen), m is not None, t.track_id))
        cands = [c for c in decision.get("candidates") or () if c.get("x") is not None]
        cands.sort(key=lambda c: -(c.get("desirability") or -1e9))
        targets = []
        for c in cands[:3]:
            w = 0.3 if str(c.get("rejected", "")).endswith("goal_blocked") else 1.0
            targets.append((c["x"], c["y"], w, c.get("key")))
        targets.sort(key=lambda t: -t[2])
        tgt = getattr(motion, "target", None)
        if throttled and tgt is not None:
            targets = [(float(tgt[0]), float(tgt[1]), 1.0, "route")] + targets
        if not any(t[2] >= 1.0 for t in targets):
            regions = []
            for i, (x, y) in enumerate(cfg.collection.search_regions or ()):
                if math.hypot(x - pose.x, y - pose.y) < 1.0:
                    continue
                age = now - self.search_visits.get(i, -math.inf)
                regions.append((-min(age, 60.0), math.hypot(x - pose.x, y - pose.y), x, y, i))
            targets = [(x, y, 0.8, f"explore:{i}") for _, _, x, y, i in sorted(regions)[:1]] + targets
        # A veto clears the request immediately, but the chassis can still slide.
        pvx, pvy = getattr(self, "_measured_xy", None) or self._last_cmd[:2]
        started = self.clock()
        choice = tp.choose((pose.x, pose.y, pose.theta), (pvx, pvy), robots,
                           [(t[0], t[1], t[2]) for t in targets], self.direction_speed_cap)
        decision["planning_ms"] = decision.get("planning_ms", 0.0) + (self.clock() - started) * 1000.0
        top = sorted((o for o in choice.options if o.safe), key=lambda o: -o.score)[:5]
        rec = {"mode": "tactical", "was": "visibility_throttled" if throttled else motion.stop_reason,
               "targets": [t[3] for t in targets],
               "chosen": None if choice.hold else choice.option.deg,
               "speed_mps": round(choice.speed, 2), "why": choice.why,
               "hold_min_edge_m": None if not math.isfinite(choice.hold_min_edge_m) else round(choice.hold_min_edge_m, 3),
               "unsafe": sum(1 for o in choice.options if not o.safe),
               "options": [{"deg": o.deg, "speed": round(o.speed, 2), "feasible": o.safe,
                            "score": round(o.score, 3), "progress_m": round(o.progress_m, 2),
                            "end_edge_m": round(o.end_edge_m, 3) if math.isfinite(o.end_edge_m) else None,
                            "robot_edge_m": None if not math.isfinite(o.min_robot_edge_m) else round(o.min_robot_edge_m, 2),
                            **({} if o.safe else {"why": o.why_unsafe})}
                           for o in choice.options if o.speed > 0],
               "best": [{"deg": o.deg, "speed": round(o.speed, 2), "score": round(o.score, 3)} for o in top]}
        decision["keep_moving"] = rec
        if choice.hold:
            return motion
        if throttled:
            vx, vy = motion.vx_mps, motion.vy_mps
            if not motion.field_relative:
                c, s_ = math.cos(pose.theta), math.sin(pose.theta)
                vx, vy = c * vx - s_ * vy, s_ * vx + c * vy
            crawl = self.direction_speed_cap(math.atan2(vy, vx)) if self.direction_speed_cap else 0.0
            if choice.speed <= crawl + 0.05:
                rec["why"] = "throttled route kept: nothing through observed space is faster"
                return motion
        ux, uy = choice.vx / max(choice.speed, 1e-9), choice.vy / max(choice.speed, 1e-9)
        omega = 0.0
        if self._robot_in_turning_reach(pose) is None:
            err = wrap_angle(math.atan2(uy, ux) - pose.theta)
            omega = max(-cfg.max_omega_radps * 0.8, min(cfg.max_omega_radps * 0.8, 3.0 * err))
        out = DesiredMotion(choice.vx, choice.vy, omega, field_relative=True)
        was = "route into unobserved space" if throttled else motion.stop_reason
        out.reason = f"repositioning: {was}: {choice.why} (was: {motion.reason})"
        out.confidence, out.stop_reason, out.stamp = motion.confidence, "repositioning", now
        out.target, out.plan_id, out.drive_profile = motion.target, motion.plan_id, self.drive_profile
        self._last_cmd = (choice.vx, choice.vy, omega)
        return out

    def _emit(self, decision: Dict[str, Any], motion: DesiredMotion, now: float) -> DesiredMotion:
        motion = self._hold_guard(decision, motion, now)
        motion = self._keep_moving(decision, motion, now)
        if "route_budget" in decision:
            elapsed = self.clock() - self._cycle_start
            self._route_deadline = math.inf
            decision["navigation_ms"] = elapsed * 1000.0
            decision["plans_this_cycle"] = self.plans_total - self._plans_before
            decision["deadline_missed"] = elapsed > self.cfg.planning_deadline_s
            if decision["plans_this_cycle"] or decision["route_budget"]["deferred"]:
                self.cycle_plan_times_s.append(elapsed)
                self.deadline_misses += int(decision["deadline_missed"])
        decision["terrain"] = self.last_terrain
        decision["terrain_limits"] = dict(self.terrain_limits)
        if motion.hard_stop or motion.translation_inhibited:
            self._last_cmd = (0.0, 0.0, motion.omega_radps if not motion.hard_stop else 0.0)
        if not motion.drive_profile:
            motion.drive_profile = self.drive_profile
        if motion.stamp is None:
            motion.stamp = now
        decision["motion"] = {
            "vx": motion.vx_mps, "vy": motion.vy_mps, "omega": motion.omega_radps,
            "field_relative": motion.field_relative, "hard_stop": motion.hard_stop,
            "translation_inhibited": motion.translation_inhibited,
            "stop_reason": motion.stop_reason, "reason": motion.reason, "plan_id": motion.plan_id,
        }
        return motion

    @staticmethod
    def _plan_dict(active: ActivePlan) -> Dict[str, Any]:
        r = active.result
        return {
            "plan_id": active.plan_id, "path": [list(p) for p in active.path],
            "target": active.target.key, "created": active.created,
            "length_m": path_length(active.path), "min_clearance_m": r.min_clearance_m,
            "plan_time_ms": r.plan_time_s * 1000.0, "expansions": r.expansions,
            "escaped_start": r.escaped_start, "goal_adjusted": r.goal_adjusted,
        }

    def stats(self) -> Dict[str, Any]:
        times = sorted(self.cycle_plan_times_s)
        def pct(p):
            return times[min(len(times) - 1, int(p * len(times)))] * 1000.0 if times else None
        return {
            "planning_cycles": len(times), "plans_total": self.plans_total,
            "cycle_plan_ms_p50": pct(0.5), "cycle_plan_ms_p95": pct(0.95),
            "cycle_plan_ms_max": times[-1] * 1000.0 if times else None,
            "deadline_s": self.cfg.planning_deadline_s, "deadline_misses": self.deadline_misses,
            "replans": dict(self.replans),
            "crossing_mode": self.cfg.crossing_mode,
            "crossing_switches": None if self.crossing is None else self.crossing.switches,
        }


def _bearing(pose, x: float, y: float) -> float:
    b = math.atan2(y - pose.y, x - pose.x) - pose.theta
    return math.atan2(math.sin(b), math.cos(b))


def tid_gone(by_id: Dict[int, Track], tid: int, seen: float) -> bool:
    """A 'looked' mark ends when the track is gone or has been re-detected."""
    t = by_id.get(tid)
    return t is None or t.last_seen != seen


def _distance_until(path, start, horizon, hit, step: float = 0.05) -> Optional[float]:
    """Arc length along ``path`` (from ``start``) to the first point where
    ``hit(x, y)``; None if not within ``horizon`` metres."""
    points = [tuple(start)] + [tuple(p) for p in path]
    travelled = 0.0
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        seg = math.hypot(bx - ax, by - ay)
        n = max(1, int(math.ceil(seg / step)))
        for i in range(1, n + 1):
            t = i / n
            if hit(ax + (bx - ax) * t, ay + (by - ay) * t):
                # Refine inside the sampling interval: a coarse answer would
                # overestimate the distance and let the robot arrive fast.
                lo, hi = (i - 1) / n, t
                for _ in range(20):
                    mid = 0.5 * (lo + hi)
                    if hit(ax + (bx - ax) * mid, ay + (by - ay) * mid):
                        hi = mid
                    else:
                        lo = mid
                return travelled + seg * hi
        travelled += seg
        if travelled > horizon:
            return None
    return None


def _follow_dict(follow: FollowCommand) -> Dict[str, Any]:
    return {
        "phase": follow.phase, "remaining_m": follow.remaining_m,
        "heading_error_rad": follow.heading_error_rad,
        "lookahead": None if follow.lookahead is None else list(follow.lookahead),
        "field_relative": follow.field_relative,
        # The path the command above was computed from (display draws this).
        "path": None if follow.path is None else [list(p) for p in follow.path],
    }


def build_navigator(cfg: NavigationConfig, geometry: Optional[FieldGeometry], bounds=None):
    """The configured navigator: planner (default) or the legacy reactive one."""
    from .navigation import Navigator

    if cfg.mode == "reactive" or geometry is None:
        return Navigator(cfg, bounds)
    return PlanningNavigator(cfg, geometry)


__all__ = ["ActivePlan", "Candidate", "PlanningNavigator", "build_navigator"]
