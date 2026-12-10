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

from .config import NavigationConfig
from .crossing import CrossingEvaluator, moving_robots
from .field_geometry import FieldGeometry, NamedPose
from .follower import FollowCommand, make_follower, stopping_speed
from .geometry import wrap_angle
from .navigation import FuelPocket, cluster_fuel, search_rotation
from .planner import CircleObstacle, GridPlanner, PlanResult, path_length, remaining_path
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
        self.geometry = geometry
        self.clock = clock
        #: kind -> measured crossing speed; anything else is impassable.
        self.terrain_limits: Dict[str, float] = {
            k: float(v) for k, v in (cfg.terrain_crossing_speed_mps or {}).items()
            if v is not None and float(v) > 0.0
        }
        self.planner = GridPlanner(
            geometry, cfg.grid_resolution_m, cfg.own_robot_radius_m, cfg.safety_margin_m,
            cfg.wall_margin_extra_m, clock=clock, passable_terrain=frozenset(self.terrain_limits),
            terrain_speed_mps=self.terrain_limits, cruise_speed_mps=cfg.max_speed_mps,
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

    def invalidate_route(self, reason: str) -> None:
        """Forget the current route and any motion history derived from it.

        Called when the field frame itself changed (shove recovery reset the
        odometry-to-field correction): a route planned in the old frame
        leads somewhere else now.  The next plan() is a fresh plan whose
        ``replan_reason`` names ``reason``.
        """
        self.active = None
        if self.crossing is not None:
            self.crossing.reset()
        self._look = None
        self._last_cmd = (0.0, 0.0, 0.0)
        self._pending_replan = reason

    # -- main entry ----------------------------------------------------------

    def plan(
        self,
        pose_estimate: PoseEstimate,
        fuel_tracks: Sequence[Track],
        robot_tracks: Sequence[Track],
        now: float,
    ) -> DesiredMotion:
        dt = 0.0 if self._last_time is None else max(0.0, now - self._last_time)
        self._last_time = now
        decision: Dict[str, Any] = {
            "mode": "planner", "drive_profile": self.drive_profile,
            "goal": None if self.goal is None else self.goal.as_dict(),
            "candidates": [], "selected": None, "obstacles": [],
            "plan": None, "replan_reason": "", "follower": None,
            "planning_ms": 0.0, "deadline_missed": False,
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
        timed = self.crossing is not None
        # In "timed" mode a MOVING robot is not a static wall for the route
        # planner: the crossing check compares positions at the same instant.
        obstacles = self.obstacles(robot_tracks, now, exclude_moving=timed, own=(pose.x, pose.y))
        # The last-resort stopping-distance check still sees every robot
        # where it is now.
        moving_now = self.moving_now(robot_tracks, now) if timed else []
        safety_obstacles = list(obstacles) + moving_now
        decision["obstacles"] = [o.__dict__ for o in obstacles + moving_now]
        decision["crossing_mode"] = self.cfg.crossing_mode

        candidates = self._candidates(pose, fuel_tracks)
        self._remember_target(candidates, now)
        cycle_started = self.clock()
        plans_before = self.plans_total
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
        decision["plans_this_cycle"] = self.plans_total - plans_before
        if self.plans_total > plans_before:
            self.cycle_plan_times_s.append(cycle_plan_s)
            if cycle_plan_s > self.cfg.planning_deadline_s:
                self.deadline_misses += 1
                decision["deadline_missed"] = True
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
                pose, follow.path or active.path, math.hypot(*self._last_cmd[:2]), robot_tracks, now,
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
                motion.omega_radps = moving_omega
        return self._emit(decision, motion, now)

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
        speed = max(math.hypot(*self._last_cmd[:2]), math.hypot(follow.vx, follow.vy))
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
            keep_out = cfg.opponent_radius_m + reach + cfg.own_robot_radius_m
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
        self._look = {"track_id": track.track_id, "facing_since": None}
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
        if self._look is not None:
            # A stop-and-look in progress continues until the robot is seen,
            # forgotten, or its plausible area is clear of our stopping envelope.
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
                    rec = self._look_record(track, unseen, bearing, "continuing look")
                    rec.update(action="stop_look", policy="risk")
                    return rec

        cands = []
        for track in robot_tracks:
            unseen = now - track.last_seen
            if unseen < cfg.unseen_guard_after_s or unseen > cfg.unseen_guard_max_age_s:
                continue
            if self._looked.get(track.track_id) == track.last_seen:
                continue
            if self._last_moving.get(track.track_id, -math.inf) < track.last_seen - cfg.unseen_guard_recent_motion_s:
                continue
            cands.append(track)
        if not cands:
            return None
        rest, _ = remaining_path(follow.path, pose.x, pose.y)
        path = [(pose.x, pose.y)] + [tuple(p) for p in rest[1:]]
        v_now = max(math.hypot(*self._last_cmd[:2]), 0.0)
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
        self._look = {"track_id": track.track_id, "facing_since": None}
        rec.update(action="stop_look",
                   why=(f"even {cfg.max_speed_mps * min(cfg.unseen_guard_speed_fractions):.2f} m/s would bring our "
                        f"stopping envelope within {worst_info['worst_margin_m']:.2f} m of where it could be; "
                        "no clear detour"))
        return rec

    def _lost_disc(self, track, tau: float) -> Tuple[float, float, float]:
        cfg = self.cfg
        vx, vy = (track.vx, track.vy) if track.velocity_valid else (0.0, 0.0)
        v0 = math.hypot(vx, vy)
        dev = min(0.5 * cfg.unseen_robot_accel_mps2 * tau * tau, (cfg.unseen_robot_speed_mps + v0) * tau,
                  cfg.unseen_guard_max_reach_m)
        return track.x + vx * tau, track.y + vy * tau, cfg.opponent_radius_m + dev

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
        result = self.planner.plan((pose.x, pose.y), (selected.x, selected.y), list(obstacles) + extra,
                                   goal_tolerance_m=selected.tolerance_m, max_expansions=cfg.max_expansions,
                                   deadline_s=cfg.max_plan_time_s)
        self.plans_total += 1
        self.plan_times_s.append(result.plan_time_s)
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
                room = (math.hypot(own[0] - x, own[1] - y) - cfg.opponent_radius_m
                        - cfg.own_robot_radius_m - cfg.safety_margin_m)
                growth = max(0.0, min(growth, room))
            radius = cfg.opponent_radius_m + growth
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
        result = self.planner.plan((pose.x, pose.y), (target.x, target.y), swept,
                                   goal_tolerance_m=target.tolerance_m, max_expansions=self.cfg.max_expansions,
                                   deadline_s=self.cfg.max_plan_time_s)
        self.plans_total += 1
        self.plan_times_s.append(result.plan_time_s)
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
        for cluster in cluster_fuel(fuel_tracks, cfg.cluster_radius_m):
            weights = [max(t.confidence, 1e-6) for t in cluster]
            total = sum(weights)
            x = sum(t.x * w for t, w in zip(cluster, weights)) / total
            y = sum(t.y * w for t, w in zip(cluster, weights)) / total
            ids = sorted(t.track_id for t in cluster)
            c = Candidate("fuel:" + ",".join(map(str, ids)), "fuel_pocket", x, y,
                          count=len(cluster), track_ids=ids,
                          tolerance_m=cfg.arrive_tolerance_m)
            c.mean_confidence = sum(t.confidence for t in cluster) / len(cluster)
            c.distance_m = math.hypot(x - pose.x, y - pose.y)
            c.heading_error_rad = abs(wrap_angle(math.atan2(y - pose.y, x - pose.x) - pose.theta))
            # Desirability: NO obstacle terms.  Feasibility is separate.
            c.terms = {
                "density": cfg.weight_density * (len(cluster) - 1),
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
            if c.kind == "fuel_pocket" and (
                set(c.track_ids) & set(current.track_ids)
                or math.hypot(c.x - current.x, c.y - current.y) <= self.cfg.cluster_radius_m
            ):
                return c
        return None

    # -- feasibility, hysteresis, replanning -------------------------------

    def _plan_to(self, pose, c: Candidate, obstacles, budget_left: float) -> PlanResult:
        result = self.planner.plan(
            (pose.x, pose.y), (c.x, c.y), obstacles,
            goal_tolerance_m=c.tolerance_m,
            max_expansions=self.cfg.max_expansions,
            deadline_s=max(budget_left, 0.0),
        )
        self.plans_total += 1
        self.plan_times_s.append(result.plan_time_s)
        c.planned = True
        c.feasible = result.ok
        if result.ok:
            c.path_length_m = result.length_m
            c.detour_m = max(0.0, result.length_m - c.distance_m)
            c.score = c.desirability - self.cfg.weight_distance * c.detour_m
        else:
            c.rejected = f"no_route:{result.reason}"
        return result

    def _path_still_valid(self, pose, obstacles) -> Tuple[bool, str]:
        active = self.active
        if active is None:
            return False, "no_plan"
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
        planned = 0
        ordered = sorted(candidates, key=lambda c: (c is not current, -c.desirability))
        for c in ordered:
            if c.rejected:
                continue
            if planned >= cfg.max_candidates_planned:
                c.rejected = "not_planned:candidate_limit"
                continue
            budget_left = cfg.max_plan_time_s - (self.clock() - started)
            if budget_left <= 0:
                c.rejected = "not_planned:planning_time_budget"
                continue
            result = self._plan_to(pose, c, obstacles, budget_left)
            planned += 1
            if not result.ok:
                continue
            if best is None or (c.score or 0.0) > (best.score or 0.0):
                best, best_result = c, result

        # Hysteresis: keep the current target unless the best one is clearly
        # better AND we have held the current one long enough.
        if current is not None and current.feasible and best is not None and best is not current:
            held = now - self._target_since
            if held < cfg.target_min_dwell_s or (best.score or 0) < (current.score or 0) + cfg.target_switch_margin:
                best.rejected = (
                    f"hysteresis:kept_current(margin {((best.score or 0) - (current.score or 0)):.2f}"
                    f" < {cfg.target_switch_margin}, held {held:.2f}s)"
                )
                best = current
                best_result = None  # re-plan stored below
        if best is not None and best_result is None:
            best_result = self._plan_to(pose, best, obstacles, cfg.max_plan_time_s)
            if not best_result.ok:
                best = None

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

    def _no_target(self, pose, candidates, obstacles, now) -> DesiredMotion:
        cfg = self.cfg
        moving_omega, stationary_omega = search_rotation(cfg)
        decision = self.last_decision
        reasons = sorted({c.rejected for c in candidates if c.rejected})
        if self.goal is not None:
            why = reasons[0] if reasons else "unknown"
            return DesiredMotion.stopped(f"no route to goal {self.goal.name}: {why}", "no_route")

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
                if moving_omega and self.drive_profile == "holonomic":
                    omega = moving_omega
                return DesiredMotion(vx, vy, omega,
                                     reason="no reachable fuel; moving to search point" +
                                     (f" ({', '.join(reasons)})" if reasons else ""),
                                     target=point, confidence=0.0, field_relative=follow.field_relative,
                                     stamp=now, plan_id=self.active.plan_id, drive_profile=self.drive_profile)
            reasons.append(f"search_point:{result.reason}")

        detail = f" ({', '.join(reasons)})" if reasons else ""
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
        terrain = self.terrain_cap(pose, follow.path, math.hypot(*self._last_cmd[:2]))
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

    def _emit(self, decision: Dict[str, Any], motion: DesiredMotion, now: float) -> DesiredMotion:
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
