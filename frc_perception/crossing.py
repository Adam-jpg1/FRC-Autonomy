"""Timing-aware crossing decisions: where will WE be when THEY are there?

The route planner (:mod:`planner`) answers "is there a corridor?".  For a
robot that is MOVING, the honest question is about time: our rover and the
other robot are both moving, and what matters is the distance between them
at the SAME future instant.  Sweeping the other robot's future positions
into a static wall (the ``"swept"`` crossing mode, kept for comparison)
blocks a corridor the rover would only reach after the robot has left it,
and forces detours or stops that are not needed.

Per planning cycle, for every moving robot track (using ONLY the track's
current estimate -- the decision never sees simulation ground truth):

1. **Own motion along the route.**  :func:`simulate_route` steps our rover
   along the path the follower is consuming with the configured
   acceleration, braking deceleration, turn rate (turn-in-place for a
   differential rover, a corner speed cap otherwise) and a stop at the
   end of the path.  A speed cap may be applied for a limited time.
2. **Their motion.**  Constant velocity from the track's last fix, with an
   uncertainty radius that grows with prediction time (bounded).
3. **Clearance at the same instant** -- centre distance minus both radii,
   the margin and the uncertainty -- minimum over the horizon.
4. **Options** (all scored by estimated time to the end of the route):

   * ``continue``  -- follow the route as planned;
   * ``yield``     -- cap our speed (half, quarter, or stop) for a short
     time, then resume along the SAME route;
   * ``detour``    -- a new route around the robot's swept positions,
     itself checked at the same instants;
   * ``hold``      -- nothing is clear: brake to a stop and say so.

5. **Commitment.**  The current maneuver is kept while it remains
   feasible.  A yield ends (``resume``) as soon as continuing is clear;
   any maneuver that becomes infeasible is replaced on the same cycle.

Everything is recorded for the display: the other robot's estimated
position and short predicted motion, every option with its minimum
clearance and when, and the chosen action.

Limits of this model (say them out loud): the other robot is assumed to
keep its current velocity, which is why the evaluation is repeated every
cycle -- when it brakes or turns, the next estimate changes and so may the
decision.  The rover model is the configured limits, not a measured
drivetrain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import NavigationConfig
from .geometry import wrap_angle
from .types import Track


def robot_radius(track, cfg) -> float:
    """Physical occupancy radius of a robot track.

    The track's own extent (set by the footprint model from its bumper
    measurements) when known, else the configured opponent radius.  Never
    smaller than the configured radius.
    """
    extent = getattr(track, "radius_m", None)
    return max(cfg.opponent_radius_m, extent) if extent else cfg.opponent_radius_m

Point = Tuple[float, float]


@dataclass
class MovingRobot:
    track_id: int
    x: float
    y: float
    vx: float
    vy: float
    #: Time of the estimate (the track's last fix).
    t0: float
    radius_m: float
    maneuver: bool = False

    def at(self, t_abs: float) -> Point:
        dt = max(0.0, t_abs - self.t0)
        return (self.x + self.vx * dt, self.y + self.vy * dt)

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass
class Trajectory:
    """Our predicted motion: samples (t_rel, x, y, v) along a path."""

    samples: List[Tuple[float, float, float, float]]
    #: Estimated time to the end of the path (may extrapolate past the horizon).
    time_to_end_s: float
    #: Seconds spent (nearly) stopped within the horizon.
    stopped_s: float
    reached_end: bool


@dataclass
class Option:
    name: str  # continue | yield | detour | hold
    feasible: bool = False
    min_margin_m: float = math.inf  # clearance minus requirement; >= 0 is clear
    min_clearance_m: float = math.inf  # edge-to-edge distance at the closest instant
    at_t_s: Optional[float] = None
    robot_id: Optional[int] = None
    time_to_goal_s: float = math.inf
    stopped_s: float = 0.0
    speed_cap_mps: Optional[float] = None
    cap_for_s: Optional[float] = None
    path: Optional[List[Point]] = None
    trajectory: Optional[Trajectory] = None
    note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        def r(v, n=3):
            return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(v, n)
        return {
            "name": self.name, "feasible": self.feasible, "min_margin_m": r(self.min_margin_m),
            "min_clearance_m": r(self.min_clearance_m), "at_t_s": r(self.at_t_s, 2),
            "robot_id": self.robot_id, "time_to_goal_s": r(self.time_to_goal_s, 2),
            "stopped_s": r(self.stopped_s, 2), "speed_cap_mps": r(self.speed_cap_mps),
            "cap_for_s": r(self.cap_for_s, 2), "note": self.note,
        }


@dataclass
class CrossingDecision:
    action: str = "none"  # none | continue | yield | detour | hold
    #: "kept" | "resume" | "switch" | "new" | "" (no interaction)
    transition: str = ""
    speed_cap_mps: Optional[float] = None
    detour_path: Optional[List[Point]] = None
    reason: str = ""
    record: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Own motion
# ---------------------------------------------------------------------------


def _resample(path: Sequence[Point], ds: float) -> Tuple[List[Point], List[float]]:
    points: List[Point] = [tuple(path[0])]
    arcs = [0.0]
    for (ax, ay), (bx, by) in zip(path, path[1:]):
        seg = math.hypot(bx - ax, by - ay)
        n = max(1, int(math.ceil(seg / ds)))
        for i in range(1, n + 1):
            t = i / n
            points.append((ax + (bx - ax) * t, ay + (by - ay) * t))
            arcs.append(arcs[-1] + seg / n)
    return points, arcs


def simulate_route(
    cfg: NavigationConfig,
    pose: Tuple[float, float, float],
    path: Sequence[Point],
    v0: float,
    horizon_s: float,
    dt: float,
    cap: Optional[Tuple[float, float]] = None,
    cruise: Optional[float] = None,
) -> Trajectory:
    """Step our rover along ``path`` within the configured limits.

    ``cap = (speed, duration_s)`` caps the speed for the first ``duration``
    seconds (reached at the braking limit, not instantly).  The path is
    followed exactly; a differential rover first turns in place if the
    route starts beyond its turn-in-place threshold, and every corner caps
    the speed so the turn rate and acceleration limits are respected.
    """
    x0, y0, theta = pose
    cruise = cfg.max_speed_mps if cruise is None else cruise
    pts = [(x0, y0)] + [tuple(p) for p in path]
    # Drop leading waypoints that are (nearly) where we are: the follower's
    # path starts at the closest point on the route, often a few mm to the
    # side, and that sideways stub must not read as "turn 90 degrees first".
    while len(pts) > 2 and math.hypot(pts[1][0] - x0, pts[1][1] - y0) < 0.15:
        pts.pop(1)
    samples: List[Tuple[float, float, float, float]] = []
    if len(pts) < 2 or math.hypot(pts[-1][0] - x0, pts[-1][1] - y0) < 1e-3:
        n = int(round(horizon_s / dt))
        return Trajectory([(k * dt, x0, y0, 0.0) for k in range(n + 1)], 0.0, horizon_s, True)

    ds = 0.05
    res, arcs = _resample(pts, ds)
    total = arcs[-1]
    # Speed limit by arc length: cruise, corners, stop at the end.
    vmax = [cruise] * len(res)
    seg_heads = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(pts, pts[1:])]
    seg_arcs = [0.0]
    for a, b in zip(pts, pts[1:]):
        seg_arcs.append(seg_arcs[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    lookahead = max(cfg.lookahead_m, 0.2)
    for k in range(1, len(seg_heads)):
        phi = abs(wrap_angle(seg_heads[k] - seg_heads[k - 1]))
        if phi < 1e-3:
            continue
        # Turn rate: the heading change phi happens over ~lookahead of travel.
        v_turn = cfg.max_omega_radps * lookahead / phi
        # Acceleration: the velocity vector changes by 2 v sin(phi/2) in that time.
        v_acc = math.sqrt(max(cfg.max_accel_mps2, 1e-3) * lookahead / max(2.0 * math.sin(phi / 2.0), 1e-3))
        v_corner = max(0.1, min(v_turn, v_acc))
        if cfg.drive_profile == "differential" and phi > cfg.diff_turn_in_place_rad:
            v_corner = 0.0  # the follower stops and turns in place
        corner_s = seg_arcs[k]
        for i, s in enumerate(arcs):
            if abs(s - corner_s) <= ds * 0.5 + 1e-9:
                vmax[i] = min(vmax[i], v_corner)
    vmax[-1] = 0.0
    decel = max(cfg.max_decel_mps2, 1e-3)
    for i in range(len(res) - 2, -1, -1):
        vmax[i] = min(vmax[i], math.sqrt(vmax[i + 1] ** 2 + 2.0 * decel * (arcs[i + 1] - arcs[i])))

    # Turn-in-place time at corners for a differential rover (and at the start).
    turn_at: Dict[int, float] = {}
    if cfg.drive_profile == "differential":
        heads = [theta] + seg_heads
        for k in range(len(seg_heads)):
            phi = abs(wrap_angle(heads[k + 1] - heads[k]))
            if phi > cfg.diff_turn_in_place_rad or (k == 0 and phi > cfg.diff_turn_in_place_rad):
                turn_at[k] = (phi - 0.5 * cfg.diff_turn_in_place_rad) / max(cfg.max_omega_radps, 1e-3)

    def limit_at(s: float) -> float:
        i = min(len(arcs) - 1, max(0, int(s / ds)))
        # arcs are ~uniform within a segment; search locally for safety
        while i + 1 < len(arcs) and arcs[i + 1] <= s:
            i += 1
        while i > 0 and arcs[i] > s:
            i -= 1
        return vmax[min(i + 1, len(vmax) - 1)] if i + 1 < len(vmax) else 0.0

    def point_at(s: float) -> Point:
        s = min(max(s, 0.0), total)
        for k in range(len(seg_arcs) - 1):
            if s <= seg_arcs[k + 1] + 1e-12:
                a, b = pts[k], pts[k + 1]
                seg = seg_arcs[k + 1] - seg_arcs[k]
                u = 0.0 if seg <= 0 else (s - seg_arcs[k]) / seg
                return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
        return pts[-1]

    accel = max(cfg.max_accel_mps2, 1e-3)
    t, s, v = 0.0, 0.0, max(0.0, v0)
    turning_left = 0.0
    seg_index = 0
    if 0 in turn_at:
        turning_left = turn_at.pop(0)
        v = 0.0
    stopped = 0.0
    reached = False
    t_end: Optional[float] = None
    while True:
        x, y = point_at(s)
        samples.append((t, x, y, v))
        if t >= horizon_s - 1e-9:
            break
        if s >= total - 1e-6:
            reached = True
            if t_end is None:
                t_end = t
        # Corner turn-in-place for a differential rover.
        while seg_index + 1 < len(seg_arcs) - 1 and s >= seg_arcs[seg_index + 1] - 1e-6:
            seg_index += 1
            if seg_index in turn_at:
                turning_left = turn_at.pop(seg_index)
        if turning_left > 0.0:
            turning_left -= dt
            v = 0.0
            stopped += dt
            t += dt
            continue
        target = limit_at(s)
        if cap is not None and t < cap[1]:
            target = min(target, cap[0])
        if target > v:
            v = min(target, v + accel * dt)
        else:
            v = max(target, v - decel * dt)
        if v < 0.05:
            stopped += dt
        s = min(total, s + v * dt)
        t += dt
    if t_end is None:
        remaining = total - s
        t_end = horizon_s + (remaining / cruise if cruise > 0 else math.inf)
    return Trajectory(samples, t_end, stopped, reached)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def moving_robots(cfg: NavigationConfig, tracks: Sequence[Track], now: float,
                  ignore_age: bool = False) -> List[MovingRobot]:
    out = []
    for track in tracks:
        if not track.velocity_valid:
            continue
        speed = math.hypot(track.vx, track.vy)
        if speed < cfg.crossing_min_robot_speed_mps:
            continue
        sigma = getattr(track, "velocity_sigma", math.inf)
        if math.isfinite(sigma) and speed < cfg.crossing_speed_sigmas * sigma:
            continue  # not distinguishable from a parked robot's noise
        if not ignore_age and now - track.last_seen > cfg.crossing_max_track_age_s:
            continue
        out.append(MovingRobot(track.track_id, track.x, track.y, track.vx, track.vy, track.last_seen,
                               robot_radius(track, cfg), bool(getattr(track, "maneuver", False))))
    return out


def check_trajectory(
    cfg: NavigationConfig, traj: Trajectory, robots: Sequence[MovingRobot], now: float
) -> Tuple[float, float, Optional[float], Optional[int]]:
    """(min margin, min edge clearance, when, which robot) at SAME instants."""
    worst_margin, worst_clear, when, who = math.inf, math.inf, None, None
    for robot in robots:
        stale = max(0.0, now - robot.t0)
        growth_rate = cfg.crossing_uncertainty_mps * (2.0 if robot.maneuver else 1.0)
        for t, x, y, _v in traj.samples:
            ox, oy = robot.at(now + t)
            edge = math.hypot(x - ox, y - oy) - cfg.own_robot_radius_m - robot.radius_m
            growth = min(cfg.crossing_max_uncertainty_m, growth_rate * (t + stale))
            margin = edge - cfg.crossing_margin_m - growth
            if margin < worst_margin:
                worst_margin, worst_clear, when, who = margin, edge, t, robot.track_id
    return worst_margin, worst_clear, when, who


class CrossingEvaluator:
    """Chooses continue / yield / detour / hold and remembers the choice."""

    def __init__(self, cfg: NavigationConfig) -> None:
        self.cfg = cfg
        self.maneuver: str = "continue"
        self.maneuver_since: float = -math.inf
        self.cap: Optional[float] = None
        self.switches = 0
        self.history: List[Tuple[float, str, str]] = []

    def reset(self) -> None:
        self.maneuver, self.cap = "continue", None

    def _option(self, name: str, pose, path, v0, robots, now, cap=None, note="") -> Option:
        cfg = self.cfg
        traj = simulate_route(cfg, pose, path, v0, cfg.crossing_horizon_s, cfg.crossing_dt_s, cap)
        margin, clear, when, who = check_trajectory(cfg, traj, robots, now)
        return Option(
            name=name, feasible=margin >= 0.0, min_margin_m=margin, min_clearance_m=clear,
            at_t_s=when, robot_id=who, time_to_goal_s=traj.time_to_end_s, stopped_s=traj.stopped_s,
            speed_cap_mps=None if cap is None else cap[0], cap_for_s=None if cap is None else cap[1],
            path=list(path), trajectory=traj, note=note,
        )

    def evaluate(
        self,
        pose,
        path: Sequence[Point],
        v_now: float,
        tracks: Sequence[Track],
        now: float,
        plan_detour: Callable[[], Optional[List[Point]]],
    ) -> CrossingDecision:
        cfg = self.cfg
        robots = moving_robots(cfg, tracks, now)
        p = (pose.x, pose.y, pose.theta)
        record: Dict[str, Any] = {
            "mode": "timed", "horizon_s": cfg.crossing_horizon_s, "robots": [], "options": [],
            "previous": self.maneuver,
        }
        for robot in robots:
            pred = []
            k = 0.0
            while k <= cfg.crossing_display_s + 1e-9:
                x, y = robot.at(now + k)
                pred.append([round(k, 2), round(x, 3), round(y, 3)])
                k += 0.25
            record["robots"].append({
                "track_id": robot.track_id, "x": robot.x, "y": robot.y, "vx": robot.vx, "vy": robot.vy,
                "speed_mps": round(robot.speed, 3), "estimate_age_s": round(now - robot.t0, 3),
                "maneuver": robot.maneuver, "radius_m": robot.radius_m, "predicted": pred,
            })
        if not robots or not path:
            prev = self.maneuver
            self.maneuver, self.cap = "continue", None
            decision = CrossingDecision("none", "resume" if prev in ("yield", "hold") else "",
                                        reason="no moving robot tracked")
            record.update({"chosen": "none", "transition": decision.transition, "why": decision.reason})
            decision.record = record
            return decision

        options: List[Option] = []
        cont = self._option("continue", p, path, v_now, robots, now)
        options.append(cont)
        prev = self.maneuver
        slack, resume = cfg.crossing_keep_slack_m, cfg.crossing_resume_margin_m

        def need(o: Option) -> float:
            """Margin an option needs to be chosen this cycle (hysteresis)."""
            if o.name == prev and (o.name != "yield" or o.speed_cap_mps == self.cap):
                return -slack           # keeping the current maneuver
            if prev in ("yield", "hold"):
                return resume           # leaving a slowdown or stop
            return 0.0                  # switching away from continue/detour

        chosen: Optional[Option] = None
        transition = ""
        why = ""
        # The route being followed IS the detour while a detour is active.
        cont_as = "detour" if prev == "detour" else "continue"
        cont_need = need(Option(cont_as))
        if cont.min_margin_m >= cont_need:
            chosen = cont
            transition = ("kept" if prev in ("continue", "detour")
                          else "resume" if prev in ("yield", "hold") else "switch")
            why = (f"{'following the detour' if prev == 'detour' else 'continuing'} clears robot "
                   f"#{cont.robot_id} by {cont.min_clearance_m:.2f} m at +{cont.at_t_s:.1f} s")
        else:
            if cont.min_margin_m >= 0.0:
                cont.note = f"clear by {cont.min_margin_m:.2f} m; resuming needs {resume:.2f} m"
            candidates: List[Option] = []
            caps = [f * cfg.max_speed_mps for f in cfg.crossing_yield_speed_fractions]
            first_yield: Optional[Option] = None
            for vcap in caps:
                for dur in cfg.crossing_yield_durations_s:
                    o = self._option("yield", p, path, v_now, robots, now, cap=(vcap, dur),
                                     note=f"cap {vcap:.2f} m/s for {dur:.1f} s, then resume")
                    first_yield = first_yield or o
                    if o.min_margin_m >= need(o):
                        candidates.append(o)
                        options.append(o)
                        break  # shortest clear duration for this cap
            if not candidates and first_yield is not None:
                options.append(first_yield)
            dpath = plan_detour()
            if dpath:
                detour = self._option("detour", p, dpath, v_now, robots, now,
                                      note="route around the robot's swept positions")
                options.append(detour)
                if detour.min_margin_m >= need(detour):
                    candidates.append(detour)
            else:
                options.append(Option("detour", note="no route around the swept positions"))
            kept = [o for o in candidates if o.name == prev and (o.name != "yield" or o.speed_cap_mps == self.cap)]
            if kept:
                # A new detour while on a detour is a new route, not "kept".
                chosen, transition = kept[0], ("switch" if kept[0].name == "detour" else "kept")
            elif candidates:
                def cost(o: Option) -> float:
                    return (o.time_to_goal_s + cfg.crossing_stop_penalty * o.stopped_s
                            + (cfg.crossing_detour_penalty_s if o.name == "detour" else 0.0))
                chosen = min(candidates, key=cost)
                transition = "new" if prev == "continue" else "switch"
            if chosen is not None:
                lead = (f"continuing would pass robot #{cont.robot_id} at "
                        f"{max(cont.min_clearance_m, 0.0):.2f} m (+{cont.at_t_s:.1f} s)")
                if chosen.name == "yield":
                    why = f"{lead}; {chosen.note} clears it by {chosen.min_clearance_m:.2f} m"
                else:
                    why = f"{lead}; detour clears it by {chosen.min_clearance_m:.2f} m"
            else:
                # Nothing meets the margin.  Pick the LEAST BAD by predicted
                # clearance -- braking is not automatically safest: braking
                # late can stop us in the robot's path when continuing would
                # pass ahead of it.  A stop wins ties (within 5 cm).
                hold = self._option("hold", p, path, v_now, robots, now, cap=(0.0, cfg.crossing_horizon_s),
                                    note="brake to a stop")
                options.append(hold)
                pool = [o for o in options if o.trajectory is not None]
                best = max(pool, key=lambda o: o.min_margin_m)
                chosen = hold if hold.min_margin_m >= best.min_margin_m - 0.05 else best
                transition = ("kept" if chosen.name == prev else "new" if prev == "continue" else "switch")
                if chosen is hold:
                    why = (f"no option clear enough: continuing would pass robot #{cont.robot_id} at "
                           f"{max(cont.min_clearance_m, 0.0):.2f} m; slowing and detouring do not clear it; "
                           f"braking to a stop (closest {max(hold.min_clearance_m, 0.0):.2f} m)")
                else:
                    why = (f"no option clear enough; least bad is {chosen.name} "
                           f"(closest {max(chosen.min_clearance_m, 0.0):.2f} m) -- braking now would come to "
                           f"{max(hold.min_clearance_m, 0.0):.2f} m")

        label = "detour" if (chosen is cont and prev == "detour") else chosen.name
        if transition in ("switch", "new"):
            self.switches += 1
        if label != prev:
            self.maneuver_since = now
            self.history.append((now, prev, label))
        self.maneuver = label
        self.cap = chosen.speed_cap_mps if label == "yield" else (0.0 if label == "hold" else None)

        record["options"] = [o.as_dict() for o in options]
        record["chosen"] = label
        record["chosen_index"] = next((k for k, o in enumerate(options) if o is chosen), None)
        record["transition"] = transition
        record["why"] = why
        record["speed_cap_mps"] = self.cap
        record["switches"] = self.switches
        traj = chosen.trajectory
        if traj is not None:
            record["own_predicted"] = [[round(t, 2), round(x, 3), round(y, 3), round(v, 3)]
                                       for (t, x, y, v) in traj.samples[:: max(1, int(0.25 / cfg.crossing_dt_s))]
                                       if t <= cfg.crossing_display_s + 1e-9]
        decision = CrossingDecision(
            action=label, transition=transition, speed_cap_mps=self.cap,
            # Only a NEW detour route is handed back for adoption.
            detour_path=chosen.path if (chosen.name == "detour" and chosen is not cont) else None,
            reason=why, record=record,
        )
        return decision


__all__ = ["CrossingDecision", "CrossingEvaluator", "MovingRobot", "Option", "Trajectory",
           "check_trajectory", "moving_robots", "simulate_route"]
