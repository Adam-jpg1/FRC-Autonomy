"""K10/K11: the goal the Jetson suggests to the team's Autopilot (Option A).

Pure Python (no numpy needed): importable on a laptop with nothing else.

The team's ``Autopilot.goTo(goal)`` chooses short-range alignment for starts within
0.75 m and PathPlanner for longer moves.  For fuel that would stop the intake on top of the pocket, so the
goal is placed ``drive_through_m`` past the pocket along the approach
(K11), clamped inside the field and out of navgrid-blocked cells.  Small position changes may reuse a safe endpoint when heading, goal kind
and target identity agree. Each cycle still has a new NT timestamp.

Nothing here moves the robot.  The team's code decides whether to act on
the goal (button held, goal valid, heartbeat advancing).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import JetsonOutputConfig
from .nt_structs import encode_pose2d
from .types import Pose2d

Point = Tuple[float, float]


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


#: Jetson/RobotTracks layout (docs/COLLISION_INTERFACE.md):
#:   [version, stride, count, then count rows of
#:    id, x, y, vx, vy, radius, age_s, sigma_m, flags]
#: x, y: field-frame centre (blue origin, m) at the LAST observation.
#: vx, vy: field-frame velocity (m/s), 0 when flags lacks VELOCITY_VALID.
#: radius: physical occupancy radius around the centre (m).
#: age_s: seconds from the last observation to this publication (Jetson
#:   clock); the reader adds its own age of the message.
#: sigma_m: prediction uncertainty radius at age_s (not the robot size).
ROBOT_TRACKS_VERSION = 1
ROBOT_TRACKS_STRIDE = 9
ROBOT_TRACK_VELOCITY_VALID = 1
ROBOT_TRACK_PARTIAL = 2


@dataclass(frozen=True)
class RobotTrackRow:
    track_id: int
    x: float
    y: float
    vx: float
    vy: float
    radius_m: float
    age_s: float
    sigma_m: float
    velocity_valid: bool
    partial: bool = False


def encode_robot_tracks(rows: Sequence[RobotTrackRow]) -> List[float]:
    out: List[float] = []
    count = 0
    for r in rows:
        vx, vy = (r.vx, r.vy) if r.velocity_valid else (0.0, 0.0)
        vals = (float(r.track_id), r.x, r.y, vx, vy, r.radius_m, max(0.0, r.age_s), max(0.0, r.sigma_m))
        if not all(math.isfinite(v) for v in vals) or r.radius_m <= 0:
            continue
        flags = (ROBOT_TRACK_VELOCITY_VALID if r.velocity_valid else 0) | (ROBOT_TRACK_PARTIAL if r.partial else 0)
        out.extend((*(float(v) for v in vals), float(flags)))
        count += 1
    return [float(ROBOT_TRACKS_VERSION), float(ROBOT_TRACKS_STRIDE), float(count), *out]


def decode_robot_tracks(flat: Sequence[float]) -> Optional[List[RobotTrackRow]]:
    """Inverse of encode_robot_tracks; None if the header or length is wrong."""
    if len(flat) < 3 or flat[0] != ROBOT_TRACKS_VERSION or flat[1] != ROBOT_TRACKS_STRIDE:
        return None
    n = int(flat[2])
    if n < 0 or len(flat) != 3 + n * ROBOT_TRACKS_STRIDE:
        return None
    rows = []
    for i in range(n):
        v = flat[3 + i * ROBOT_TRACKS_STRIDE: 3 + (i + 1) * ROBOT_TRACKS_STRIDE]
        flags = int(v[8])
        rows.append(RobotTrackRow(int(v[0]), v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                                  bool(flags & ROBOT_TRACK_VELOCITY_VALID), bool(flags & ROBOT_TRACK_PARTIAL)))
    return rows


@dataclass
class GoalRequest:
    """What the navigator wants this cycle."""

    pose_valid: bool
    robot: Pose2d
    target: Optional[Point]
    #: Where the approach comes from (the path point before the target, or
    #: the robot): the drive-through continues along this direction.
    approach_from: Optional[Point] = None
    #: "fuel_pocket" (drive through) | "goal" (exact pose) | "search_point"
    #: | "search_turn" (turn in place at the robot, to look around).
    kind: str = "fuel_pocket"
    final_heading: Optional[float] = None
    reason: str = ""
    #: (x, y, radius) of every robot the Jetson tracks (all alliances).
    robots: Sequence[Tuple[float, float, float]] = ()
    #: Set when something other than the pose makes the goal unusable
    #: (localization recovery, no authorization, ...).
    blocked_reason: str = ""
    #: search_turn: +1 turn left (counter-clockwise), -1 turn right.
    search_direction: int = 0
    target_key: str = ""
    #: Versioned per-robot rows for Jetson/RobotTracks (see RobotTrackRow).
    tracks: Sequence["RobotTrackRow"] = ()


@dataclass
class GoalOutput:
    goal: Optional[Pose2d]
    valid: bool
    reason: str
    heartbeat: int
    robots: List[float] = field(default_factory=list)
    #: True when the published goal changed this cycle (new pose, or a
    #: validity change). NT repeats the held pose with a fresh decision stamp.
    changed: bool = False
    #: The pocket/pose the goal was derived from (for the decision view).
    target: Optional[Point] = None
    #: How far the published goal is past the target (m).
    drive_through_m: float = 0.0
    #: Which kind of request produced it ("fuel_pocket", "search_turn", ...).
    kind: str = ""
    #: Jetson/RobotTracks payload (encode_robot_tracks layout).
    robot_tracks: List[float] = field(default_factory=lambda: encode_robot_tracks(()))

    def as_payload(self) -> Dict[str, Any]:
        g = self.goal or Pose2d(math.nan, math.nan, math.nan)
        return {
            "goal": [g.x, g.y, g.theta],
            "goal_struct": encode_pose2d(g.x, g.y, g.theta),
            "goal_valid": bool(self.valid),
            "goal_reason": self.reason,
            "heartbeat": int(self.heartbeat),
            "robots": list(self.robots),
            "robot_tracks": list(self.robot_tracks),
            "changed": bool(self.changed),
        }


class GoalOutputBuilder:
    def __init__(self, cfg: JetsonOutputConfig, field_size: Optional[Point] = None,
                 robot_radius_m: float = 0.0, navgrid: Any = None) -> None:
        self.cfg = cfg
        self.field_size = field_size
        self.robot_radius_m = max(0.0, float(robot_radius_m))
        self.navgrid = navgrid
        self.heartbeat = 0
        self.published: Optional[Pose2d] = None
        self.published_valid = False
        self.published_key = ""
        self.last: Optional[GoalOutput] = None

    # -- geometry ------------------------------------------------------------

    def _clamp(self, x: float, y: float) -> Point:
        if self.field_size is None:
            return x, y
        m = self.robot_radius_m
        length, width = self.field_size
        return min(max(x, m), length - m), min(max(y, m), width - m)

    def _blocked(self, x: float, y: float) -> bool:
        return self.navgrid is not None and bool(self.navgrid.blocked_at(x, y))

    def _slide_ok(self, req: GoalRequest, x: float, y: float) -> bool:
        """Motion-reference mode only: a short reposition move that starts
        inside a blocked navgrid cell may end in one if it is no deeper than
        the robot already is (sliding along or out of a keep-out buffer we
        were placed in).  Java follows the velocity reference, not a
        PathPlanner path, in that mode; in endpoint mode PathPlanner would be
        asked to plan to a blocked goal, so it stays refused."""
        if req.kind != "reposition" or not self.cfg.motion_reference or self.navigator_grid is None:
            return False
        here = float(self.navigator_grid.signed_distance(req.robot.x, req.robot.y))
        there = float(self.navigator_grid.signed_distance(x, y))
        return here <= 0.0 and there >= here - 1e-3

    @property
    def navigator_grid(self):
        return self.navgrid

    def _place(self, req: GoalRequest) -> Tuple[Optional[Pose2d], str, float]:
        tx, ty = req.target  # type: ignore[misc]
        if req.kind != "fuel_pocket":
            x, y = self._clamp(tx, ty)
            if self._blocked(x, y) and not self._slide_ok(req, x, y):
                return None, f"goal ({x:.2f}, {y:.2f}) is in a navgrid-blocked cell", 0.0
            heading = req.final_heading
            if heading is None:
                heading = math.atan2(ty - req.robot.y, tx - req.robot.x)
            return Pose2d(x, y, heading), "", 0.0
        fx, fy = req.approach_from if req.approach_from is not None else (req.robot.x, req.robot.y)
        dx, dy = tx - fx, ty - fy
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            ux, uy = math.cos(req.robot.theta), math.sin(req.robot.theta)
        else:
            ux, uy = dx / dist, dy / dist
        heading = math.atan2(uy, ux)  # front intake faces the fuel
        if self._blocked(tx, ty) or self._blocked(*self._clamp(tx, ty)):
            # FUEL against a structure lies in a blocked cell, but the intake is
            # at the front bumper: approach from the nearest free point back
            # along the approach line, if it is within intake reach.
            step = max(1e-3, self.cfg.blocked_pullback_step_m)
            back = step
            while back <= self.cfg.blocked_target_reach_m + 1e-9:
                x, y = self._clamp(tx - ux * back, ty - uy * back)
                if not self._blocked(x, y) and math.hypot(x - tx, y - ty) <= self.cfg.blocked_target_reach_m:
                    return Pose2d(x, y, heading), "", -math.hypot(x - tx, y - ty)
                back += step
            return None, (f"fuel target ({tx:.2f}, {ty:.2f}) is in a navgrid-blocked cell "
                          f"more than {self.cfg.blocked_target_reach_m:.2f} m from free floor"), 0.0
        step = max(1e-3, self.cfg.blocked_pullback_step_m)
        d = max(0.0, self.cfg.drive_through_m)
        while True:
            x, y = self._clamp(tx + ux * d, ty + uy * d)
            if not self._blocked(x, y):
                return Pose2d(x, y, heading), "", math.hypot(x - tx, y - ty)
            if d <= 0.0:
                return None, "no free cell between the fuel and the drive-through point", 0.0
            d = max(0.0, d - step)

    def _search_turn(self, req: GoalRequest) -> Pose2d:
        """Option A cannot command a rotation rate, only a pose: turn in place
        by stepping the goal heading, holding each step until it is reached."""
        direction = 1 if req.search_direction >= 0 else -1
        prev = self.published if (self.published_valid and self.last is not None
                                  and self.last.kind == "search_turn") else None
        reached = math.radians(self.cfg.search_turn_reached_deg)
        if prev is not None and abs(_wrap(prev.theta - req.robot.theta)) > reached:
            return Pose2d(req.robot.x, req.robot.y, prev.theta)
        heading = _wrap(req.robot.theta + direction * math.radians(self.cfg.search_turn_step_deg))
        return Pose2d(req.robot.x, req.robot.y, heading)

    # -- per cycle -----------------------------------------------------------

    def update(self, req: GoalRequest, now: float) -> GoalOutput:
        self.heartbeat += 1
        robots: List[float] = []
        for x, y, r in req.robots:
            if all(math.isfinite(v) for v in (x, y, r)):
                robots.extend((float(x), float(y), float(r)))

        goal: Optional[Pose2d] = None
        reason = req.reason
        drive = 0.0
        if not req.pose_valid:
            reason = "pose invalid" + (f": {req.reason}" if req.reason else "")
        elif req.blocked_reason:
            reason = req.blocked_reason
        elif req.kind == "search_turn":
            goal = self._search_turn(req)
            reason = req.reason or "searching: turn in place"
        elif req.target is None:
            reason = req.reason or "no target"
        else:
            goal, why, drive = self._place(req)
            if goal is None:
                reason = why
        valid = goal is not None

        changed = False
        if not valid:
            changed = self.published_valid
            self.published_valid = False
            out_goal = self.published  # keep the last pose; GoalValid says false
        else:
            prev = self.published
            update = not self.published_valid or prev is None
            if prev is not None and self.last is not None:
                angle = abs(_wrap(goal.theta - prev.theta))
                offset = math.hypot(goal.x - prev.x, goal.y - prev.y)
                exact_heading = req.final_heading is not None or req.kind == "search_turn"
                heading_limit = 1e-6 if exact_heading else math.radians(self.cfg.goal_update_heading_deg)
                update |= (req.kind != self.last.kind or self.published_key != req.target_key
                           or angle > heading_limit or self._blocked(prev.x, prev.y)
                           or offset > self.cfg.goal_update_threshold_m)
                if req.kind == "search_turn":
                    update |= offset > max(1e-6, min(.04, self.cfg.turn_anchor_m))
                if req.kind == "fuel_pocket" and req.target and self._blocked(*req.target):
                    update |= math.hypot(prev.x - req.target[0], prev.y - req.target[1]) > self.cfg.blocked_target_reach_m
            if update:
                self.published = goal
                self.published_key = req.target_key
                changed = True
            self.published_valid = True
            out_goal = self.published
        if valid and not changed and self.last is not None:
            drive = self.last.drive_through_m  # the held goal's offset
        out = GoalOutput(out_goal, valid, reason, self.heartbeat, robots, changed,
                         target=req.target if valid else None, drive_through_m=drive if valid else 0.0,
                         kind=req.kind if valid else "",
                         robot_tracks=encode_robot_tracks(req.tracks))
        self.last = out
        return out


#: Length of the ``Jetson/MotionReference`` double array (layout in
#: docs/RECEIVER_CONTRACT.md and MotionReference.java).
MOTION_REFERENCE_LENGTH = 13
MOTION_REFERENCE_VERSION = 1
#: The robot code's own envelope (Autopilot.DEFAULT_CONSTRAINTS 540 deg/s).
#: The packet never asks for more; Java rejects anything above it.
_MAX_OMEGA_RADPS = math.radians(540.0)


def motion_reference_packet(motion: Any, pose: Pose2d, heartbeat: int, valid: bool,
                            cfg: JetsonOutputConfig, max_speed: float,
                            max_accel: float) -> List[float]:
    """The follower's holonomic intent as a bounded, expiring field reference.

    ``[version, seq, frame, vx, vy, omega, x, y, theta, horizon_s,
    max_speed, max_accel, flags]``, blue-origin field frame, SI units.  The
    reference pose is the pose the decision was made from (the start of
    the constant-velocity segment at the packet's stamp).  Invalid or
    stopped decisions carry zero motion; Java also stops on its own.
    """
    vx = vy = omega = 0.0
    inhibited = bool(getattr(motion, "translation_inhibited", False))
    if valid and not getattr(motion, "hard_stop", False):
        vx, vy = float(motion.vx_mps), float(motion.vy_mps)
        if not getattr(motion, "field_relative", True):
            c, s = math.cos(pose.theta), math.sin(pose.theta)
            vx, vy = c * vx - s * vy, s * vx + c * vy
        omega = float(motion.omega_radps)
    if inhibited:
        vx = vy = 0.0
    speed = math.hypot(vx, vy)
    if speed > max_speed > 0:
        vx, vy = vx * max_speed / speed, vy * max_speed / speed
    omega = max(-_MAX_OMEGA_RADPS, min(_MAX_OMEGA_RADPS, omega))
    horizon = max(1e-3, min(float(cfg.motion_horizon_s), 0.2))
    return [float(MOTION_REFERENCE_VERSION), float(heartbeat), 0.0, vx, vy, omega,
            float(pose.x), float(pose.y), _wrap(float(pose.theta)), horizon,
            float(max_speed), float(max_accel), float(int(inhibited))]
