"""Path followers: turn the planner's path into one velocity command.

Two drive profiles, labelled everywhere they are used:

* ``holonomic`` -- the FRC robot (swerve/mecanum).  Field-relative
  ``(vx, vy)`` toward a pure-pursuit lookahead point, heading controlled
  independently (face the target, or the commanded arrival heading).
* ``differential`` -- a rover that cannot strafe.  ROBOT-relative
  ``(v, 0, omega)``: ``vy`` is exactly zero by construction.  Large heading
  errors are fixed by turning in place before driving; the arrival heading
  is reached by turning in place at the goal.

Both apply the same speed limits: ``max_speed``, a proportional approach,
and the stopping-distance limit ``v <= sqrt(2 * decel * remaining)`` so the
robot can always stop at the end of the path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .config import NavigationConfig
from .geometry import clamp, wrap_angle
from .planner import lookahead_point, path_length, remaining_path
from .types import Pose2d

Point = Tuple[float, float]

DRIVE_PROFILES = ("holonomic", "differential")


@dataclass
class FollowCommand:
    vx: float
    vy: float
    omega: float
    field_relative: bool
    #: "drive" | "turn_in_place" | "align_heading" | "arrived"
    phase: str
    remaining_m: float
    heading_error_rad: float
    lookahead: Optional[Point] = None
    #: The exact path this command was computed from: the closest point on
    #: the plan to the robot, then the remaining waypoints to the end.  The
    #: display draws THIS, never a re-derived route.
    path: Optional[List[Point]] = None


def stopping_speed(remaining_m: float, decel: float) -> float:
    return math.sqrt(max(0.0, 2.0 * decel * max(0.0, remaining_m)))


class _Base:
    profile = ""

    def __init__(self, cfg: NavigationConfig) -> None:
        self.cfg = cfg

    def _omega_toward(self, error: float) -> float:
        return clamp(self.cfg.heading_kp * error, -self.cfg.max_omega_radps, self.cfg.max_omega_radps)

    def _speed(self, remaining: float) -> float:
        cfg = self.cfg
        return min(
            cfg.max_speed_mps,
            cfg.approach_kp * remaining,
            stopping_speed(remaining, cfg.max_decel_mps2),
        )

    @staticmethod
    def _with_path(follow: FollowCommand, rest) -> FollowCommand:
        follow.path = [tuple(p) for p in rest]
        return follow

    def _arrival(self, pose: Pose2d, remaining: float, final_heading: Optional[float]) -> FollowCommand:
        if final_heading is not None:
            error = wrap_angle(final_heading - pose.theta)
            if abs(error) > self.cfg.arrive_heading_tolerance_rad:
                return FollowCommand(0.0, 0.0, self._omega_toward(error), self.profile == "holonomic",
                                     "align_heading", remaining, error)
            return FollowCommand(0.0, 0.0, 0.0, self.profile == "holonomic", "arrived", remaining, error)
        return FollowCommand(0.0, 0.0, 0.0, self.profile == "holonomic", "arrived", remaining, 0.0)


class HolonomicFollower(_Base):
    profile = "holonomic"

    def command(
        self,
        pose: Pose2d,
        path: Sequence[Point],
        tolerance_m: float,
        final_heading: Optional[float] = None,
        face_point: Optional[Point] = None,
    ) -> FollowCommand:
        rest, _ = remaining_path(path, pose.x, pose.y)
        return self._with_path(self._command(pose, path, rest, tolerance_m, final_heading, face_point), rest)

    def _command(self, pose, path, rest, tolerance_m, final_heading, face_point) -> FollowCommand:
        goal = path[-1]
        remaining = path_length(rest) + math.hypot(rest[0][0] - pose.x, rest[0][1] - pose.y) if rest else 0.0
        if math.hypot(goal[0] - pose.x, goal[1] - pose.y) <= tolerance_m:
            return self._arrival(pose, remaining, final_heading)

        target = lookahead_point(path, pose.x, pose.y, self.cfg.lookahead_m)
        dx, dy = target[0] - pose.x, target[1] - pose.y
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            dx, dy = goal[0] - pose.x, goal[1] - pose.y
            norm = max(math.hypot(dx, dy), 1e-6)
        speed = self._speed(remaining)

        # Heading: the commanded arrival heading once close, otherwise face
        # the thing we are going for (intake forward), else face travel.
        if final_heading is not None and remaining < max(1.0, 2.0 * tolerance_m):
            desired = final_heading
        elif face_point is not None:
            desired = math.atan2(face_point[1] - pose.y, face_point[0] - pose.x)
        else:
            desired = math.atan2(dy, dx)
        error = wrap_angle(desired - pose.theta)
        return FollowCommand(speed * dx / norm, speed * dy / norm, self._omega_toward(error),
                             True, "drive", remaining, error, target)


class DifferentialFollower(_Base):
    """Robot-relative, forward-only.  vy is always exactly 0.0."""

    profile = "differential"

    def command(
        self,
        pose: Pose2d,
        path: Sequence[Point],
        tolerance_m: float,
        final_heading: Optional[float] = None,
        face_point: Optional[Point] = None,
    ) -> FollowCommand:
        rest, _ = remaining_path(path, pose.x, pose.y)
        return self._with_path(self._command(pose, path, rest, tolerance_m, final_heading, face_point), rest)

    def _command(self, pose, path, rest, tolerance_m, final_heading, face_point) -> FollowCommand:
        goal = path[-1]
        remaining = path_length(rest) + math.hypot(rest[0][0] - pose.x, rest[0][1] - pose.y) if rest else 0.0
        if math.hypot(goal[0] - pose.x, goal[1] - pose.y) <= tolerance_m:
            return self._arrival(pose, remaining, final_heading)

        target = lookahead_point(path, pose.x, pose.y, self.cfg.lookahead_m)
        alpha = wrap_angle(math.atan2(target[1] - pose.y, target[0] - pose.x) - pose.theta)
        if abs(alpha) > self.cfg.diff_turn_in_place_rad:
            return FollowCommand(0.0, 0.0, self._omega_toward(alpha), False, "turn_in_place",
                                 remaining, alpha, target)
        speed = self._speed(remaining) * max(0.0, math.cos(alpha))
        return FollowCommand(speed, 0.0, self._omega_toward(alpha), False, "drive",
                             remaining, alpha, target)


def make_follower(cfg: NavigationConfig):
    if cfg.drive_profile == "differential":
        return DifferentialFollower(cfg)
    if cfg.drive_profile == "holonomic":
        return HolonomicFollower(cfg)
    raise ValueError(f"unknown drive_profile {cfg.drive_profile!r}; one of {DRIVE_PROFILES}")


__all__ = [
    "DRIVE_PROFILES",
    "DifferentialFollower",
    "FollowCommand",
    "HolonomicFollower",
    "make_follower",
    "stopping_speed",
]
