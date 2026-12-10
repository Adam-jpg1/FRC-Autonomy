"""A small closed-loop plant for tests and the offline demo.

It integrates what the RECEIVER APPLIED (not what navigation requested)
through first-order, acceleration-limited dynamics:

* ``holonomic``  -- tracks field (vx, vy) and omega;
* ``differential`` -- tracks forward speed and omega ONLY.  Any lateral
  (strafe) component in the applied axes is physically impossible; it is
  discarded and COUNTED (``strafe_rejected``), so a test can assert it
  never happened.

This is a simulation.  Nothing here is evidence that a real rover moves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

from .config import ControllerConfig
from .geometry import wrap_angle
from .nt_io import SimulatedNT
from .types import Pose2d


def axes_to_velocity(
    left_x: float, left_y: float, right_x: float, cfg: ControllerConfig, theta: float
) -> Tuple[float, float, float, float, float]:
    """Inverse of ``VirtualController.command_axes``.

    Returns (field_vx, field_vy, omega, robot_forward, robot_left).
    """
    forward = (-left_y if cfg.invert_left_y else left_y) * cfg.full_scale_speed_mps
    left = (-left_x if cfg.invert_left_x else left_x) * cfg.full_scale_speed_mps
    omega = (-right_x if cfg.invert_right_x else right_x) * cfg.full_scale_omega_radps
    if cfg.field_oriented_drive:
        fvx, fvy = forward, left
        c, s = math.cos(theta), math.sin(theta)
        rf, rl = c * fvx + s * fvy, -s * fvx + c * fvy
    else:
        rf, rl = forward, left
        c, s = math.cos(theta), math.sin(theta)
        fvx, fvy = c * rf - s * rl, s * rf + c * rl
    return fvx, fvy, omega, rf, rl


@dataclass
class RobotPlant:
    profile: str
    x: float
    y: float
    theta: float
    max_accel_mps2: float = 3.0
    max_alpha_radps2: float = 10.0
    vx: float = 0.0  # field frame
    vy: float = 0.0
    omega: float = 0.0
    strafe_rejected: int = 0
    distance_m: float = 0.0

    @property
    def pose(self) -> Pose2d:
        return Pose2d(self.x, self.y, self.theta)

    def step(self, applied: Tuple[float, float, float], cfg: ControllerConfig, dt: float) -> None:
        left_x, left_y, right_x = applied
        fvx, fvy, omega, rf, rl = axes_to_velocity(left_x, left_y, right_x, cfg, self.theta)
        if self.profile == "differential":
            if abs(rl) > 1e-9:
                self.strafe_rejected += 1
            fvx, fvy = rf * math.cos(self.theta), rf * math.sin(self.theta)
        dvx, dvy = fvx - self.vx, fvy - self.vy
        change = math.hypot(dvx, dvy)
        limit = self.max_accel_mps2 * dt
        if change > limit > 0:
            dvx, dvy = dvx * limit / change, dvy * limit / change
        self.vx += dvx
        self.vy += dvy
        if self.profile == "differential":
            # Wheels cannot slide sideways: velocity stays along the heading.
            speed = self.vx * math.cos(self.theta) + self.vy * math.sin(self.theta)
            self.vx, self.vy = speed * math.cos(self.theta), speed * math.sin(self.theta)
        domega = omega - self.omega
        alimit = self.max_alpha_radps2 * dt
        self.omega += max(-alimit, min(alimit, domega))
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.distance_m += math.hypot(self.vx, self.vy) * dt
        self.theta = wrap_angle(self.theta + self.omega * dt)


__all__ = ["RobotPlant", "ScriptedNT", "axes_to_velocity"]


class ScriptedNT(SimulatedNT):
    """Deterministic in-memory NT backend for closed-loop simulation.

    The test/demo sets ``odometry`` = (x, y, theta, rio_timestamp) each
    cycle -- in the roboRIO's OWN clock, which deliberately has a different
    origin from the Jetson's -- and may attach ``receiver_feedback``.
    """

    def __init__(self, is_red=None) -> None:
        super().__init__(is_red=is_red)
        self.odometry = None

    def read_odometry(self):
        return self.odometry
