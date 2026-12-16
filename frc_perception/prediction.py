"""Short-horizon motion prediction of other robots (pure math, stdlib only).

One place answers "where will this track be at time t, and how sure are we?"
so the planner, the crossing check, the Java obstacle message and the
inspector all use the same numbers.

Models (PredictionConfig.model):
  cv    constant velocity from the track's last update;
  ctrv  constant speed and turn rate (the velocity direction keeps rotating
        at Track.turn_rate), which follows curved driving.

Uncertainty: a radius around the predicted centre,

    r(t) = k * sqrt(sigma_p^2 + (sigma_v * t)^2) + accel / 2 * t^2

sigma_p = centre error of a fresh track, sigma_v = velocity error (the
tracker's own estimate, floored), accel = unmodelled acceleration covered.
It is PREDICTION uncertainty only: the robot's physical size (Track.radius_m)
and our braking clearance are separate terms, added once by the consumer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Predicted:
    x: float
    y: float
    #: Prediction uncertainty radius around (x, y), metres (not the robot size).
    radius_m: float
    #: Seconds extrapolated past the last observation (after the cap).
    horizon_s: float


def prediction_radius(horizon_s: float, velocity_sigma: float, cfg) -> float:
    t = min(max(horizon_s, 0.0), cfg.max_horizon_s)
    sv = max(cfg.velocity_sigma_floor_mps, velocity_sigma if math.isfinite(velocity_sigma) else 0.0)
    if not math.isfinite(velocity_sigma):
        sv = max(sv, 1.0)
    return cfg.sigma_k * math.hypot(cfg.position_sigma_m, sv * t) + 0.5 * cfg.accel_mps2 * t * t


def predict(track, t_abs: float, cfg) -> Predicted:
    """Predicted centre and uncertainty of ``track`` at absolute time ``t_abs``."""
    tau = min(max(t_abs - track.last_seen, 0.0), cfg.max_horizon_s)
    sigma = getattr(track, "velocity_sigma", math.inf)
    if not track.velocity_valid:
        return Predicted(track.x, track.y, prediction_radius(tau, math.inf, cfg), tau)
    vx, vy = track.vx, track.vy
    w = 0.0
    if cfg.model == "ctrv":
        w = max(-cfg.max_turn_rate_rps, min(cfg.max_turn_rate_rps, getattr(track, "turn_rate", 0.0)))
    if abs(w) < 1e-6:
        x, y = track.x + vx * tau, track.y + vy * tau
    else:
        c, s = math.cos(w * tau), math.sin(w * tau)
        # integral of R(w t) v dt from 0 to tau
        x = track.x + (vx * s - vy * (1.0 - c)) / w
        y = track.y + (vx * (1.0 - c) + vy * s) / w
    return Predicted(x, y, prediction_radius(tau, sigma, cfg), tau)
