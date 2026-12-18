"""Field-frame visibility memory and direction-dependent stopping limits.

numpy only.  Phase 2C.

Why
---
Through Phase 1 the motion reference drove at ~3 m/s almost rear-first into
space the front camera had never seen, and hit a parked robot there.  Unseen
space is not empty space.  This module keeps, for every field cell, the last
time some camera actually LOOKED at it (cell inside a camera's horizontal
field of view, between its nearest visible ground range and its reliable
detection range, and not hidden behind a tracked robot).  Field structures
(navgrid blocked cells) are not modelled as occluders yet; see
docs/PHASE2_REPORT.md "remaining limitations".

Speed limit
-----------
For a requested translation direction the robot needs enough recently
confirmed space ahead of its own swept footprint to stop:

    v * latency + v^2 / (2 * a_brake)  <=  D_observed - margin

where ``D_observed`` is how far along that direction (measured from our
footprint's leading edge, across the footprint's full width) every cell was
observed within ``fresh_s``.  Solving for v gives the cap.  The cap uses the
direction of TRAVEL, never the chassis heading, so translating backwards with
no rear camera is limited even while facing forward.

Robots and structures that ARE known are the planner's job; this limit only
covers the unknown.  Nothing here ever raises a speed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import VisibilityConfig


@dataclass
class CameraCone:
    """One camera's horizontal coverage this cycle, in the field frame."""

    x: float
    y: float
    heading: float
    hfov_rad: float
    min_range_m: float = 0.0
    max_range_m: float = 5.0
    name: str = ""
    capture_time: Optional[float] = None


@dataclass
class SpeedCap:
    """Result of a visibility check for one requested translation."""

    cap_mps: float
    observed_m: float
    direction_rad: float
    reason: str = ""
    limited: bool = False
    # cap_mps is the clipped feedforward. Feedback may add correction up to
    # this independent stopping ceiling even if the input was already slow.
    ceiling_mps: Optional[float] = None


def look_toward_travel_omega(cameras, heading: float, direction: float, cfg) -> Optional[float]:
    """Turn rate (rad/s) that brings the nearest camera axis toward the
    travel ``direction`` (field frame), or None when no turn is wanted:
    disabled, travel already inside a camera's view, or no camera with a
    measured yaw."""
    if not getattr(cfg, "look_toward_travel", False):
        return None
    best = None
    for cam in cameras:
        if not getattr(cam, "enabled", True) or cam.yaw_deg is None:
            continue
        if not getattr(cam, "use_for_objects", True):
            continue
        axis = heading + math.radians(cam.yaw_deg)
        err = math.atan2(math.sin(direction - axis), math.cos(direction - axis))
        half = math.radians(cam.horizontal_fov_deg) / 2.0 - math.radians(cfg.look_fov_margin_deg)
        if abs(err) <= max(0.0, half):
            return None
        if best is None or abs(err) < abs(best):
            best = err
    if best is None:
        return None
    w = cfg.look_gain_per_s * best
    return max(-cfg.look_omega_max_radps, min(cfg.look_omega_max_radps, w))


def stopping_cap(distance_m: float, brake_mps2: float, latency_s: float) -> float:
    """Largest v with v*L + v^2/(2a) <= distance."""
    if distance_m <= 0.0:
        return 0.0
    a, L = brake_mps2, latency_s
    return -a * L + math.sqrt((a * L) ** 2 + 2.0 * a * distance_m)


class VisibilityMap:
    """Last-observed time per field cell."""

    def __init__(self, length_m: float, width_m: float, cfg: Optional[VisibilityConfig] = None) -> None:
        self.cfg = cfg or VisibilityConfig()
        c = self.cfg.cell_m
        self.length_m, self.width_m = length_m, width_m
        self.nx, self.ny = int(math.ceil(length_m / c)), int(math.ceil(width_m / c))
        self.last_seen = np.full((self.nx, self.ny), -np.inf)
        xs = (np.arange(self.nx) + 0.5) * c
        ys = (np.arange(self.ny) + 0.5) * c
        self._cx, self._cy = np.meshgrid(xs, ys, indexing="ij")
        self.cameras: List[CameraCone] = []
        self._updates = 0
        self._mask_key = None
        self._masks = {}
        self.updated: Optional[float] = None

    # ------------------------------------------------------------- update

    def observe(self, cameras: Sequence[CameraCone], now: float,
                occluders: Iterable[Tuple[float, float, float]] = ()) -> np.ndarray:
        """Mark every cell the cameras saw at ``now``.  Returns the seen mask."""
        self.cameras = list(cameras)
        self.updated = now
        seen = np.zeros_like(self.last_seen, dtype=bool)
        occ = list(occluders)
        for cam in self.cameras:
            dx, dy = self._cx - cam.x, self._cy - cam.y
            rng = np.hypot(dx, dy)
            bearing = np.arctan2(dy, dx) - cam.heading
            bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
            mask = (np.abs(bearing) <= cam.hfov_rad / 2) & (rng >= cam.min_range_m) & (rng <= cam.max_range_m)
            for ox, oy, r in occ:
                od = math.hypot(ox - cam.x, oy - cam.y)
                if od <= r or od > cam.max_range_m + r:
                    continue
                half = math.asin(min(1.0, r / od))
                ob = math.atan2(oy - cam.y, ox - cam.x) - cam.heading
                rel = (bearing - ob + np.pi) % (2 * np.pi) - np.pi
                # Cells behind the robot's near edge in its angular shadow.
                mask &= ~((np.abs(rel) <= half) & (rng > od - r))
            seen |= mask
            stamp = now if cam.capture_time is None else cam.capture_time
            np.maximum(self.last_seen, stamp, out=self.last_seen, where=mask)
        self._updates += 1
        return seen

    def clear(self) -> None:
        """Forget everything (pose reset / relocalisation)."""
        self.last_seen[:] = -np.inf
        self._updates += 1

    # -------------------------------------------------------------- query

    def age_at(self, x: float, y: float, now: float) -> float:
        i, j = int(x / self.cfg.cell_m), int(y / self.cfg.cell_m)
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            return math.inf
        return now - float(self.last_seen[i, j])

    def _possible_robot_mask(self, x: float, y: float, heading: float, half_length_m: float,
                             half_width_m: float, robot_half_side_m: float, now: float,
                             window_m: float):
        """Local cells that a robot hidden in unobserved space could occupy.

        A robot can only hide where a disc of its INNER radius (half side)
        fits entirely inside space that is neither recently observed nor
        our own footprint nor off the field.  The cells it could then cover
        are that region dilated by its OUTER radius (half diagonal).  Thin
        unobserved slivers (beside the camera cone, just ahead of our bumper)
        cannot hide a robot, so they do not limit speed.
        """
        c = self.cfg.cell_m
        # Keep the original crop exactly. Even a one-cell extension can
        # change which hidden centres fit at the edge of the window.
        bounds = (max(0, int((x - window_m) / c)), min(self.nx, int((x + window_m) / c) + 1),
                  max(0, int((y - window_m) / c)), min(self.ny, int((y + window_m) / c) + 1))
        key = (x, y, heading, half_length_m, half_width_m, robot_half_side_m, now,
               self._updates, c, self.cfg.fresh_s)
        if key != self._mask_key:
            self._masks.clear()
            self._mask_key = key
        if bounds not in self._masks:
            mask = self._possible_robot_mask_uncached(x, y, heading, half_length_m,
                                                       half_width_m, robot_half_side_m, now, bounds)
            if len(self._masks) >= 8:
                del self._masks[next(iter(self._masks))]
            self._masks[bounds] = mask
        return self._masks[bounds]

    def _possible_robot_mask_uncached(self, x, y, heading, half_length_m, half_width_m,
                                      robot_half_side_m, now, bounds):
        c = self.cfg.cell_m
        i0, i1, j0, j1 = bounds
        cx, cy = self._cx[i0:i1, j0:j1], self._cy[i0:i1, j0:j1]
        unknown = (now - self.last_seen[i0:i1, j0:j1]) > self.cfg.fresh_s
        # Our own footprint (plus half a cell of rounding) is known: no robot there.
        dx, dy = cx - x, cy - y
        a = np.abs(dx * math.cos(heading) + dy * math.sin(heading))
        b = np.abs(-dx * math.sin(heading) + dy * math.cos(heading))
        unknown &= ~((a <= half_length_m + c / 2) & (b <= half_width_m + c / 2))
        # Pad with "known" (off-field: the wall is known geometry).
        pad = int(math.ceil(robot_half_side_m * math.sqrt(2) / c)) + 1
        u = np.zeros((unknown.shape[0] + 2 * pad, unknown.shape[1] + 2 * pad), dtype=bool)
        u[pad:-pad, pad:-pad] = unknown
        # Both operands have a known-zero border. Erosion cannot add
        # centres outside the crop, so shifted views suffice for both passes.
        possible = np.zeros_like(unknown)
        centres = np.zeros_like(u)
        hide = centres[pad:-pad, pad:-pad]
        for angle in _ORIENTATIONS:
            hide[:] = unknown
            for rows, cols in _shifts(pad, robot_half_side_m / c - 0.5, angle):
                hide &= u[rows, cols]
            if hide.any():
                possible |= hide
                for rows, cols in _shifts(pad, robot_half_side_m / c, angle):
                    possible |= centres[rows, cols]
        return possible, i0, j0

    def observed_distance(self, x: float, y: float, direction: float, half_width_m: float,
                          front_m: float, now: float, heading: float = 0.0,
                          half_length_m: float = 0.0, half_body_width_m: float = 0.0,
                          robot_half_side_m: float = 0.43) -> float:
        """How far ahead of our leading edge (along ``direction``) is free of
        space where an unseen robot could be.  Off-field counts as known."""
        cfg = self.cfg
        step = cfg.cell_m / 2
        possible, i0, j0 = self._possible_robot_mask(
            x, y, heading, half_length_m, half_body_width_m, robot_half_side_m, now,
            # Direction-independent window (covers every leading edge) so one
            # mask serves every direction tried in the same cycle.
            cfg.horizon_m + 1.5 * max(half_length_m, half_body_width_m, front_m) + robot_half_side_m * 2)
        ux, uy = math.cos(direction), math.sin(direction)
        px, py = -uy, ux
        lateral = np.linspace(-half_width_m, half_width_m, max(3, int(2 * half_width_m / step) + 1))
        # Preserve repeated addition and operation order at cell boundaries.
        distances = _distances(step, cfg.horizon_m)
        for start in range(0, len(distances), 64):
            batch = distances[start:start + 64]
            s = front_m + batch[:, None] + step
            i = ((x + ux * s + px * lateral) / cfg.cell_m).astype(int) - i0
            j = ((y + uy * s + py * lateral) / cfg.cell_m).astype(int) - j0
            inside = (i >= 0) & (i < possible.shape[0]) & (j >= 0) & (j < possible.shape[1])
            inside[inside] = possible[i[inside], j[inside]]
            hit = inside.any(axis=1)
            if hit.any():
                return float(batch[hit.argmax()])
        return cfg.horizon_m

    def speed_cap(self, x: float, y: float, vx: float, vy: float, half_length_m: float,
                  half_width_m: float, heading: float, now: float,
                  robot_half_side_m: float = 0.43) -> SpeedCap:
        """Cap a FIELD-frame translation request by observed stopping room."""
        cfg = self.cfg
        speed = math.hypot(vx, vy)
        direction = math.atan2(vy, vx)
        if speed == 0.0 or not cfg.enabled:
            return SpeedCap(speed, cfg.horizon_m, direction)
        # Leading edge of a rectangle (half_length along heading) along the
        # travel direction, and the swept half width across it.
        rel = direction - heading
        c, s = abs(math.cos(rel)), abs(math.sin(rel))
        front = half_length_m * c + half_width_m * s
        width = half_length_m * s + half_width_m * c + cfg.corridor_margin_m
        room = self.observed_distance(x, y, direction, width, front, now, heading,
                                      half_length_m, half_width_m, robot_half_side_m)
        cap = max(cfg.min_cap_mps, stopping_cap(room - cfg.margin_m, cfg.brake_mps2, cfg.latency_s))
        if cap + 1e-9 >= speed:
            return SpeedCap(speed, room, direction, ceiling_mps=cap)
        travel = math.degrees(math.atan2(math.sin(rel), math.cos(rel)))
        why = (f"visibility: {room:.2f} m observed ahead of travel "
               f"({travel:+.0f} deg from heading), capped {speed:.2f} -> {cap:.2f} m/s")
        return SpeedCap(cap, room, direction, why, True, ceiling_mps=cap)


#: Orientations (radians) a hidden robot is tested at.  Squares repeat every
#: 90 deg; 22.5 deg steps keep the corner error under 4% of the half side.
_ORIENTATIONS = tuple(math.radians(a) for a in (0.0, 22.5, 45.0, 67.5))


def _square(half_cells: float, angle: float):
    """Cell offsets inside a square of half side ``half_cells`` at ``angle``."""
    r = int(math.ceil(half_cells * math.sqrt(2)))
    ca, sa = math.cos(angle), math.sin(angle)
    out = [(a, b) for a in range(-r, r + 1) for b in range(-r, r + 1)
           if abs(a * ca + b * sa) <= half_cells + 1e-9 and abs(-a * sa + b * ca) <= half_cells + 1e-9]
    return out or [(0, 0)]


@lru_cache(maxsize=32)
def _shifts(pad, half_cells, angle):
    # pad exceeds every offset, so negative stops work for any crop.
    return tuple((slice(pad + a, a - pad), slice(pad + b, b - pad))
                 for a, b in _square(half_cells, angle) if a or b)


@lru_cache(maxsize=8)
def _distances(step, horizon):
    samples = []
    d = 0.0
    while d < horizon:
        samples.append(d)
        d += step
    return np.asarray(samples)


def camera_cones(cameras, pose, ranging_max_m: float, active: Optional[set] = None,
                 obstacle_height_m: Optional[float] = None) -> List[CameraCone]:
    """Field-frame cones for every enabled, measured object camera.

    ``min_range_m`` is the distance at which the bottom image edge meets
    the plane ``obstacle_height_m`` above the floor (default: the floor);
    nothing nearer is visible.  Computed from the mount height and pitch when
    both are measured, else 0.
    """
    out = []
    for cam in cameras:
        if not cam.enabled or not getattr(cam, "use_for_objects", True) or cam.yaw_deg is None:
            continue
        if active is not None and cam.name not in active:
            continue
        yaw = math.radians(cam.yaw_deg)
        cx = pose.x + cam.mount_x_m * math.cos(pose.theta) - cam.mount_y_m * math.sin(pose.theta)
        cy = pose.y + cam.mount_x_m * math.sin(pose.theta) + cam.mount_y_m * math.cos(pose.theta)
        near = 0.0
        drop = cam.mount_z_m - (obstacle_height_m or 0.0)
        if cam.pitch_deg is not None and drop > 0:
            vfov = 2 * math.atan(math.tan(math.radians(cam.horizontal_fov_deg) / 2) * cam.height / cam.width)
            low = math.radians(cam.pitch_deg) + vfov / 2
            near = drop / math.tan(low) if low > 1e-3 else 0.0
        out.append(CameraCone(cx, cy, pose.theta + yaw, math.radians(cam.horizontal_fov_deg),
                              near, ranging_max_m, cam.name))
    return out


def coverage_gaps(cameras: Sequence[Tuple[float, float]], samples: int = 720) -> List[Tuple[float, float]]:
    """Robot-frame blind bearing intervals for (yaw_deg, hfov_deg) cameras.

    Returns [(start_deg, end_deg), ...] of directions no camera covers
    (bearing measured from the robot's forward axis, CCW positive).
    Ignores mount offsets: exact at range, conservative up close.
    """
    covered = np.zeros(samples, dtype=bool)
    b = np.linspace(-180.0, 180.0, samples, endpoint=False)
    for yaw, hfov in cameras:
        rel = (b - yaw + 180.0) % 360.0 - 180.0
        covered |= np.abs(rel) <= hfov / 2
    gaps, start = [], None
    for k in range(samples):
        if not covered[k] and start is None:
            start = b[k]
        if covered[k] and start is not None:
            gaps.append((float(start), float(b[k])))
            start = None
    if start is not None:
        if gaps and gaps[0][0] == -180.0:
            gaps[0] = (float(start), gaps[0][1] + 360.0)
        else:
            gaps.append((float(start), 180.0))
    return gaps


__all__ = ["CameraCone", "SpeedCap", "VisibilityConfig", "VisibilityMap", "camera_cones",
           "coverage_gaps", "stopping_cap"]
