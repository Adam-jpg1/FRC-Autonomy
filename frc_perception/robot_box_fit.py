"""Robot centre from the whole bumper box (numpy only).

Why
---
The footprint model (robot_footprint.py) ranges the box's bottom-CENTRE
pixel.  The lowest row of a bumper box belongs to the robot's nearest
corner, but its centre column does not, so that pixel is not a point on the
robot.  The error depends on where the robot sits in the image: a parked
robot appears to move 0.1-0.3 m while we only turn (scripts/sim/
tracking_bench.py, scenario parked_turn), and the tracker reports that drift
as velocity.

Model
-----
The other robot's bumper band is a square prism of half side ``h`` between
heights ``z_bottom`` and ``z_top`` (robot frame of OUR robot, floor = 0),
centred at ``(cx, cy)`` with unknown yaw ``psi``.  Its 8 corners projected
through the calibrated camera give a predicted box.  ``(cx, cy, psi)`` are
fitted to the observed box edges by Gauss-Newton from several yaw starts
(the square repeats every 90 deg, so starts cover 0-90 deg).

Only the centre is used.  The fitted yaw is NOT reported as the robot's
orientation: a square looks the same at psi and at psi + 90 deg, and real
bumpers are not perfect squares.

Edges cut by the image border carry no information and are left out.  The
fit is refused (caller keeps the footprint estimate) when fewer than four
edges are usable, when the residual exceeds ``max_rms_px`` or when the
result moved more than ``max_shift_m`` from the initial estimate.

Real-camera caveat: exact only for the simulated square band.  Real labels,
bumper shapes, lens calibration and box noise make it approximate; the
residual gate is the guard, and the gain must be re-measured on recordings.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from .geometry import camera_to_robot_rotation, distort_normalized

#: Yaw starts (rad).  The bumper square repeats every 90 deg.
_STARTS = np.radians(np.arange(0.0, 90.0, 7.5))
_ITERATIONS = 8
_STEP_M = 0.3
_STEP_RAD = 0.3
_EPS = 1e-3
_MIN_DEPTH_M = 0.05

# Corner offsets of a unit square (x, y) at two heights (index into z pair).
_SQ = np.array([[sx, sy] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)])


def _boxes(params: np.ndarray, h: float, z0: float, z1: float, rot_cam_from_robot, origin,
           intr, dist) -> Tuple[np.ndarray, np.ndarray]:
    """Predicted (x1, y1, x2, y2) for each row of params = (cx, cy, psi).

    Returns (boxes [n, 4], valid [n]); a box is invalid when any corner is
    behind the lens.
    """
    fx, fy, ccx, ccy = intr
    cx, cy, psi = params[:, 0:1], params[:, 1:2], params[:, 2:3]
    c, s = np.cos(psi), np.sin(psi)
    ox, oy = _SQ[:, 0] * h, _SQ[:, 1] * h  # (4,)
    px = cx + c * ox - s * oy  # (n, 4)
    py = cy + s * ox + c * oy
    n = params.shape[0]
    pts = np.empty((n, 8, 3))
    pts[:, :4, 0] = px
    pts[:, 4:, 0] = px
    pts[:, :4, 1] = py
    pts[:, 4:, 1] = py
    pts[:, :4, 2] = z0
    pts[:, 4:, 2] = z1
    cam = (pts - origin) @ rot_cam_from_robot.T  # (n, 8, 3)
    z = cam[..., 2]
    valid = np.all(z > _MIN_DEPTH_M, axis=1)
    zz = np.where(z > _MIN_DEPTH_M, z, 1.0)
    xd, yd = distort_normalized(cam[..., 0] / zz, cam[..., 1] / zz, dist)
    u = fx * xd + ccx
    v = fy * yd + ccy
    boxes = np.stack([u.min(axis=1), v.min(axis=1), u.max(axis=1), v.max(axis=1)], axis=1)
    return boxes, valid


def fit_robot_center(box: Sequence[float], cam, half_side_m: float, z_bottom_m: float,
                     z_top_m: Optional[float], initial_xy: Sequence[float],
                     clip_left: bool = False, clip_right: bool = False,
                     max_rms_px: float = 6.0, max_shift_m: float = 0.5
                     ) -> Optional[Tuple[float, float, float]]:
    """Fitted robot-frame centre ``(x, y, rms_px)`` or None (keep the fallback).

    ``box`` is (x1, y1, x2, y2) in pixels; ``initial_xy`` the footprint
    estimate (robot frame).  ``clip_*`` drop edges cut by the image border.
    """
    if z_top_m is None or z_bottom_m is None or z_top_m <= z_bottom_m or half_side_m <= 0.0:
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    observed = np.array([x1, y1, x2, y2])
    use = np.array([not clip_left, True, not clip_right, True])
    if int(use.sum()) < 4:
        return None  # 3 edges cannot fix (x, y, yaw) reliably
    rot = camera_to_robot_rotation(cam).T
    origin = np.array([cam.mount_x_m, cam.mount_y_m, cam.mount_z_m], dtype=float)
    intr = cam.effective_intrinsics()
    dist = cam.dist_coeffs
    ix, iy = float(initial_xy[0]), float(initial_xy[1])

    k = len(_STARTS)
    params = np.column_stack([np.full(k, ix), np.full(k, iy), _STARTS])
    eye = np.eye(3) * _EPS
    lim = np.array([_STEP_M, _STEP_M, _STEP_RAD])
    for _ in range(_ITERATIONS):
        # Base + three perturbed copies of every start, one projection call.
        stack = np.concatenate([params] + [params + eye[j] for j in range(3)], axis=0)
        boxes, _valid = _boxes(stack, half_side_m, z_bottom_m, z_top_m, rot, origin, intr, dist)
        res = (boxes - observed)[:, use]
        r0 = res[:k]
        jac = np.stack([(res[(j + 1) * k:(j + 2) * k] - r0) / _EPS for j in range(3)], axis=2)
        # Damped normal equations per start (n x 3 x 3).
        jt = np.transpose(jac, (0, 2, 1))
        a = jt @ jac + np.eye(3) * 1e-6
        b = -(jt @ r0[..., None])[..., 0]
        try:
            step = np.linalg.solve(a, b[..., None])[..., 0]
        except np.linalg.LinAlgError:
            return None
        params = params + np.clip(step, -lim, lim)
    boxes, valid = _boxes(params, half_side_m, z_bottom_m, z_top_m, rot, origin, intr, dist)
    err = (boxes - observed)[:, use]
    cost = np.where(valid, np.sum(err * err, axis=1), np.inf)
    best = int(np.argmin(cost))
    if not math.isfinite(float(cost[best])):
        return None
    rms = math.sqrt(float(cost[best]) / int(use.sum()))
    cx, cy = float(params[best, 0]), float(params[best, 1])
    if rms > max_rms_px or math.hypot(cx - ix, cy - iy) > max_shift_m:
        return None
    return cx, cy, rms
