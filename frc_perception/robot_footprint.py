"""Robot centre and occupied extent from one visible bumper measurement.

Pure math (stdlib only), so it runs without numpy, OpenCV or a camera.

What a robot detection measures
-------------------------------
The ranged point of a robot box is where the ray through the box's
bottom-centre meets the plane of the bumper's lower edge.  That point lies
on the robot's VISIBLE SURFACE (the near bumper face, or the near corner when
the robot is seen corner-on).  It is not the robot centre.  Placing the
obstacle there (the behaviour through Phase 1, audit item M8) leaves the
whole far half of the robot outside the obstacle disc.

Model
-----
The other robot is a square footprint of half side ``h`` (configurable; its
real size is unknown to the camera) with UNKNOWN orientation.  Seen along a
horizontal view ray ``u``:

* face-on, the visible point is the face centre and the robot centre is
  ``h`` further along ``u``;
* corner-on, the visible point is the corner and the centre is ``h*sqrt(2)``
  further along ``u``.

Every orientation lies between the two, so the centre estimate is placed at
the midpoint ``d_mid = h (1 + sqrt 2) / 2`` along the ray and the along-ray
uncertainty is ``+/- h (sqrt 2 - 1) / 2``.  The occupancy disc around that
estimate has radius ``h sqrt 2 + h (sqrt 2 - 1) / 2``: the smallest disc
centred on the estimate that contains the full footprint for EVERY
orientation (exact for the corner-on case, see tests/test_robot_footprint.py).

A box clipped by the image edge has an unreliable bottom-centre: the
measured point is still on the robot's surface, but the centre can be in any
direction within ``h sqrt 2`` of it.  The estimate then stays at the visible
point and the occupancy radius becomes ``2 h sqrt 2``.

Nothing here claims an orientation.  The measured visible point is returned
separately from the centre so displays and logs can show both.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SQRT2 = math.sqrt(2.0)


@dataclass(frozen=True)
class FootprintEstimate:
    """Robot-frame centre estimate for one robot measurement."""

    #: Estimated robot centre (robot frame of OUR robot, metres).
    center_x_m: float
    center_y_m: float
    #: Measured visible surface point (the ranged bumper point).
    visible_x_m: float
    visible_y_m: float
    #: Radius of a disc around the centre that contains the whole footprint
    #: for every orientation (physical occupancy, no motion or braking margin).
    extent_radius_m: float
    #: 1-sigma-like half range of the centre position along the view ray due
    #: to unknown orientation (metres).  Already included in extent_radius_m;
    #: exposed for association gating, never add it to the extent again.
    center_uncertainty_m: float
    #: True when the box touched the image edge (centre direction unknown).
    partial: bool = False


def center_offset_range(half_side_m: float):
    """(min, max) distance from the visible point to the centre along the ray."""
    return half_side_m, half_side_m * SQRT2


def enclosing_radius(half_side_m: float) -> float:
    """Occupancy radius around the mid-range centre estimate (all orientations)."""
    return half_side_m * SQRT2 + half_side_m * (SQRT2 - 1.0) / 2.0


def partial_enclosing_radius(half_side_m: float) -> float:
    """Occupancy radius around the visible point when the box is clipped."""
    return 2.0 * half_side_m * SQRT2


def estimate_center(visible_x_m: float, visible_y_m: float, camera_x_m: float,
                    camera_y_m: float, half_side_m: float,
                    partial: bool = False) -> FootprintEstimate:
    """Centre and occupied extent of a robot whose visible surface point is known.

    ``camera_*`` is the lens position in the same (robot) frame: the offset is
    applied along the ray from the lens, not from our robot's centre.
    """
    if half_side_m <= 0.0:
        raise ValueError("half_side_m must be positive")
    if partial:
        return FootprintEstimate(visible_x_m, visible_y_m, visible_x_m, visible_y_m,
                                 partial_enclosing_radius(half_side_m),
                                 half_side_m * SQRT2, True)
    dx, dy = visible_x_m - camera_x_m, visible_y_m - camera_y_m
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return FootprintEstimate(visible_x_m, visible_y_m, visible_x_m, visible_y_m,
                                 partial_enclosing_radius(half_side_m),
                                 half_side_m * SQRT2, True)
    lo, hi = center_offset_range(half_side_m)
    mid = 0.5 * (lo + hi)
    ux, uy = dx / norm, dy / norm
    return FootprintEstimate(
        visible_x_m + ux * mid, visible_y_m + uy * mid, visible_x_m, visible_y_m,
        enclosing_radius(half_side_m), 0.5 * (hi - lo), False)


def estimate_center_from_edge(edge_x_m: float, edge_y_m: float, camera_x_m: float,
                              camera_y_m: float, half_side_m: float,
                              toward_left: bool) -> FootprintEstimate:
    """Centre of a robot whose box is cut by the image edge.

    ``edge_*`` is the ground point (at the box's lower-edge height) under the
    box's UNCLIPPED side: a true silhouette edge of the robot.  The rest of
    the robot lies beyond it, toward the clipped side (``toward_left`` = the
    robot continues to the left of the ray as seen from the lens) and behind
    it along the ray.  For a square of half side h the centre is between h
    (face-on) and h*sqrt(2) (corner-on) both sideways and deeper; the
    midpoint is used and the spread goes into the uncertainty.  The occupied
    radius stays the wide partial value: only part of the robot was seen.
    """
    if half_side_m <= 0.0:
        raise ValueError("half_side_m must be positive")
    dx, dy = edge_x_m - camera_x_m, edge_y_m - camera_y_m
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return estimate_center(edge_x_m, edge_y_m, camera_x_m, camera_y_m, half_side_m, partial=True)
    ux, uy = dx / norm, dy / norm
    nx, ny = (-uy, ux) if toward_left else (uy, -ux)
    lo, hi = half_side_m, half_side_m * SQRT2
    k = 0.5 * (lo + hi)
    cx = edge_x_m + (nx + ux) * k
    cy = edge_y_m + (ny + uy) * k
    return FootprintEstimate(cx, cy, edge_x_m, edge_y_m, partial_enclosing_radius(half_side_m),
                             (hi - lo) * SQRT2 / 2.0, True)


def bounded_center(bound_x_m: float, bound_y_m: float, camera_x_m: float,
                   camera_y_m: float, half_side_m: float,
                   own_front_m: float) -> FootprintEstimate:
    """Centre of a robot whose lower edge runs off the bottom of the image.

    ``bound_*`` is the ground point under the image's bottom row: the robot's
    near face is no farther than that along the ray.  It is also no nearer
    than our own front bumper (``own_front_m`` ahead of our centre), or the
    two robots would overlap.  The near face is placed midway between those
    limits and the robot's centre a half side (face-on) to a half diagonal
    (corner-on) beyond it; the occupied radius adds the remaining spread.
    """
    if half_side_m <= 0.0:
        raise ValueError("half_side_m must be positive")
    dx, dy = bound_x_m - camera_x_m, bound_y_m - camera_y_m
    far = math.hypot(dx, dy)
    if far < 1e-6:
        return estimate_center(bound_x_m, bound_y_m, camera_x_m, camera_y_m, half_side_m, partial=True)
    ux, uy = dx / far, dy / far
    near = 0.0
    if ux > 1e-3:
        near = min(max((own_front_m - camera_x_m) / ux, 0.0), far)
    face = 0.5 * (near + far)
    spread = 0.5 * (far - near)
    lo, hi = center_offset_range(half_side_m)
    depth = face + 0.5 * (lo + hi)
    return FootprintEstimate(camera_x_m + ux * depth, camera_y_m + uy * depth,
                             camera_x_m + ux * face, camera_y_m + uy * face,
                             enclosing_radius(half_side_m) + spread,
                             0.5 * (hi - lo) + spread, True)


def square_corners(cx: float, cy: float, heading: float, half_side_m: float):
    """Corners of a square footprint (evaluation and tests)."""
    c, s = math.cos(heading), math.sin(heading)
    return [(cx + c * a - s * b, cy + s * a + c * b)
            for a, b in ((half_side_m, half_side_m), (-half_side_m, half_side_m),
                         (-half_side_m, -half_side_m), (half_side_m, -half_side_m))]


def box_clearance(ax: float, ay: float, ah: float, a_half: tuple,
                  bx: float, by: float, bh: float, b_half: tuple) -> float:
    """Signed edge-to-edge distance between two oriented rectangles (SAT).

    ``*_half`` = (half length along heading, half width).  Negative means
    overlap (penetration depth along the separating axis).  Evaluation-only
    helper; kept here so tests and benchmarks share one definition.
    """
    def corners(x, y, h, half):
        c, s = math.cos(h), math.sin(h)
        return [(x + c * a - s * b, y + s * a + c * b)
                for a, b in ((half[0], half[1]), (-half[0], half[1]),
                             (-half[0], -half[1]), (half[0], -half[1]))]

    pa, pb = corners(ax, ay, ah, a_half), corners(bx, by, bh, b_half)
    best = -math.inf
    for h in (ah, ah + math.pi / 2, bh, bh + math.pi / 2):
        nx, ny = math.cos(h), math.sin(h)
        a = [px * nx + py * ny for px, py in pa]
        b = [px * nx + py * ny for px, py in pb]
        gap = max(min(b) - max(a), min(a) - max(b))
        best = max(best, gap)
    return best


__all__ = [
    "FootprintEstimate",
    "box_clearance",
    "center_offset_range",
    "enclosing_radius",
    "estimate_center",
    "partial_enclosing_radius",
    "square_corners",
]
