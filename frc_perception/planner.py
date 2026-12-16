"""Route feasibility: grid A* over an inflated occupancy map.

Kept deliberately small and testable:

1. **Static clearance** -- distance from every grid cell centre to the
   nearest wall or static obstacle (from :mod:`field_geometry`), computed
   once per field.
2. **Dynamic obstacles** -- robots as circles.  Each is grown by its own
   radius; stale tracks grow further (they may have moved) and moving
   tracks add a bounded number of predicted positions.
3. **Inflation** -- a cell is blocked when its clearance is less than our
   robot's footprint radius plus a safety margin.  Planning a POINT
   through the inflated map is planning the ROBOT through the real one.
4. **A*** -- 8-connected, octile heuristic, no diagonal corner cutting
   (a diagonal step needs both orthogonal neighbours free), with an
   expansion budget and a wall-clock deadline.
5. **Simplification** -- greedy line-of-sight shortcutting, each shortcut
   checked against the CONTINUOUS clearance function (not the grid), so
   a simplified segment can never cut a corner the grid path avoided.
6. **Verification** -- every final segment is sampled and its minimum
   clearance reported; a path that fails verification is not returned.

A start inside the inflated zone (we were pushed there, or an obstacle
arrived) may only move to cells of strictly increasing clearance until it
is free again -- "escape", never "squeeze through".
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .field_geometry import FieldGeometry

Point = Tuple[float, float]

SQRT2 = math.sqrt(2.0)


@dataclass(frozen=True)
class CircleObstacle:
    x: float
    y: float
    radius_m: float
    #: Which robot track produced this circle (-1: none) and why:
    #: "observed" | "predicted" | "stale".
    track_id: int = -1
    kind: str = "observed"


@dataclass
class PlanResult:
    ok: bool
    path: List[Point] = field(default_factory=list)
    reason: str = ""
    length_m: float = 0.0
    #: Smallest clearance (distance from the robot CENTRE path to the nearest
    #: real surface) along the final path.  Must be >= footprint radius.
    min_clearance_m: float = float("inf")
    expansions: int = 0
    plan_time_s: float = 0.0
    #: The start was inside the inflated zone and the path escapes it.
    escaped_start: bool = False
    #: The goal cell itself was blocked; the path ends at the nearest free
    #: point within tolerance instead.
    goal_adjusted: bool = False


class GridPlanner:
    """Plan a point through the robot-inflated occupancy grid."""

    def __init__(
        self,
        geometry: FieldGeometry,
        resolution_m: float,
        robot_radius_m: float,
        safety_margin_m: float,
        wall_margin_extra_m: float = 0.0,
        clock: Callable[[], float] = time.perf_counter,
        passable_terrain: frozenset = frozenset(),
        terrain_speed_mps: Optional[Dict[str, float]] = None,
        cruise_speed_mps: Optional[float] = None,
        escape_min_outward_ratio: float = 0.0,
    ) -> None:
        if resolution_m <= 0:
            raise ValueError("resolution must be positive")
        self.geometry = geometry
        self.resolution = float(resolution_m)
        self.robot_radius = float(robot_radius_m)
        self.margin = float(safety_margin_m)
        self.wall_extra = float(wall_margin_extra_m)
        self.clock = clock
        #: While escaping the inflated zone, each step must gain at least this
        #: fraction of its length in clearance (0 = any strict gain; 0.5 = no
        #: more than 60 deg from straight out).
        self.escape_ratio = float(escape_min_outward_ratio)
        #: Terrain kinds this robot has a measured crossing limit for; every
        #: other terrain zone is treated as a wall.
        self.passable_terrain = frozenset(passable_terrain)

        self.nx = max(1, int(math.ceil(geometry.length_m / self.resolution)))
        self.ny = max(1, int(math.ceil(geometry.width_m / self.resolution)))
        xs = (np.arange(self.nx) + 0.5) * self.resolution
        ys = (np.arange(self.ny) + 0.5) * self.resolution
        self._gx, self._gy = np.meshgrid(xs, ys, indexing="ij")
        # Walls count a little extra: a bumper scraping the wall is worse
        # than one passing close to a robot that can move away.
        self.static_clearance = np.minimum(
            geometry.blocking_distance(self._gx, self._gy, self.passable_terrain),
            geometry.wall_distance(self._gx, self._gy) - self.wall_extra,
        )
        if geometry.navgrid is not None:
            # K8: a grid cell is blocked when it OVERLAPS any blocked navgrid
            # cell (max-norm distance from its centre below half a cell).
            # Outside, the value grows with the distance so A* can still
            # escape a start inside the grid's blocked area outward.
            nav = geometry.navgrid.signed_distance(self._gx, self._gy, linf=True) - self.resolution / 2
            self.static_clearance = np.minimum(
                self.static_clearance, self.required_clearance + np.where(nav > 0, np.inf, nav - 1e-6))
        # Travel-time weighting for passable terrain: a cell where any part
        # of the footprint (circle of robot_radius) is on a zone costs
        # cruise/limit times its length, so A* compares routes by TIME at
        # cruise speed.  Without it a slow bump looked as cheap as flat floor
        # (stress suite, terrain-versus-time).  Acceleration/braking into the
        # zone is not costed: an approximation, documented in STRESS_TESTS.md.
        self.terrain_speed = {k: float(v) for k, v in (terrain_speed_mps or {}).items()
                              if k in self.passable_terrain and v}
        self.cruise_speed = float(cruise_speed_mps) if cruise_speed_mps else None
        self.cost_factor = np.ones_like(self.static_clearance)
        if self.terrain_speed and self.cruise_speed:
            for zone in geometry.terrain:
                limit = self.terrain_speed.get(zone.kind)
                if not limit:
                    continue
                factor = max(1.0, self.cruise_speed / limit)
                touching = zone.distance(self._gx, self._gy) <= self.robot_radius
                self.cost_factor = np.where(touching, np.maximum(self.cost_factor, factor), self.cost_factor)
        self._weighted = bool(np.any(self.cost_factor > 1.0))
        # Any path across an entire slow strip pays at least its cheapest
        # edge surcharge per grid step, including on diagonals. Integrate
        # those minima with the same endpoint averaging as the edge cost.
        self._strip_cost = None
        if self._weighted:
            def prefix(axis):
                extra = self.cost_factor.min(axis=axis) - 1.0
                edges = self.resolution * 0.5 * (extra[1:] + extra[:-1])
                return [0.0, *np.cumsum(edges).tolist()]

            x_cost, y_cost = prefix(1), prefix(0)
            if x_cost[-1] or y_cost[-1]:
                self._strip_cost = x_cost, y_cost

    # -- geometry helpers ----------------------------------------------------

    @property
    def required_clearance(self) -> float:
        """Inflation radius: footprint plus margin."""
        return self.robot_radius + self.margin

    def clearance_at(self, x, y, obstacles: Sequence[CircleObstacle]) -> np.ndarray:
        """Exact clearance (no grid) at points: static, walls and robots."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        result = np.minimum(
            self.geometry.blocking_distance(x, y, self.passable_terrain),
            self.geometry.wall_distance(x, y) - self.wall_extra,
        )
        if self.geometry.navgrid is not None:
            # K8: exact check along segments: the robot CENTRE must stay out
            # of every blocked navgrid cell (PathPlanner's semantics, no
            # footprint inflation).  Inside a cell the clearance falls below
            # what is required by the depth.
            nav = self.geometry.navgrid.signed_distance(x, y)
            result = np.minimum(result, np.where(nav > 0, np.inf, self.required_clearance + nav - 1e-6))
        for obstacle in obstacles:
            result = np.minimum(result, np.hypot(x - obstacle.x, y - obstacle.y) - obstacle.radius_m)
        return result

    def segment_clearance(
        self, a: Point, b: Point, obstacles: Sequence[CircleObstacle], step: Optional[float] = None
    ) -> float:
        """Minimum exact clearance along segment a->b."""
        step = step or self.resolution * 0.25
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(2, int(math.ceil(length / step)) + 1)
        t = np.linspace(0.0, 1.0, n)
        xs = a[0] + t * (b[0] - a[0])
        ys = a[1] + t * (b[1] - a[1])
        return float(np.min(self.clearance_at(xs, ys, obstacles)))

    def segment_cost(self, a: Point, b: Point) -> float:
        """Length of a->b weighted by the terrain time factor (== length on flat floor)."""
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if not self._weighted or length <= 0.0:
            return length
        n = max(2, int(math.ceil(length / (self.resolution * 0.5))) + 1)
        t = np.linspace(0.0, 1.0, n)
        i = np.clip(((a[0] + t * (b[0] - a[0])) / self.resolution).astype(int), 0, self.nx - 1)
        j = np.clip(((a[1] + t * (b[1] - a[1])) / self.resolution).astype(int), 0, self.ny - 1)
        return float(length * np.mean(self.cost_factor[i, j]))

    def path_cost(self, path: Sequence[Point]) -> float:
        return sum(self.segment_cost(a, b) for a, b in zip(path, path[1:]))

    def path_clearance(self, path: Sequence[Point], obstacles: Sequence[CircleObstacle]) -> float:
        if len(path) < 2:
            if path:
                return float(self.clearance_at(path[0][0], path[0][1], obstacles))
            return float("inf")
        return min(self.segment_clearance(a, b, obstacles) for a, b in zip(path, path[1:]))

    def cell_of(self, x: float, y: float) -> Tuple[int, int]:
        i = int(min(max(x / self.resolution, 0), self.nx - 1))
        j = int(min(max(y / self.resolution, 0), self.ny - 1))
        return i, j

    def center_of(self, i: int, j: int) -> Point:
        return ((i + 0.5) * self.resolution, (j + 0.5) * self.resolution)

    def clearance_grid(self, obstacles: Sequence[CircleObstacle]) -> np.ndarray:
        grid = self.static_clearance.copy()
        for obstacle in obstacles:
            # Only touch the window the circle can influence.
            reach = obstacle.radius_m + self.required_clearance + 2 * self.resolution
            i0, j0 = self.cell_of(obstacle.x - reach, obstacle.y - reach)
            i1, j1 = self.cell_of(obstacle.x + reach, obstacle.y + reach)
            window = (slice(i0, i1 + 1), slice(j0, j1 + 1))
            d = np.hypot(self._gx[window] - obstacle.x, self._gy[window] - obstacle.y) - obstacle.radius_m
            grid[window] = np.minimum(grid[window], d)
        return grid

    # -- planning ------------------------------------------------------------

    def plan(
        self,
        start: Point,
        goal: Point,
        obstacles: Sequence[CircleObstacle] = (),
        goal_tolerance_m: float = 0.0,
        max_expansions: int = 40000,
        deadline_s: Optional[float] = None,
        start_obstacles: Optional[Sequence[CircleObstacle]] = None,
        escape_ratio: Optional[float] = None,
    ) -> PlanResult:
        """``start_obstacles``: what the deep-overlap refusal at the start is
        judged on (robots where they were actually seen).  Default: the
        planning obstacles.  A predicted or stale-grown circle over our start
        is escaped (clearance must increase), not refused.

        ``escape_ratio`` overrides ``escape_min_outward_ratio`` for this plan
        only (the navigator makes exploration escape decisively)."""
        started = self.clock()
        result = self._plan(start, goal, obstacles, goal_tolerance_m, max_expansions, deadline_s, started,
                            start_obstacles, self.escape_ratio if escape_ratio is None else float(escape_ratio))
        result.plan_time_s = self.clock() - started
        return result

    def _plan(self, start, goal, obstacles, goal_tolerance_m, max_expansions, deadline_s, started,
              start_obstacles=None, ratio=None) -> PlanResult:
        if ratio is None:
            ratio = self.escape_ratio
        geometry = self.geometry
        if not geometry.contains(start[0], start[1]):
            return PlanResult(False, reason="start_outside_field")
        if not geometry.contains(goal[0], goal[1]):
            return PlanResult(False, reason="goal_outside_field")

        need = self.required_clearance
        start_clear = float(self.clearance_at(start[0], start[1], obstacles))
        deep = start_clear if start_obstacles is None else float(
            self.clearance_at(start[0], start[1], start_obstacles))
        if deep < self.robot_radius * 0.5:
            # Deep overlap: a sensor error or a real collision. Do not try to
            # "escape" through an obstacle we are apparently inside.
            return PlanResult(False, reason="start_in_collision")

        clearance = self.clearance_grid(obstacles)
        free = clearance >= need

        gi, gj = self.cell_of(*goal)
        goal_adjusted = False
        if not free[gi, gj]:
            found = self._nearest_free(free, goal, goal_tolerance_m)
            if found is None:
                return PlanResult(False, reason="goal_blocked")
            gi, gj = found
            goal_adjusted = True
        goal_point = goal if not goal_adjusted else self.center_of(gi, gj)

        si, sj = self.cell_of(*start)
        escaped = not free[si, sj]

        nx, ny = self.nx, self.ny
        flat_free = free.ravel()
        flat_clear = clearance.ravel()
        flat_cost = self.cost_factor.ravel()
        weighted = self._weighted
        start_idx = si * ny + sj
        goal_idx = gi * ny + gj
        res = self.resolution

        strips = self._strip_cost

        def h(idx: int) -> float:
            i, j = divmod(idx, ny)
            dx, dy = abs(i - gi), abs(j - gj)
            base = res * ((dx + dy) + (SQRT2 - 2.0) * min(dx, dy))
            if strips is None:
                return base
            # A diagonal crosses both axes. Taking the larger bound avoids
            # charging twice and keeps the heuristic consistent.
            xs, ys = strips
            return base + max(abs(xs[i] - xs[gi]), abs(ys[j] - ys[gj]))

        g = {start_idx: 0.0}
        parent = {start_idx: -1}
        open_heap = [(h(start_idx), 0.0, start_idx)]
        closed = set()
        expansions = 0
        moves = (
            (1, 0, res), (-1, 0, res), (0, 1, res), (0, -1, res),
            (1, 1, res * SQRT2), (1, -1, res * SQRT2), (-1, 1, res * SQRT2), (-1, -1, res * SQRT2),
        )
        found_goal = False
        while open_heap:
            _f, cost, idx = heapq.heappop(open_heap)
            if idx in closed:
                continue
            if idx == goal_idx:
                found_goal = True
                break
            closed.add(idx)
            expansions += 1
            if expansions > max_expansions:
                return PlanResult(False, reason="planning_budget_exceeded", expansions=expansions)
            if deadline_s is not None and (expansions & 255) == 0 and self.clock() - started > deadline_s:
                return PlanResult(False, reason="planning_timeout", expansions=expansions)
            ci, cj = divmod(idx, ny)
            here_free = flat_free[idx]
            here_clear = flat_clear[idx]
            if idx == start_idx and escaped:
                # Escaping: compare with the clearance we ACTUALLY have, not
                # the start cell's centre, or the first step can move closer.
                here_clear = max(here_clear, start_clear)
            for di, dj, step in moves:
                ni, nj = ci + di, cj + dj
                if ni < 0 or nj < 0 or ni >= nx or nj >= ny:
                    continue
                nidx = ni * ny + nj
                if nidx in closed:
                    continue
                if not flat_free[nidx]:
                    # Escaping the inflated zone: only outward, by at least
                    # escape_ratio of the step (no sliding around a robot).
                    # The start is not at a cell centre, so its first step
                    # is too coarse to judge: any strict gain, as before.
                    gain = 0.0 if idx == start_idx else ratio * step
                    if here_free or flat_clear[nidx] <= here_clear + gain - 1e-9:
                        continue
                if di and dj:
                    # No corner cutting: both orthogonal neighbours must be
                    # passable (free, or escaping outward).
                    a = ci * ny + nj
                    b = ni * ny + cj
                    if not (flat_free[a] or flat_clear[a] > here_clear) or not (
                        flat_free[b] or flat_clear[b] > here_clear
                    ):
                        continue
                new_cost = cost + (step * 0.5 * (flat_cost[idx] + flat_cost[nidx]) if weighted else step)
                if new_cost < g.get(nidx, math.inf):
                    g[nidx] = new_cost
                    parent[nidx] = idx
                    heapq.heappush(open_heap, (new_cost + h(nidx), new_cost, nidx))

        if not found_goal:
            return PlanResult(False, reason="no_route", expansions=expansions)

        cells: List[int] = []
        idx = goal_idx
        while idx != -1:
            cells.append(idx)
            idx = parent[idx]
        cells.reverse()
        raw = [start] + [self.center_of(*divmod(c, ny)) for c in cells[1:-1]] + [goal_point]
        if len(raw) == 1:
            raw.append(goal_point)

        path = self.simplify(raw, obstacles, escaped, ratio)
        min_clear = self.path_clearance(path, obstacles)
        # Verification. The grid guarantees `need` at cell centres; between
        # centres the exact clearance may dip by up to ~half a diagonal cell.
        slack = res * SQRT2 * 0.5
        # An escape only has to keep the clearance it starts with, even when
        # that is below the footprint radius (a robot parked against us).
        floor = min(self.robot_radius, start_clear) - 1e-3 if escaped else max(self.robot_radius, need - slack)
        if min_clear < floor - 1e-9:
            # The grid and the continuous check disagree (e.g. a goal right at
            # the edge). Refuse rather than return an unverified path.
            return PlanResult(False, reason="path_failed_verification", expansions=expansions,
                              min_clearance_m=min_clear)
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))
        return PlanResult(
            True, path=path, reason="ok", length_m=length, min_clearance_m=min_clear,
            expansions=expansions, escaped_start=escaped, goal_adjusted=goal_adjusted,
        )

    def simplify(self, raw: Sequence[Point], obstacles: Sequence[CircleObstacle], escaped: bool,
                 escape_ratio: Optional[float] = None) -> List[Point]:
        """Greedy line-of-sight shortcutting, checked continuously."""
        ratio = self.escape_ratio if escape_ratio is None else escape_ratio
        need = self.required_clearance
        if len(raw) <= 2:
            return list(raw)
        path = [raw[0]]
        i = 0
        cum = None
        if self._weighted:
            cum = [0.0]
            for a, b in zip(raw, raw[1:]):
                cum.append(cum[-1] + self.segment_cost(a, b))
        # Every shortcut includes both endpoints. An endpoint below the
        # clearance threshold disproves a shortcut without sampling its
        # interior. Particularly important for long inflated-zone escapes.
        endpoints = None
        if escaped:
            x, y = np.asarray(raw).T
            endpoints = self.clearance_at(x, y, obstacles)
        while i < len(raw) - 1:
            best = i + 1
            threshold = need
            if escaped and i == 0:
                threshold = min(need, self.segment_clearance(raw[0], raw[1], obstacles))
            outward = escaped and ratio > 0 and endpoints is not None and endpoints[i] < need
            if endpoints is not None and endpoints[i] < threshold - 1e-9:
                path.append(raw[best])
                i = best
                continue
            for j in range(len(raw) - 1, i + 1, -1):
                if endpoints is not None and endpoints[j] < threshold - 1e-9:
                    continue
                if cum is not None and self.segment_cost(raw[i], raw[j]) > cum[j] - cum[i] + 1e-6:
                    continue  # a straighter line that spends longer on slow terrain
                if outward:
                    # Still inside the margin: a shortcut must leave it as
                    # decisively as the grid steps it replaces.
                    target = min(endpoints[j], need)
                    if target - endpoints[i] < ratio * math.dist(raw[i], raw[j]) - 1e-6:
                        continue
                if self.segment_clearance(raw[i], raw[j], obstacles) >= threshold - 1e-9:
                    best = j
                    break
            path.append(raw[best])
            i = best
        return path

    def _nearest_free(self, free: np.ndarray, goal: Point, tolerance: float) -> Optional[Tuple[int, int]]:
        if tolerance <= 0:
            return None
        reach = int(math.ceil(tolerance / self.resolution))
        gi, gj = self.cell_of(*goal)
        best = None
        best_d = math.inf
        for i in range(max(0, gi - reach), min(self.nx, gi + reach + 1)):
            for j in range(max(0, gj - reach), min(self.ny, gj + reach + 1)):
                if not free[i, j]:
                    continue
                cx, cy = self.center_of(i, j)
                d = math.hypot(cx - goal[0], cy - goal[1])
                if d <= tolerance and d < best_d:
                    best, best_d = (i, j), d
        return best


def path_length(path: Sequence[Point]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))


def remaining_path(path: Sequence[Point], x: float, y: float) -> Tuple[List[Point], int]:
    """The path from the closest point to (x, y) onward, and the segment index."""
    if len(path) < 2:
        return list(path), 0
    best_i, best_d, best_p = 0, math.inf, path[0]
    for i, (a, b) in enumerate(zip(path, path[1:])):
        dx, dy = b[0] - a[0], b[1] - a[1]
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / l2))
        p = (a[0] + t * dx, a[1] + t * dy)
        d = math.hypot(p[0] - x, p[1] - y)
        if d < best_d - 1e-9:
            best_i, best_d, best_p = i, d, p
    return [best_p] + list(path[best_i + 1:]), best_i


def lookahead_point(path: Sequence[Point], x: float, y: float, distance: float) -> Point:
    """The point ``distance`` metres along the path past the closest point."""
    rest, _ = remaining_path(path, x, y)
    if len(rest) < 2:
        return rest[-1] if rest else (x, y)
    left = distance
    for a, b in zip(rest, rest[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg >= left and seg > 1e-12:
            t = left / seg
            return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
        left -= seg
    return rest[-1]


__all__ = [
    "CircleObstacle",
    "GridPlanner",
    "PlanResult",
    "lookahead_point",
    "path_length",
    "remaining_path",
]
