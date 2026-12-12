"""The team's PathPlanner navgrid as a static obstacle map (K8).

``deploy/pathplanner/navgrid.json`` (PathPlanner GUI) holds::

    {"field_size": {"x": 16.54, "y": 8.07}, "nodeSizeMeters": 0.3,
     "grid": [[false, true, ...], ...]}      # grid[row][col], row = y, col = x

PathPlannerLib 2026.1.2's ``LocalADStar`` (read from its sources jar)
loads every ``true`` as a blocked cell ``(col, row)`` covering
``[col*node, (col+1)*node) x [row*node, (row+1)*node)`` and plans the
robot CENTRE as a point between cell centres -- it does NOT inflate the
cells by the robot's size; the grid itself is expected to carry the
clearance.  The Jetson planner therefore keeps its centre out of every
blocked cell without adding its footprint on top, so both planners agree
on what is blocked.

numpy only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np


class NavGridError(ValueError):
    pass


def _runs(mask: np.ndarray, node: float) -> np.ndarray:
    """Merge each row's consecutive cells into rectangles (x0, y0, x1, y1)."""
    rects: List[Tuple[float, float, float, float]] = []
    for r in range(mask.shape[0]):
        c = 0
        row = mask[r]
        while c < row.size:
            if row[c]:
                start = c
                while c < row.size and row[c]:
                    c += 1
                rects.append((start * node, r * node, c * node, (r + 1) * node))
            else:
                c += 1
    return np.asarray(rects, float).reshape(-1, 4)


def _rect_distance(x: np.ndarray, y: np.ndarray, rects: np.ndarray, linf: bool) -> np.ndarray:
    """Distance from points to the nearest rectangle (0 inside); inf if none."""
    out = np.full(np.broadcast(x, y).shape, np.inf)
    if rects.size == 0:
        return out
    xf, yf = np.ravel(x)[:, None], np.ravel(y)[:, None]
    dx = np.maximum(np.maximum(rects[:, 0] - xf, 0.0), xf - rects[:, 2])
    dy = np.maximum(np.maximum(rects[:, 1] - yf, 0.0), yf - rects[:, 3])
    d = np.maximum(dx, dy) if linf else np.hypot(dx, dy)
    return d.min(axis=1).reshape(out.shape)


@dataclass
class NavGrid:
    node_m: float
    blocked: np.ndarray  # [rows (y), cols (x)] bool
    length_m: float
    width_m: float
    path: str = ""
    source: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._blocked_rects = _runs(self.blocked, self.node_m)
        self._free_rects = _runs(~self.blocked, self.node_m)

    @staticmethod
    def from_dict(payload: Dict[str, Any], path: str = "") -> "NavGrid":
        try:
            node = float(payload["nodeSizeMeters"])
            grid = payload["grid"]
            size = payload.get("field_size") or {}
        except (KeyError, TypeError, ValueError) as exc:
            raise NavGridError(f"not a PathPlanner navgrid: {exc}") from exc
        if not (math.isfinite(node) and node > 0):
            raise NavGridError("nodeSizeMeters must be positive")
        if not isinstance(grid, list) or not grid or not isinstance(grid[0], list) or not grid[0]:
            raise NavGridError("grid must be a non-empty list of rows")
        cols = len(grid[0])
        if any(not isinstance(row, list) or len(row) != cols for row in grid):
            raise NavGridError("every grid row must have the same length")
        if any(type(v) is not bool for row in grid for v in row):
            raise NavGridError("cells must be JSON booleans")
        blocked = np.asarray(grid, dtype=bool)
        try:
            length = float(size.get("x", cols * node))
            width = float(size.get("y", len(grid) * node))
        except (TypeError, ValueError) as exc:
            raise NavGridError(f"bad field_size: {exc}") from exc
        if not all(math.isfinite(v) and v > 0 for v in (length, width)):
            raise NavGridError("field dimensions must be positive and finite")
        return NavGrid(node, blocked, length, width, path)

    @property
    def rows(self) -> int:
        return int(self.blocked.shape[0])

    @property
    def cols(self) -> int:
        return int(self.blocked.shape[1])

    @property
    def blocked_count(self) -> int:
        return int(self.blocked.sum())

    def blocked_at(self, x, y) -> np.ndarray:
        """PathPlanner's own rule: cell = floor(pos / node)."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        c = np.floor(x / self.node_m).astype(int)
        r = np.floor(y / self.node_m).astype(int)
        inside = (c >= 0) & (c < self.cols) & (r >= 0) & (r < self.rows)
        out = np.zeros(np.broadcast(x, y).shape, dtype=bool)
        out[inside] = self.blocked[r[inside], c[inside]]
        return out if out.shape else bool(out)

    def signed_distance(self, x, y, linf: bool = False) -> np.ndarray:
        """Positive outside the blocked cells (distance to the nearest one),
        negative inside (minus the distance to the nearest free cell).
        ``linf`` measures with the max-norm (cell-overlap tests)."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        outside = _rect_distance(x, y, self._blocked_rects, linf)
        inside = np.asarray(self.blocked_at(x, y), bool)
        if np.any(inside):
            depth = _rect_distance(x, y, self._free_rects, linf)
            outside = np.where(inside, -np.minimum(depth, 10.0), outside)
        return outside

    def summary(self) -> Dict[str, Any]:
        return {"path": self.path, "node_m": self.node_m, "cols": self.cols, "rows": self.rows,
                "blocked_cells": self.blocked_count,
                "field_m": [self.length_m, self.width_m], **self.source}


def load_navgrid(path: str) -> NavGrid:
    import hashlib

    with open(path, "rb") as handle:
        data = handle.read()
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise NavGridError(f"{path}: not JSON ({exc})") from exc
    nav = NavGrid.from_dict(payload, path)
    nav.source = {"sha256": hashlib.sha256(data).hexdigest()}
    return nav


__all__ = ["NavGrid", "NavGridError", "load_navgrid"]
