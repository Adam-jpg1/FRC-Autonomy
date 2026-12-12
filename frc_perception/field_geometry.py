"""Static field geometry and named poses -- DATA, not code.

Reusable robot code never hard-codes a season.  A field is described by
one JSON file (``data/fields/*.json``) holding:

* the field rectangle (the planner's walls),
* static obstacles (rectangles, polygons, circles) in WPILib blue-origin
  field coordinates,
* named poses (start, staging, scoring...) with optional headings,
* provenance: where every number came from, whether it is SYNTHETIC, and
  whether it has been VERIFIED against official drawings.

AprilTag poses are NOT in this file; they live in the official WPILib
layout (``field_map.py``).  The two are loaded and identified separately
so a decision log records exactly which of each was in use.

Schema (``"schema": "frc-field-geometry/1"``)::

    {
      "schema": "frc-field-geometry/1",
      "id": "practice-synthetic-v1",
      "name": "...",
      "synthetic": true,            # true == made up for offline testing
      "verified": false,            # true only after checking against drawings
      "source": {"...": "..."},     # free-form provenance
      "field": {"length_m": 8.0, "width_m": 5.0},
      "obstacles": [
        {"name": "crate", "type": "rect", "x_min": .., "y_min": .., "x_max": .., "y_max": ..},
        {"name": "post",  "type": "circle", "x": .., "y": .., "radius_m": ..},
        {"name": "ramp",  "type": "polygon", "points": [[x, y], ...]}
      ],
      "poses": {"score": {"x": .., "y": .., "theta_deg": 0.0, "tolerance_m": 0.15}},
      "todo": ["things still missing"]
    }
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA = "frc-field-geometry/1"


class FieldGeometryError(ValueError):
    pass


@dataclass(frozen=True)
class StaticObstacle:
    name: str
    #: Polygon vertices (counter-clockwise or clockwise), or empty for a circle.
    points: Tuple[Tuple[float, float], ...] = ()
    circle: Optional[Tuple[float, float, float]] = None  # (x, y, radius)

    def distance(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Signed distance from points to the obstacle surface (<0 inside)."""
        if self.circle is not None:
            cx, cy, r = self.circle
            return np.hypot(x - cx, y - cy) - r
        return polygon_signed_distance(np.asarray(self.points, float), x, y)

    def as_dict(self) -> Dict[str, Any]:
        if self.circle is not None:
            return {"name": self.name, "type": "circle", "x": self.circle[0],
                    "y": self.circle[1], "radius_m": self.circle[2]}
        return {"name": self.name, "type": "polygon", "points": [list(p) for p in self.points]}


@dataclass(frozen=True)
class TerrainZone:
    """Drivable-but-not-flat ground: a bump, ramp or step.

    It is NOT an obstacle by itself.  Whether a robot may cross it, and how
    fast, is a property of the ROBOT (``navigation.terrain_crossing_speed_mps``
    keyed by ``kind``).  A kind with no measured limit is impassable and the
    planner routes around it like a wall.
    """

    name: str
    kind: str
    points: Tuple[Tuple[float, float], ...]

    def distance(self, x, y) -> np.ndarray:
        return polygon_signed_distance(np.asarray(self.points, float), x, y)

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "type": "polygon",
                "points": [list(p) for p in self.points]}


def polygon_signed_distance(poly: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorized signed distance to a simple polygon (negative inside)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    best = np.full(np.broadcast(x, y).shape, np.inf)
    inside = np.zeros(best.shape, bool)
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / max(length2, 1e-12), 0.0, 1.0)
        best = np.minimum(best, np.hypot(x - (ax + t * dx), y - (ay + t * dy)))
        # even-odd ray cast
        crosses = ((ay > y) != (by > y)) & (
            x < (bx - ax) * (y - ay) / np.where(by - ay == 0, 1e-12, by - ay) + ax
        )
        inside ^= crosses
    return np.where(inside, -best, best)


@dataclass(frozen=True)
class NamedPose:
    name: str
    x: float
    y: float
    #: Arrival heading, radians; None == any heading.
    theta: Optional[float] = None
    tolerance_m: float = 0.15

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "x": self.x, "y": self.y,
                "theta_deg": None if self.theta is None else math.degrees(self.theta),
                "tolerance_m": self.tolerance_m}


@dataclass
class FieldGeometry:
    id: str
    name: str
    length_m: float
    width_m: float
    obstacles: List[StaticObstacle] = field(default_factory=list)
    poses: Dict[str, NamedPose] = field(default_factory=dict)
    terrain: List[TerrainZone] = field(default_factory=list)
    synthetic: bool = False
    verified: bool = False
    source: Dict[str, Any] = field(default_factory=dict)
    todo: List[str] = field(default_factory=list)
    path: str = ""
    sha256: str = ""
    #: K8: the team's PathPlanner navgrid (navgrid.NavGrid), or None.  Its
    #: cells keep the robot CENTRE out (PathPlanner's own semantics).
    navgrid: Any = None

    @property
    def label(self) -> str:
        flags = []
        if self.synthetic:
            flags.append("SYNTHETIC")
        if not self.verified:
            flags.append("UNVERIFIED")
        return f"{self.id} ({', '.join(flags) or 'verified'})"

    def static_distance(self, x, y) -> np.ndarray:
        """Distance to the nearest static obstacle surface (inf if none)."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        result = np.full(np.broadcast(x, y).shape, np.inf)
        for obstacle in self.obstacles:
            result = np.minimum(result, obstacle.distance(x, y))
        return result

    def terrain_distance(self, x, y, kinds: Optional[Sequence[str]] = None) -> np.ndarray:
        """Signed distance to the nearest terrain zone (of ``kinds``; all if None)."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        result = np.full(np.broadcast(x, y).shape, np.inf)
        for zone in self.terrain:
            if kinds is None or zone.kind in kinds:
                result = np.minimum(result, zone.distance(x, y))
        return result

    def blocking_distance(self, x, y, passable_kinds=frozenset()) -> np.ndarray:
        """Distance to anything the robot may not drive over: static
        obstacles plus every terrain zone whose kind is not passable."""
        blocked = [z.kind for z in self.terrain if z.kind not in passable_kinds]
        result = self.static_distance(x, y)
        if blocked:
            result = np.minimum(result, self.terrain_distance(x, y, blocked))
        return result

    def wall_distance(self, x, y) -> np.ndarray:
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        return np.minimum.reduce([x, self.length_m - x, y, self.width_m - y])

    def contains(self, x: float, y: float, margin_m: float = 0.0) -> bool:
        return margin_m <= x <= self.length_m - margin_m and margin_m <= y <= self.width_m - margin_m

    def pose(self, name: str) -> NamedPose:
        if name not in self.poses:
            raise KeyError(f"field {self.id!r} has no pose named {name!r}; have {sorted(self.poses)}")
        return self.poses[name]

    def summary(self) -> Dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "synthetic": self.synthetic,
            "verified": self.verified, "sha256": self.sha256, "path": self.path,
            "length_m": self.length_m, "width_m": self.width_m,
            "obstacles": [o.as_dict() for o in self.obstacles],
            "terrain": [z.as_dict() for z in self.terrain],
            "poses": {k: v.as_dict() for k, v in self.poses.items()},
            "source": self.source, "todo": self.todo,
            "navgrid": None if self.navgrid is None else self.navgrid.summary(),
        }


def bounds_only(length_m: float, width_m: float, ident: str = "bounds-only") -> FieldGeometry:
    """Walls and nothing else (e.g. from the AprilTag layout's field size)."""
    return FieldGeometry(ident, ident, length_m, width_m, verified=False,
                         source={"note": "field rectangle only; no static obstacles known"})


def parse_field_geometry(payload: Dict[str, Any], path: str = "", sha256: str = "") -> FieldGeometry:
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise FieldGeometryError(f"not a {SCHEMA} document")
    try:
        length = float(payload["field"]["length_m"])
        width = float(payload["field"]["width_m"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FieldGeometryError(f"bad field size: {exc}") from exc
    if not (math.isfinite(length) and math.isfinite(width) and length > 0 and width > 0):
        raise FieldGeometryError("field size must be positive and finite")

    obstacles: List[StaticObstacle] = []
    names = set()
    for index, raw in enumerate(payload.get("obstacles", [])):
        name = str(raw.get("name", f"obstacle{index}"))
        if name in names:
            raise FieldGeometryError(f"duplicate obstacle name {name!r}")
        names.add(name)
        kind = raw.get("type")
        try:
            if kind == "rect":
                x0, y0, x1, y1 = (float(raw[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
                if x1 <= x0 or y1 <= y0:
                    raise FieldGeometryError(f"{name}: empty rectangle")
                pts = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
                obstacle = StaticObstacle(name, points=pts)
            elif kind == "polygon":
                pts = tuple((float(p[0]), float(p[1])) for p in raw["points"])
                if len(pts) < 3:
                    raise FieldGeometryError(f"{name}: polygon needs >= 3 points")
                obstacle = StaticObstacle(name, points=pts)
            elif kind == "circle":
                r = float(raw["radius_m"])
                if r <= 0:
                    raise FieldGeometryError(f"{name}: radius must be positive")
                obstacle = StaticObstacle(name, circle=(float(raw["x"]), float(raw["y"]), r))
            else:
                raise FieldGeometryError(f"{name}: unknown obstacle type {kind!r}")
        except (KeyError, TypeError, ValueError) as exc:
            raise FieldGeometryError(f"{name}: malformed ({exc})") from exc
        coords = list(obstacle.points) or [obstacle.circle[:2]]
        for px, py in coords:
            if not (math.isfinite(px) and math.isfinite(py)):
                raise FieldGeometryError(f"{name}: non-finite coordinate")
            if not (-0.5 <= px <= length + 0.5 and -0.5 <= py <= width + 0.5):
                raise FieldGeometryError(f"{name}: ({px}, {py}) is outside the field")
        obstacles.append(obstacle)

    terrain: List[TerrainZone] = []
    for index, raw in enumerate(payload.get("terrain", [])):
        name = str(raw.get("name", f"terrain{index}"))
        if name in names:
            raise FieldGeometryError(f"duplicate name {name!r}")
        names.add(name)
        kind = str(raw.get("kind", "")).strip()
        if not kind:
            raise FieldGeometryError(f"{name}: terrain needs a 'kind' (e.g. 'bump')")
        try:
            if raw.get("type") == "rect":
                x0, y0, x1, y1 = (float(raw[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
                if x1 <= x0 or y1 <= y0:
                    raise FieldGeometryError(f"{name}: empty rectangle")
                pts = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
            elif raw.get("type") == "polygon":
                pts = tuple((float(p[0]), float(p[1])) for p in raw["points"])
                if len(pts) < 3:
                    raise FieldGeometryError(f"{name}: polygon needs >= 3 points")
            else:
                raise FieldGeometryError(f"{name}: terrain type must be rect or polygon")
        except (KeyError, TypeError, ValueError) as exc:
            raise FieldGeometryError(f"{name}: malformed ({exc})") from exc
        for px, py in pts:
            if not (math.isfinite(px) and math.isfinite(py)):
                raise FieldGeometryError(f"{name}: non-finite coordinate")
        terrain.append(TerrainZone(name, kind, pts))

    poses: Dict[str, NamedPose] = {}
    for name, raw in (payload.get("poses") or {}).items():
        try:
            x, y = float(raw["x"]), float(raw["y"])
            theta = raw.get("theta_deg")
            pose = NamedPose(
                str(name), x, y,
                None if theta is None else math.radians(float(theta)),
                float(raw.get("tolerance_m", 0.15)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise FieldGeometryError(f"pose {name}: malformed ({exc})") from exc
        if not (0.0 <= x <= length and 0.0 <= y <= width):
            raise FieldGeometryError(f"pose {name} at ({x}, {y}) is outside the field")
        poses[str(name)] = pose

    geometry = FieldGeometry(
        id=str(payload.get("id", "unnamed")),
        name=str(payload.get("name", "")),
        length_m=length,
        width_m=width,
        obstacles=obstacles,
        poses=poses,
        terrain=terrain,
        synthetic=bool(payload.get("synthetic", False)),
        verified=bool(payload.get("verified", False)),
        source=dict(payload.get("source", {})),
        todo=list(payload.get("todo", [])),
        path=path,
        sha256=sha256,
    )
    for pose in poses.values():
        if float(geometry.static_distance(pose.x, pose.y)) < 0.0:
            raise FieldGeometryError(f"pose {pose.name} lies inside a static obstacle")
    return geometry


def load_field_geometry(path: str) -> FieldGeometry:
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        raise FieldGeometryError(f"cannot read field geometry {path!r}: {exc}") from exc
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FieldGeometryError(f"{path!r} is not valid JSON: {exc}") from exc
    return parse_field_geometry(payload, path, hashlib.sha256(data).hexdigest())


def try_load_field_geometry(path: str):
    try:
        return load_field_geometry(path), ""
    except FieldGeometryError as exc:
        return None, str(exc)


__all__ = [
    "FieldGeometry",
    "FieldGeometryError",
    "NamedPose",
    "SCHEMA",
    "StaticObstacle",
    "bounds_only",
    "load_field_geometry",
    "parse_field_geometry",
    "polygon_signed_distance",
    "try_load_field_geometry",
]
