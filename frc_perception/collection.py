"""Bounded intake passes. Only estimated pose and perception tracks enter here."""

import math
import time
from dataclasses import dataclass


@dataclass
class CollectionConfig:
    enabled: bool = False
    adaptive: bool = False
    trajectory: bool = False
    coverage: bool = False
    refine: bool = False
    swerve: bool = False
    continuity: bool = False
    module_x: float = 11.25 * .0254
    module_y: float = 11 * .0254
    module_limit: float = 4.94
    yaw_accel: float = 8.0
    min_inward: float = .64
    extra_rays: int = 6
    sequence_s: float = 4.5
    alignment_lag_s: float = 0.12
    beam_width: int = 3
    density_cell_m: float = .2
    density_decay_s: float = 3.
    horizon_s: float = 3.
    # Neutral-zone viewpoints in blue-origin field coordinates.
    search_regions: tuple = ((7.5, 2.0), (9.0, 2.0), (9.0, 5.9), (7.5, 5.9))
    search_memory_s: float = 18.0
    width: float = 0.84
    length: float = 0.86
    opening: float = 0.84
    extension: float = 0.0
    piece_radius: float = 0.075
    edge_reserve: float = 0.055
    cruise: float = 2.8
    dense_speed: float = 2.05
    wall_speed: float = 1.0
    throughput: float = 7.0  # assumed pieces/s, for ranking only
    revisit_s: float = 1.6
    coast_m: float = 0.65
    max_span: float = 3.4
    max_tracks: int = 48
    max_rays: int = 12
    budget_ms: float = 5.0
    lane_angle: float = 0.19
    max_age_s: float = 0.65
    memory_s: float = 1.35
    discount: float = 0.55
    wall_backoff: float = 0.72
    wall_angle: float = 0.92

    @property
    def front(self):
        return self.length / 2 + self.extension


def footprint_fits(cfg, x, y, theta, length, width):
    c, s = abs(math.cos(theta)), abs(math.sin(theta))
    dx = c * cfg.front + s * cfg.width / 2
    dy = s * cfg.front + c * cfg.width / 2
    return dx <= x <= length - dx and dy <= y <= width - dy


def area(points, now):
    """Principal axis and extents, without fitting a line to an isolated point."""
    n = len(points)
    x = sum(p.x for p in points) / n
    y = sum(p.y for p in points) / n
    xx = sum((p.x - x) ** 2 for p in points)
    yy = sum((p.y - y) ** 2 for p in points)
    xy = sum((p.x - x) * (p.y - y) for p in points)
    a = 0.5 * math.atan2(2 * xy, xx - yy)
    c, s = math.cos(a), math.sin(a)
    u = [p.x * c + p.y * s for p in points]
    v = [p.y * c - p.x * s for p in points]
    length, width = max(u) - min(u), max(v) - min(v)
    return dict(
        center=[x, y],
        axis=a,
        length=length,
        width=width,
        count=n,
        confidence=sum(p.confidence for p in points) / n,
        age_s=max(0.0, now - max(p.last_seen for p in points)),
    )


def wall_pose(cfg, pose, point, length, width):
    """Align the outer intake lip diagonally. Never clamp the fuel itself."""
    x, y = point.x, point.y
    walls = [(y, 0, 1), (width - y, 0, -1), (x, 1, 0), (length - x, -1, 0)]
    dist, nx, ny = min(walls)
    tangent = (x - pose.x) * ny - (y - pose.y) * nx
    sign = 1 if tangent >= 0 else -1
    heading = math.atan2(-nx * sign, ny * sign) - sign * cfg.wall_angle
    c, s = math.cos(heading), math.sin(heading)
    normal = cfg.wall_backoff - dist
    side = (normal - cfg.front * math.sin(cfg.wall_angle)) / math.cos(cfg.wall_angle)
    side = min(
        cfg.opening / 2 - cfg.edge_reserve,
        max(-cfg.opening / 2 + cfg.edge_reserve, side),
    )
    offset = cfg.front * math.cos(cfg.wall_angle) - side * math.sin(cfg.wall_angle)
    tx = x + nx * normal - ny * sign * offset
    ty = y + ny * normal + nx * sign * offset
    depth = (x - tx) * c + (y - ty) * s
    lateral = (y - ty) * c - (x - tx) * s
    if (
        abs(depth - cfg.front) > cfg.piece_radius
        or abs(lateral) > cfg.opening / 2
        or not footprint_fits(cfg, tx, ty, heading, length, width)
        or (tx - pose.x) * c + (ty - pose.y) * s <= 0
    ):
        return None
    return tx, ty, heading


class Sweeps:
    def __init__(self, cfg):
        self.cfg = cfg
        self.previous = None
        self.cooldown = {}
        self.trace = {}

    def update_contacts(self, pose, now, active):
        cfg = self.cfg
        prev = self.previous
        self.previous = (pose, now)
        self.cooldown = {k: v for k, v in self.cooldown.items() if v[0] > now}
        if not active or not prev or not 0 < now - prev[1] < 0.2:
            return
        old = prev[0]
        if math.hypot(pose.x - old.x, pose.y - old.y) > 0.8:
            return
        c, s = math.cos(pose.theta), math.sin(pose.theta)
        dx, dy = pose.x - old.x, pose.y - old.y
        forward = dx * c + dy * s
        if forward <= 0 or abs(dy * c - dx * s) > forward:
            return
        for key, x, y in active["hits"]:
            along = (x - pose.x) * c + (y - pose.y) * s
            across = (y - pose.y) * c - (x - pose.x) * s
            if along <= cfg.front < along + forward and abs(across) < cfg.opening / 2:
                # Roller feedback is unavailable. Exposure is not confirmation.
                self.cooldown[key] = (now + cfg.revisit_s, x, y)

    def propose(self, nav, pose, tracks, robots, now, velocity):
        from .planning_navigator import Candidate

        started = time.perf_counter()
        cfg, limits = self.cfg, nav.cfg
        active = nav.active.target.sweep if nav.active else None
        self.update_contacts(pose, now, active)
        trace = self.trace = dict(
            exposed=list(self.cooldown), areas=[], skipped=[], transition="select"
        )

        def eligible(t):
            if now - t.last_seen > cfg.max_age_s or t.confidence <= 0:
                return False
            if t.track_id in self.cooldown:
                return False
            return not any(
                math.hypot(t.x - x, t.y - y) < cfg.piece_radius * 2
                for _, x, y in self.cooldown.values()
            )

        def distance(t):
            return math.hypot(t.x - pose.x, t.y - pose.y)

        pieces = sorted(
            (
                t
                for t in tracks
                if eligible(t) and distance(t) <= limits.max_target_distance_m
            ),
            key=distance,
        )[: cfg.max_tracks]
        options = []
        field = nav.geometry
        vx, vy = (velocity or (0, 0))[:2]
        rays = set()
        for t in pieces:
            if (time.perf_counter() - started) * 1000 > cfg.budget_ms:
                trace["budget_hit"] = True
                break
            if len(rays) >= cfg.max_rays:
                break
            bearing = math.atan2(t.y - pose.y, t.x - pose.x)
            wall = not field.contains(t.x, t.y, limits.wall_margin_m)
            if wall:
                point = wall_pose(cfg, pose, t, field.length_m, field.width_m)
                if not point:
                    trace["skipped"].append([t.track_id, "no intake intersection"])
                    continue
                x, y, heading = point
                hits = [t]
                rays.add(("wall", t.track_id))
                strategy = "angled wall"
            else:
                sector = round(bearing / 0.075)
                if sector in rays or distance(t) < cfg.front * 0.7:
                    continue
                rays.add(sector)
                c, s = math.cos(bearing), math.sin(bearing)
                lane = []
                for p in pieces:
                    dx, dy = p.x - pose.x, p.y - pose.y
                    u, v = dx * c + dy * s, dy * c - dx * s
                    if (
                        cfg.front * 0.65 < u <= distance(t) + cfg.max_span
                        and abs(v) <= cfg.opening / 2 - cfg.edge_reserve
                        and field.contains(p.x, p.y, limits.wall_margin_m)
                    ):
                        lane.append((u, p))
                if not lane:
                    continue
                lane.sort(key=lambda pair: pair[0])
                hits = [p for _, p in lane]
                # A stable endpoint beyond the last lip contact, never an
                # intermediate pose at each piece. Do not extend into a cell.
                end = lane[-1][0]
                for extra in (cfg.coast_m, cfg.coast_m / 2, 0.0):
                    x, y = pose.x + c * (end + extra), pose.y + s * (end + extra)
                    if field.contains(
                        x,
                        y,
                        nav.planner.required_clearance + limits.wall_margin_extra_m,
                    ) and (field.navgrid is None or not field.navgrid.blocked_at(x, y)):
                        break
                else:
                    continue
                heading = bearing
                strategy = "single" if len(hits) == 1 else "lane"
            local = [
                p
                for p in pieces
                if math.hypot(p.x - t.x, p.y - t.y) <= limits.cluster_radius_m
            ]
            region = area(local, now)
            if not wall:
                if region["width"] > cfg.opening:
                    strategy = "wide pass"
                    # Small crab angle only if all projected contacts still fit.
                    offset = math.copysign(
                        cfg.lane_angle, math.sin(pose.theta - bearing)
                    )
                    if all(
                        abs(
                            (p.y - pose.y) * c
                            - (p.x - pose.x) * s
                            - cfg.front * math.sin(offset)
                        )
                        <= (cfg.opening / 2 - cfg.edge_reserve) * math.cos(offset)
                        for p in hits
                    ):
                        heading += offset
                elif len(hits) > 2:
                    strategy = "dense pass" if region["width"] > 0.24 else "line"
            length = math.hypot(x - pose.x, y - pose.y)
            if length < 0.08:
                continue
            speed = min(
                limits.max_speed_mps,
                cfg.wall_speed
                if wall
                else cfg.dense_speed
                if len(hits) >= 4
                else cfg.cruise,
            )
            turn = abs(math.remainder(heading - pose.theta, math.tau))
            along = (vx * (x - pose.x) + vy * (y - pose.y)) / length
            duration = max(length / speed, len(hits) / cfg.throughput)
            duration += turn / limits.max_omega_radps + max(0, speed - along) / (
                2 * limits.max_accel_mps2
            )
            duration += max(0, -along) / limits.max_decel_mps2
            expected = sum(p.confidence for p in hits)
            # Penalize contested lanes. The normal clearance, crossing and
            # stopping checks remain authoritative even for the best lane.
            for robot in robots:
                dt = min(duration, 1.0) if robot.velocity_valid else 0.0
                rx, ry = robot.x + dt * robot.vx, robot.y + dt * robot.vy
                if (
                    math.hypot(rx - x, ry - y)
                    < limits.own_robot_radius_m
                    + limits.opponent_radius_m
                    + limits.safety_margin_m
                ):
                    expected *= 0.45
            ids = sorted(p.track_id for p in hits)
            sweep = dict(
                strategy=strategy,
                start=[pose.x, pose.y],
                end=[x, y],
                heading=heading,
                hits=[[p.track_id, p.x, p.y] for p in hits],
                region=region,
                wall=wall,
                width=cfg.opening,
                front=cfg.front,
                speed=speed,
                expected=expected,
                duration=duration,
                created=now,
            )
            candidate = Candidate(
                "pass:" + ",".join(map(str, ids)),
                "fuel_pocket",
                x,
                y,
                count=len(ids),
                track_ids=ids,
                final_heading=heading,
                tolerance_m=0.05 if wall else 0.15,
                sweep=sweep,
                distance_m=length,
                heading_error_rad=turn,
            )
            options.append(candidate)
        for a in options:
            best, upcoming = 0.0, None
            for b in options:
                if set(a.track_ids).intersection(b.track_ids):
                    continue
                x, y = b.sweep["hits"][0][1:]
                d = math.hypot(x - a.x, y - a.y)
                turn = abs(
                    math.remainder(
                        math.atan2(y - a.y, x - a.x) - a.final_heading, math.tau
                    )
                )
                # Compare complete, discounted sequences. Paying only for
                # reaching the next lane made a single-piece detour look
                # better than entering a nearby pile immediately.
                span = math.hypot(b.x - x, b.y - y)
                transition = d / b.sweep["speed"] + turn / limits.max_omega_radps
                service = max(
                    span / b.sweep["speed"], len(b.track_ids) / cfg.throughput
                )
                score = (a.sweep["expected"] + cfg.discount * b.sweep["expected"]) / (
                    a.sweep["duration"] + cfg.discount * (transition + service)
                )
                if score > best:
                    best, upcoming = score, [x, y]
            a.sweep["next"] = upcoming
            a.desirability = max(best, a.sweep["expected"] / a.sweep["duration"])
            trace["areas"].append(a.sweep)
        if active:
            old = nav.active.target
            remaining = math.hypot(old.x - pose.x, old.y - pose.y)
            ahead = (old.x - pose.x) * math.cos(old.final_heading) + (
                old.y - pose.y
            ) * math.sin(old.final_heading)
            observed = any(t.track_id in old.track_ids for t in pieces)
            if observed:
                active = dict(active, seen=now)
            recent = now - active.get("seen", active["created"]) < cfg.memory_s
            if remaining > old.tolerance_m and ahead > 0 and recent:
                extensions = [
                    a
                    for a in options
                    if not active["wall"]
                    and not a.sweep["wall"]
                    and abs(
                        math.remainder(a.final_heading - old.final_heading, math.tau)
                    )
                    < 0.24
                    and a.distance_m > remaining + 0.55
                    and remaining < 1.55
                    and set(a.track_ids) - set(old.track_ids)
                ]
                if not extensions:
                    from dataclasses import replace

                    keep = replace(
                        old,
                        sweep=active,
                        distance_m=remaining,
                        selected=False,
                        planned=False,
                        feasible=None,
                        rejected="",
                        score=None,
                    )
                    trace["transition"] = "continue"
                    options = [keep] + [
                        a
                        for a in options
                        if not set(old.track_ids).intersection(a.track_ids)
                    ]
                else:
                    trace["transition"] = "extend"
                    options = extensions + [
                        a
                        for a in options
                        if not set(old.track_ids).intersection(a.track_ids)
                        and a not in extensions
                    ]
            else:
                trace["transition"] = "release"
                options = [
                    a
                    for a in options
                    if not set(old.track_ids).intersection(a.track_ids)
                ]
        trace["evaluation_ms"] = (time.perf_counter() - started) * 1000
        return options
