"""Rolling straight corridors compatible with the team's pose receiver."""

import math
import time
from dataclasses import replace

import numpy as np


class Corridors:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cells = {}
        self.last_observation = {}
        self.previous = None
        self.serial = 0
        self.failed = []
        self.wall_attempts = {}
        self.trace = {}

    def update(self, pose, tracks, robots, now):
        cfg = self.cfg
        step = cfg.density_cell_m
        c, s = math.cos(pose.theta), math.sin(pose.theta)
        prev = self.previous
        self.previous = pose, now
        rotating_lip = cfg.refine and cfg.swerve and prev and 0 < now-prev[1] < .2
        if rotating_lip:
            from .swerve import lip_velocity
            old_c, old_s = math.cos(prev[0].theta), math.sin(prev[0].theta)
            yaw_delta = math.remainder(pose.theta - prev[0].theta, math.tau)
        for key, (p, t) in list(self.cells.items()):
            x, y = [(i + 0.5) * step for i in key]
            p *= math.exp(-max(0, now - t) / cfg.density_decay_s)
            if prev and 0 < now - prev[1] < 0.2:
                dx, dy = pose.x - prev[0].x, pose.y - prev[0].y
                forward = dx * c + dy * s
                u = (x - pose.x) * c + (y - pose.y) * s
                side = (y - pose.y) * c - (x - pose.x) * s
                previous_depth = u + forward
                width = cfg.opening / 2
                if rotating_lip:
                    # Integrate normal motion at this lip station over dt.
                    # Use both actual projected depths, including rotation.
                    previous_depth = (x-prev[0].x)*old_c + (y-prev[0].y)*old_s
                    normal, _ = lip_velocity(forward, dy*c-dx*s, yaw_delta, cfg.front, side)
                    if normal <= 0:
                        previous_depth = u
                    width -= cfg.edge_reserve
                if (
                    0 < forward < 0.8
                    and u <= cfg.front < previous_depth
                    and abs(side) < width
                ):
                    p *= 0.12
            if any(math.hypot(x - r.x, y - r.y) < 0.5 for r in robots):
                p *= math.exp(-max(0, now - t) * 2)
            if p < 0.05:
                del self.cells[key]
            else:
                self.cells[key] = p, now
        # A track contributes once per exposure. Spread its mass across
        # neighbors, and saturate occupancy rather than adding exact counts.
        for track in tracks[: cfg.max_tracks]:
            if (
                now - track.last_seen > cfg.max_age_s
                or track.last_seen
                <= self.last_observation.get(track.track_id, -math.inf)
            ):
                continue
            self.last_observation[track.track_id] = track.last_seen
            i, j = math.floor(track.x / step), math.floor(track.y / step)
            for di, dj, w in (
                (0, 0, 0.72),
                (1, 0, 0.07),
                (-1, 0, 0.07),
                (0, 1, 0.07),
                (0, -1, 0.07),
            ):
                key = i + di, j + dj
                old = self.cells.get(key, (0, now))[0]
                evidence = min(1.0, max(0.0, track.confidence)) * w
                self.cells[key] = max(old, evidence), now
        self.last_observation = {
            k: t for k, t in self.last_observation.items() if now - t < cfg.max_age_s
        }
        if len(self.cells) > 256:
            self.cells = dict(
                sorted(self.cells.items(), key=lambda item: -item[1][0])[:256]
            )

    def wall_exit(self, nav, pose, tracks, now):
        from .collection import wall_pose
        from .planning_navigator import Candidate

        cfg = self.cfg
        field = nav.geometry
        self.wall_attempts = {k: t for k, t in self.wall_attempts.items() if t > now}
        for track in tracks[: cfg.max_tracks]:
            if cfg.coverage and not 0 <= now - track.last_seen <= cfg.max_age_s:
                continue
            if field.contains(track.x, track.y, nav.cfg.wall_margin_m):
                continue
            key = (round(track.x * 2), round(track.y * 2))
            if key in self.wall_attempts:
                continue
            point = wall_pose(cfg, pose, track, field.length_m, field.width_m)
            if not point:
                continue
            x, y, h = point
            d = math.hypot(x - pose.x, y - pose.y)
            if d < 0.15 or d > cfg.wall_speed * cfg.horizon_s:
                continue
            dx, dy = (x - pose.x) / d, (y - pose.y) / d
            turn = abs(math.remainder(h - pose.theta, math.tau))
            # Contact must occur on a forward-moving pass with enough lip
            # normal speed and room for a full exit after contact.
            if dx * math.cos(h) + dy * math.sin(h) < 0.55 or turn > 1.1:
                continue
            end = x + dx * cfg.coast_m, y + dy * cfg.coast_m
            if not nav._wall_leg((pose.x, pose.y), end, []):
                continue
            duration = (d + cfg.coast_m) / cfg.wall_speed
            if duration > cfg.horizon_s:
                continue
            if cfg.coverage and any(
                t > now and math.dist(end, pt) < cfg.opening / 2
                for pt, t in self.failed
            ):
                continue
            self.wall_attempts[key] = now + 2 * cfg.horizon_s
            self.serial += 1
            sweep = dict(
                strategy="moving wall pass",
                created=now,
                start=[pose.x, pose.y],
                end=end,
                heading=h,
                hits=[[track.track_id, track.x, track.y]],
                wall=True,
                expected=track.confidence,
                duration=duration,
                width=cfg.opening,
                front=cfg.front,
                speed=cfg.wall_speed,
                next=None,
            )
            return Candidate(
                f"wall:{self.serial}",
                "fuel_pocket",
                *end,
                count=1,
                final_heading=h,
                sweep=sweep,
                distance_m=d + cfg.coast_m,
                desirability=track.confidence / duration,
                track_ids=[track.track_id],
            )
        return None

    def propose(self, nav, pose, tracks, robots, now, velocity):
        from .planning_navigator import Candidate

        cfg = self.cfg
        started = time.perf_counter()
        self.update(pose, tracks, robots, now)
        old = nav.active.target if nav.active and nav.active.target.sweep else None
        points = [
            ((i + 0.5) * cfg.density_cell_m, (j + 0.5) * cfg.density_cell_m, p)
            for (i, j), (p, _) in self.cells.items()
        ]
        self.trace = dict(transition="select", areas=[], exposed=[], density=points)
        hold = None
        if old:
            remaining = math.hypot(old.x - pose.x, old.y - pose.y)
            ahead = (old.x - pose.x) * math.cos(old.final_heading) + (
                old.y - pose.y
            ) * math.sin(old.final_heading)
            release = 0.4 if cfg.continuity else 0.65
            if cfg.coverage and (old.sweep["wall"] or cfg.swerve):
                # Swerve yaw faces the wall, independently of translation.
                # Use signed progress along the checked leg, preserving an
                # exit beyond the lip crossing even if the track disappears.
                sx, sy = old.sweep["start"]
                dx, dy = old.x - sx, old.y - sy
                ahead = ((old.x - pose.x) * dx + (old.y - pose.y) * dy) / max(
                    math.hypot(dx, dy), 1e-6
                )
                if old.sweep["wall"]:
                    release = min(cfg.coast_m / 2, 0.3)
            if ahead > release and now - old.sweep["created"] < cfg.horizon_s + 1:
                hold = replace(
                    old,
                    distance_m=remaining,
                    planned=False,
                    selected=False,
                    feasible=None,
                    rejected="",
                    score=None,
                )
        if not points:
            return [hold] if hold else []
        if cfg.coverage:
            from .coverage_planner import propose

            return propose(
                self, nav, pose, tracks, now, velocity, points, hold, started
            )
        x, y, p = np.asarray(points).T
        dx, dy = x - pose.x, y - pose.y
        vx, vy = (velocity or (0.0, 0.0))[:2]
        speed = math.hypot(vx, vy)
        base = math.atan2(vy, vx) if speed > 0.5 else pose.theta
        # Reuse the prior direction and sample a bounded fan, including
        # diagonal passes. One center of mass bearing covers off-axis piles.
        angles = [old.final_heading] if old else []
        angles.extend([base, pose.theta, math.atan2(float(dy @ p), float(dx @ p))])
        angles.extend(
            base + a
            for a in (0.15, -0.15, 0.32, -0.32, 0.58, -0.58, 0.95, -0.95, 1.5, -1.5)
        )
        options = []
        for angle in angles[: cfg.max_rays]:
            if (time.perf_counter() - started) * 1000 > cfg.budget_ms:
                self.trace["budget_hit"] = True
                break
            c, s = math.cos(angle), math.sin(angle)
            turn = abs(math.remainder(angle - pose.theta, math.tau))
            along = vx * c + vy * s
            u, v = dx * c + dy * s, dy * c - dx * s
            reach = min(cfg.max_span + 1.5, cfg.cruise * cfg.horizon_s)
            # Evaluate each cell once against the translating front lip.
            mask = (
                (u >= cfg.front)
                & (u <= reach)
                & (np.abs(v) <= cfg.opening / 2 - cfg.edge_reserve)
            )
            if not mask.any():
                continue
            mass = float(p[mask].sum())
            if mass < 0.45 or (mass < 1.25 and (turn > 0.45 or along < -0.15)):
                continue
            pace = min(
                nav.cfg.max_speed_mps, cfg.dense_speed if mass > 4 else cfg.cruise
            )
            last = float(u[mask].max())
            length = max(1.6, last + cfg.coast_m)
            end = pose.x + c * length, pose.y + s * length
            margin = nav.planner.required_clearance + nav.cfg.wall_margin_extra_m
            if not nav.geometry.contains(*end, margin):
                continue
            duration = (
                length / pace
                + max(0, pace - along) / (2 * nav.cfg.max_accel_mps2)
                + turn / nav.cfg.max_omega_radps
            )
            if duration > cfg.horizon_s:
                continue
            # Bound local service by intake throughput in half-meter bins.
            bins = np.bincount((u[mask] * 2).astype(int), weights=p[mask])
            value = float(np.minimum(bins, cfg.throughput * 0.5 / pace).sum())
            next_mask = (u > last) & (u < length + 1.8) & (np.abs(v) < 1.2) & ~mask
            future = float(p[next_mask].sum())
            score = (
                (value + 0.18 * min(4.0, future)) / duration
                - 0.38 * turn
                - 0.45 * max(0, -along)
            )
            if score <= 0:
                continue
            if not nav._wall_leg((pose.x, pose.y), end, []):
                continue
            self.serial += 1
            hits = [
                [t.track_id, t.x, t.y]
                for t in tracks
                if cfg.front <= (t.x - pose.x) * c + (t.y - pose.y) * s <= length
                and abs((t.y - pose.y) * c - (t.x - pose.x) * s) < cfg.opening / 2
            ]
            sweep = dict(
                strategy="dense pass" if mass > 4 else "continuous pass",
                created=now,
                start=[pose.x, pose.y],
                end=end,
                heading=angle,
                hits=hits,
                wall=False,
                expected=value,
                duration=duration,
                width=cfg.opening,
                front=cfg.front,
                speed=pace,
                region=dict(
                    center=[
                        float(x[mask] @ p[mask] / mass),
                        float(y[mask] @ p[mask] / mass),
                    ],
                    axis=angle,
                    length=last - float(u[mask].min()),
                    width=cfg.opening,
                    count=len(hits),
                ),
                next=[
                    float(x[next_mask] @ p[next_mask] / future),
                    float(y[next_mask] @ p[next_mask] / future),
                ]
                if future
                else None,
            )
            options.append(
                Candidate(
                    f"lane:{self.serial}",
                    "fuel_pocket",
                    *end,
                    count=len(hits),
                    track_ids=[h[0] for h in hits],
                    final_heading=angle,
                    sweep=sweep,
                    desirability=score,
                    distance_m=length,
                    tolerance_m=0.14,
                )
            )
        options.sort(key=lambda a: -a.desirability)
        self.trace["areas"] = [a.sweep for a in options[:3]]
        self.trace["evaluation_ms"] = (time.perf_counter() - started) * 1000
        if hold:
            if (
                not options
                or hold.distance_m > 1.5
                or options[0].desirability < hold.desirability * 1.25
            ):
                self.trace["transition"] = "continue"
                return [hold]
        if not options:
            wall = self.wall_exit(nav, pose, tracks, now)
            if wall:
                return [wall]
        return options[:4]
