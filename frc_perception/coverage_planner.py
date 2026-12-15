"""Small beam of rolling, forward intake passes. No simulated state is used."""

import math
import time


from .swerve import compatible, intake_rays, intersects, safe_speed
import numpy as np


def elapsed_s(length, pace, approach, accel):
    """Time over a segment with a signed initial speed and bounded acceleration."""
    initial = min(approach, pace)
    ramp = (pace - initial) / accel
    if length < (initial + pace) * ramp / 2:
        return (math.sqrt(initial**2 + 2 * accel * length) - initial) / accel
    return length / pace + (pace - initial) ** 2 / (2 * pace * accel)


def acknowledge(sample, published, now):
    """Reject mismatched or expired feedback even across bridge reconnects."""
    if not isinstance(sample, (list, tuple)) or len(sample) != 10:
        return None
    if not all(type(x) in (float, int) and math.isfinite(x) for x in sample):
        return None
    beat, state, starts, retries, x, y, heading, distance, speed, limit = sample
    previous = published.get(beat)
    if not previous or state not in range(5) or not 0 <= now - previous[0] < 0.2:
        return None
    goal, key = previous[1:]
    if math.hypot(goal.x - x, goal.y - y) > 0.010001 or abs(
        math.remainder(goal.theta - heading, math.tau)
    ) > math.radians(1.001):
        return None
    return dict(
        heartbeat=beat,
        state=("released", "active", "arrived", "short", "exhausted")[int(state)],
        starts=starts,
        retries=retries,
        distance_m=distance,
        speed_mps=speed,
        limit_mps=limit,
        key=key,
    )


def bearings(x, y, p, heading, speed, previous, limit):
    """Refine the most productive directions, with symmetric fan coverage."""
    angles = np.arctan2(y, x)
    # Rank occupied sectors rather than sampling only the current heading.
    sectors = np.rint(angles * 12 / math.pi).astype(int) % 24
    weights = np.bincount(sectors, weights=p, minlength=24)
    support = weights + 0.6 * (np.roll(weights, 1) + np.roll(weights, -1))
    order = np.argsort(-support)
    result = []
    for i in order[:6]:
        if not support[i]:
            break
        mask = (sectors - i + 1) % 24 <= 2
        w = p[mask]
        result.append(math.atan2(float(y[mask] @ w), float(x[mask] @ w)))
    if previous is not None:
        result.insert(0, previous)
    result.extend([heading, speed])
    if result:
        best = result[int(previous is not None and len(result) > 1)]
        result.extend([best + 0.09, best - 0.09, best + 0.19, best - 0.19])
    return np.array(list(dict.fromkeys(round(a, 4) for a in result))[:limit])


def evaluate(
    nav, origin, heading, velocity, xy, mass, previous, time_left, count, first
):
    cfg = nav.cfg.collection
    dx, dy = xy[0] - origin[0], xy[1] - origin[1]
    vx, vy = velocity
    base = math.atan2(vy, vx) if math.hypot(vx, vy) > 0.45 else heading
    angles = bearings(dx, dy, mass, heading, base, previous, cfg.max_rays)
    c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
    u, v = c * dx + s * dy, c * dy - s * dx
    approach = c * vx + s * vy
    # Model drift during the response interval. A forward opening only
    # sweeps cells in front of the lip. Near-edge contacts are less reliable.
    lag = cfg.alignment_lag_s if first else 0.0
    residual = v - lag * (c * vy - s * vx)
    yaws = angles
    if cfg.swerve:
        angles, yaws, c, s, u, residual = intake_rays(
            cfg, angles, heading, dx, dy, vx, vy, lag)
        approach = c*vx + s*vy
    half = cfg.opening / 2 - cfg.edge_reserve
    confidence = np.clip(
        (half + cfg.piece_radius - np.abs(residual)) / (2 * cfg.piece_radius), 0.0, 1.0
    )
    confidence *= np.clip(1 - 0.25 * (residual / half) ** 2, 0.0, 1.0)
    reach = cfg.max_span + 1.5
    eligible = (u >= cfg.front) & (u <= reach) & (confidence > 0)
    scores = confidence * mass * eligible
    result = []
    for i, h in enumerate(yaws):
        good = eligible[i] & (mass > 0.04)
        if not good.any():
            continue
        turn = abs(math.remainder(float(h) - heading, math.tau))
        forward = float(approach[i, 0])
        distances = u[i]
        # Consider ending before a distant outlier as well as after it.
        last = float(distances[good].max())
        main = good & (scores[i] > 0.13)
        if main.any():
            last = float(distances[main].max())
        length = max(1.4, last + cfg.coast_m)
        # A* requires both the actual endpoint and its containing cell
        # to clear the inflated wall. Shorten only the free coast after
        # the contact, never a clearance radius or the productive strip.
        planner = nav.planner
        for trim in (0.0, cfg.coast_m / 3, 2 * cfg.coast_m / 3, cfg.coast_m):
            span = length - trim
            end = origin[0] + float(c[i, 0]) * span, origin[1] + float(s[i, 0]) * span
            if (
                nav.geometry.contains(
                    *end, planner.required_clearance + planner.wall_extra
                )
                and planner.static_clearance[planner.cell_of(*end)]
                >= planner.required_clearance
            ):
                length = span
                break
        else:
            continue
        contact = good & (distances <= length + cfg.front)
        raw = float(scores[i, contact].sum())
        if raw < 0.38:
            continue
        pace = min(nav.cfg.max_speed_mps, cfg.dense_speed if raw > 4 else cfg.cruise)
        if cfg.swerve:
            peak = min(nav.cfg.max_omega_radps, math.sqrt(turn*cfg.yaw_accel))
            pace = safe_speed(cfg, pace, peak)
            if pace <= 0:
                continue
        # Sliding service window avoids giving extra credit for splitting
        # a row of fuel exactly across a fixed half-metre bin boundary.
        service = cfg.throughput / pace
        order = np.argsort(distances[contact])
        stations = distances[contact][order]
        demand = scores[i, contact][order]
        cumulative = np.r_[0.0, np.cumsum(demand)]
        left = np.searchsorted(stations, stations - 0.25)
        right = np.searchsorted(stations, stations + 0.25, side="right")
        local = cumulative[right] - cumulative[left]
        reward = float(
            demand @ np.minimum(1.0, 0.5 * service / np.maximum(local, 1e-9))
        )
        offset = float(residual[i, contact] @ mass[contact] / mass[contact].sum())
        reward *= math.exp(-0.5 * (offset / (half * 0.5)) ** 2)
        # Travel and yaw overlap on a swerve. Include turning and reversal
        # time before the intake can usefully face the new direction.
        travel = elapsed_s(length, pace, forward, nav.cfg.max_accel_mps2)
        travel = (
            max(travel, turn / nav.cfg.max_omega_radps)
            + 0.25 * turn / nav.cfg.max_omega_radps
        )
        if cfg.swerve:
            # Acceleration-limited triangular/trapezoidal yaw in parallel.
            yaw_time = peak/cfg.yaw_accel + turn/max(peak, 1e-9)
            travel = max(travel, yaw_time)
        if travel > time_left:
            continue
        # Compare a weak detour with incidental collection while exploring.
        detour = length * (1 - math.cos(turn)) + max(0, length - 2.0)
        if raw < 1.2 and detour / pace > reward:
            continue
        result.append(
            dict(
                start=origin,
                end=end,
                heading=float(h),
                travel_heading=float(angles[i]),
                duration=travel,
                expected=reward,
                speed=pace,
                length=length,
                mask=contact,
                rate=reward / travel,
            )
        )
    result.sort(key=lambda r: -r["rate"])
    return result[:count]


def propose(policy, nav, pose, tracks, now, velocity, points, hold, started):
    from .planning_navigator import Candidate

    cfg = policy.cfg
    origin = (pose.x, pose.y)
    xy = np.asarray(points).T[:2]
    mass = np.asarray(points).T[2]
    previous = hold.final_heading if hold else None
    if cfg.refine and hold:
        previous = hold.sweep.get("travel_heading", previous)
    beam = evaluate(
        nav,
        origin,
        pose.theta,
        velocity or (0.0, 0.0),
        xy,
        mass,
        previous,
        cfg.sequence_s,
        cfg.beam_width + 2,
        True,
    )
    options = []
    rejected = []
    policy.failed = [(pt, t) for pt, t in policy.failed if now < t]
    for leg in beam:
        end = leg["end"]
        if any(math.dist(end, pt) < cfg.opening / 2 for pt, t in policy.failed):
            rejected.append([end, "recent short finish"])
            continue
        if not nav._wall_leg(origin, end, []):
            rejected.append([end, "clearance"])
            continue
        leg["duration"] += (
            nav.planner.segment_cost(origin, end) - leg["length"]
        ) / leg["speed"]
        if leg["duration"] > cfg.sequence_s:
            continue
        sequence = [leg]
        remaining = mass.copy()
        remaining[leg["mask"]] = 0.0
        total, duration = leg["expected"], leg["duration"]
        while (
            len(sequence) < 3
            and cfg.sequence_s - duration > 0.55
            and remaining.max() > 0.05
        ):
            if time.perf_counter() - started > cfg.budget_ms * 0.001:
                policy.trace["budget_hit"] = True
                break
            tail = sequence[-1]
            h = tail["heading"]
            direction = tail["travel_heading"]
            speed = tail["speed"]
            futures = evaluate(
                nav,
                tail["end"],
                h,
                (speed * math.cos(direction), speed * math.sin(direction)),
                xy,
                remaining,
                None,
                cfg.sequence_s - duration,
                2,
                False,
            )
            best = None
            for trial in futures:
                if not nav._wall_leg(tail["end"], trial["end"], []):
                    continue
                trial["duration"] += (
                    nav.planner.segment_cost(tail["end"], trial["end"])
                    - trial["length"]
                ) / trial["speed"]
                if duration + trial["duration"] <= cfg.sequence_s:
                    best = trial
                    break
            if not best:
                break
            sequence.append(best)
            remaining[best["mask"]] = 0.0
            total += best["expected"]
            duration += best["duration"]
        # Allow stopping the projection early instead of diluting a useful
        # leg with a marginal continuation. Terminal dry time has a cost.
        value = max(total / duration, leg["expected"] / (leg["duration"] + 0.45))
        h = leg["heading"]
        c, s = math.cos(h), math.sin(h)
        hits = [
            [t.track_id, t.x, t.y]
            for t in tracks
            if intersects(t, pose, leg, cfg)
        ]
        center = np.average(
            xy[:, leg["mask"]], axis=1, weights=mass[leg["mask"]]
        ).tolist()
        future = [
            {k: v for k, v in item.items() if k != "mask"} for item in sequence[1:]
        ]
        sweep = dict(
            strategy="dense corridor" if leg["expected"] > 2 else "collection corridor",
            created=now,
            start=origin,
            end=end,
            heading=h,
            travel_heading=leg["travel_heading"],
            hits=hits,
            wall=False,
            expected=leg["expected"],
            duration=leg["duration"],
            width=cfg.opening,
            front=cfg.front,
            speed=leg["speed"],
            future=future,
            next=future[0]["end"] if future else None,
            sequence_yield=total,
            sequence_s=duration,
            region=dict(
                center=center,
                axis=leg["travel_heading"],
                length=leg["length"],
                width=cfg.opening,
                count=len(hits),
            ),
        )
        policy.serial += 1
        options.append(
            Candidate(
                f"coverage:{policy.serial}",
                "fuel_pocket",
                *end,
                count=len(hits),
                track_ids=[t[0] for t in hits],
                final_heading=h,
                sweep=sweep,
                desirability=value,
                distance_m=leg["length"],
                tolerance_m=0.14,
            )
        )
        if len(options) >= cfg.beam_width:
            break
    options.sort(key=lambda candidate: -candidate.desirability)
    policy.trace.update(
        areas=[o.sweep for o in options],
        rejections=rejected,
        evaluation_ms=(time.perf_counter() - started) * 1000.0,
    )
    if hold and not any(
        math.dist((hold.x, hold.y), pt) < cfg.opening / 2 for pt, t in policy.failed
    ):
        # Keep a productive commitment unless its support has moved elsewhere.
        if not options or (cfg.refine and compatible(hold, options[0], cfg)) or (
            (hold.distance_m > 1.0 or cfg.continuity)
            and options[0].desirability < 1.30 * hold.desirability
        ):
            policy.trace["transition"] = "continue"
            return [hold]
    if not options:
        wall = policy.wall_exit(nav, pose, tracks, now)
        if wall:
            return [wall]
    return options
