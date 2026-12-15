"""Robot +x forward, +y left. All angles counterclockwise, SI units."""
import math
import numpy as np


def lip_velocity(vx, vy, omega, front, side):
    return vx - omega * side, vy + omega * front


def module_peak(cfg, vx, vy, omega):
    # All four sign combinations exist on the symmetric rectangle.
    return math.hypot(abs(vx) + abs(omega)*cfg.module_y,
                      abs(vy) + abs(omega)*cfg.module_x)


def safe_speed(cfg, speed, omega):
    # Conservative for every intermediate yaw during rotation.
    return min(speed, max(0., cfg.module_limit - abs(omega)*math.hypot(cfg.module_x, cfg.module_y)))


def intake_rays(cfg, angles, heading, dx, dy, vx, vy, lag):
    """Intersect each cell with a translating lip, including lateral drift.

    The ordinary rays align with travel. Additional rays hold current yaw.
    Sideways relocation earns no contact credit without inward motion.
    """
    delta = np.arctan2(np.sin(angles-heading), np.cos(angles-heading))
    lateral = angles[(abs(delta) > .035) & (np.cos(delta) >= cfg.min_inward)]
    if cfg.refine and lateral.size:
        # Aiming from the center biases a diagonal entry. Add bearings
        # from the actual lip to the supported strip, still bounded.
        lip_x = dx - cfg.front*math.cos(heading)
        lip_y = dy - cfg.front*math.sin(heading)
        rays = []
        for angle in lateral[:3]:
            c, s = math.cos(angle), math.sin(angle)
            good = (dx*c+dy*s > cfg.front) & (np.abs(dy*c-dx*s) < cfg.opening/2)
            if good.any():
                a = math.atan2(lip_y[good].sum(), lip_x[good].sum())
                if math.cos(a-heading) >= cfg.min_inward:
                    rays.append(a)
        lateral = np.r_[rays, lateral]
    path = np.r_[angles, lateral[:cfg.extra_rays]]
    yaw = np.r_[angles, np.full(min(cfg.extra_rays, len(lateral)), heading)]
    c, s = np.cos(path)[:, None], np.sin(path)[:, None]
    u, v = c*dx+s*dy, c*dy-s*dx
    v -= lag*(c*vy-s*vx)
    a = (path-yaw)[:, None]
    # At lip crossing, body x=front. Solve for travel and body y.
    residual = (v + np.sin(a)*cfg.front)/np.cos(a)
    station = u - np.tan(a)*(v + np.tan(a/2)*cfg.front)
    return path, yaw, c, s, station, residual


def intersects(track, pose, leg, cfg):
    h = leg['heading']
    c, s = math.cos(h), math.sin(h)
    x, y = track.x-pose.x, track.y-pose.y
    angle = leg.get('travel_heading', h)-h
    if math.cos(angle) <= 0:
        return False
    travel = (x*c+y*s-cfg.front)/math.cos(angle)
    lateral = y*c-x*s-travel*math.sin(angle)
    return 0 <= travel <= leg['length'] and abs(lateral) < cfg.opening/2-cfg.edge_reserve


def traffic_options(nav, pose, goals, robots, now):
    """Propose an intermediate lateral leg before the forward gap closes.

    Only proposals. Every leg still goes through selection, crossing, stopping
    feasibility, the guard for unseen traffic and local Java validation.
    """
    from .planning_navigator import Candidate
    if not goals or not robots:
        return goals
    cfg = nav.cfg
    origin = pose.x, pose.y
    best = max(goals, key=lambda g: g.desirability)
    length = math.hypot(best.x-pose.x, best.y-pose.y)
    if length < .8:
        return goals
    ux, uy = (best.x-pose.x)/length, (best.y-pose.y)/length
    clearance = cfg.own_robot_radius_m + cfg.opponent_radius_m + cfg.safety_margin_m
    def blocked(track):
        if now-track.last_seen > .35:
            return False
        x, y = track.x-pose.x, track.y-pose.y
        along = x*ux + y*uy
        if not 0 < along < min(length+clearance, 3.5):
            return False
        vx, vy = (track.vx, track.vy) if track.velocity_valid else (0.,0.)
        return any(math.hypot(x+vx*t-ux*d, y+vy*t-uy*d) < clearance
                   for t in (.2,.4,.6,.8,1.)
                   for d in [min(length, .5*cfg.max_accel_mps2*t*t)])
    if not any(blocked(t) for t in robots):
        return goals
    occupied = nav.obstacles(robots, now, own=origin)
    prior = nav.active.target if nav.active else None
    if prior and prior.key.startswith("bypass:") and math.dist(origin,(prior.x,prior.y)) > .35:
        if nav._wall_leg(origin, (prior.x,prior.y), occupied):
            from dataclasses import replace
            return [replace(prior, planned=False, selected=False, feasible=None, rejected="", score=None)]
    alternatives = []
    for side in (-1, 1):
        for advance in (.45, 0.):
            x = pose.x + advance*ux - side*uy*1.45
            y = pose.y + advance*uy + side*ux*1.45
            if not nav._wall_leg(origin, (x,y), occupied):
                continue
            # Face the productive region during the translation.
            c = Candidate(f"bypass:{side}:{x:.2f}:{y:.2f}", "search_point", x, y,
                          final_heading=math.atan2(best.y-y,best.x-x),
                          tolerance_m=cfg.arrive_tolerance_m)
            c.distance_m = math.dist(origin, (x,y))
            c.desirability = best.desirability + 1/(c.distance_m+math.hypot(x-best.x,y-best.y))
            alternatives.append(c)
            break
    return alternatives or goals


def observe_regions(nav, cam, pose, stamp):
    """Positive evidence of looking, never evidence of collection."""
    h = pose.theta
    x = pose.x + cam.mount_x_m*math.cos(h) - cam.mount_y_m*math.sin(h)
    y = pose.y + cam.mount_x_m*math.sin(h) + cam.mount_y_m*math.cos(h)
    yaw = h + math.radians(cam.yaw_deg)
    _, fy, _, cy = cam.effective_intrinsics()
    low = math.radians(cam.pitch_deg) - math.atan(cy/fy)
    high = math.radians(cam.pitch_deg) + math.atan((cam.height-cy)/fy)
    for i, (u,v) in enumerate(nav.cfg.collection.search_regions):
        d = math.hypot(u-x,v-y)
        if not .1 < d <= nav.cfg.viewpoint_range_m:
            continue
        if not low < math.atan2(cam.mount_z_m,d) < high:
            continue
        if abs(math.remainder(math.atan2(v-y,u-x)-yaw, math.tau)) >= math.radians(cam.horizontal_fov_deg/2):
            continue
        if not nav.line_of_sight_blocked(x,y,u,v):
            nav.search_seen[i] = max(stamp,nav.search_seen.get(i,-math.inf))


def compatible(hold, new, cfg):
    """Ignore sub-opening adjustments only when the same contacts still fit."""
    if not hold.track_ids or not set(new.track_ids).issubset(hold.track_ids):
        return False
    delta = math.remainder(hold.final_heading-new.final_heading, math.tau)
    drift = math.hypot(new.x-hold.x, new.y-hold.y) + cfg.front*abs(delta)
    return drift < cfg.opening/4 and abs(delta) < .1
