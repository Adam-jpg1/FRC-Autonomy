"""Keep moving: a stopped rover with open space must reposition, not wait.

The parked-blocker situation from the live bench (`parked`): our rover starts
with a parked robot 1.3 m ahead, inside its safety margin, and every route is
rejected.  A competitive driver backs out and goes somewhere useful; holding
still for the whole trial is the behaviour being replaced.  Synthetic tracks
and a kinematic integrator: decision logic only, not a camera or robot test.
"""
from __future__ import annotations

import math

from frc_perception.config import load_config
from frc_perception.field_geometry import parse_field_geometry
from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.types import LocalizationSource, ObjectRole, Pose2d, PoseEstimate, Track


def nav(keep=True):
    cfg = load_config("rover_mono").navigation
    cfg.drive_profile = "holonomic"
    cfg.opponent_radius_m = 0.7
    cfg.own_robot_radius_m = 0.6
    cfg.keep_moving = keep
    # The live bench configuration: coverage collection with its neutral-zone
    # search points (CollectionConfig.search_regions).
    cfg.collection.enabled = True
    cfg.collection.coverage = True
    geometry = parse_field_geometry({"schema": "frc-field-geometry/1", "id": "t", "verified": True,
                                     "field": {"length_m": 16.5, "width_m": 8.0}, "obstacles": []})
    n = PlanningNavigator(cfg, geometry)
    n.drive_profile = "holonomic"
    n.set_cameras([(0.3, 0.0, 0.0, math.radians(70.0))], 6.0, 0.5)
    return n, cfg


def est(x, y, th, t):
    return PoseEstimate(Pose2d(x, y, th), True, LocalizationSource.ODOMETRY_ONLY, t,
                        odometry_fresh=True, quality=0.5)


def robot(tid, x, y, t, vx=0.0, vy=0.0):
    return Track(tid, "robot", ObjectRole.UNKNOWN, x=x, y=y, vx=vx, vy=vy, last_seen=t,
                 velocity_valid=True, kind="robot", confidence=0.9, hit_count=30, velocity_sigma=0.02)


def fuel(tid, x, y, t):
    return Track(tid, "fuel", ObjectRole.GAME_PIECE, x=x, y=y, last_seen=t, kind="fuel",
                 confidence=0.9, hit_count=30)


def run(n, x, y, th, tracks_fn, seconds=3.0, dt=0.05):
    log = []
    t = 0.0
    while t < seconds:
        tracks = tracks_fn(t)
        robots = [k for k in tracks if k.kind == "robot"]
        fuels = [k for k in tracks if k.kind == "fuel"]
        m = n.plan(est(x, y, th, t), fuels, robots, t)
        if m.field_relative:
            vx, vy = m.vx_mps, m.vy_mps
        else:
            vx = math.cos(th) * m.vx_mps - math.sin(th) * m.vy_mps
            vy = math.sin(th) * m.vx_mps + math.cos(th) * m.vy_mps
        if m.hard_stop or m.translation_inhibited:
            vx = vy = 0.0
        log.append((t, x, y, th, math.hypot(vx, vy), m.stop_reason, m.reason))
        x, y, th = x + vx * dt, y + vy * dt, th + (0.0 if m.hard_stop else m.omega_radps) * dt
        t += dt
    return log


PARKED = (7.3, 3.8)


def parked_world(t):
    return [robot(1, *PARKED, t), fuel(10, 7.9, 3.8, t)]


def edge(x, y):
    return math.hypot(x - PARKED[0], y - PARKED[1]) - 0.6 - 0.7


def test_parked_blocker_baseline_holds_still():
    # Documents the replaced behaviour: with keep_moving off the rover waits.
    n, _ = nav(keep=False)
    log = run(n, 6.0, 3.8, 0.0, parked_world, seconds=1.5)
    assert max(r[4] for r in log) < 0.05
    assert any(r[5] == "no_route" for r in log)


def test_parked_blocker_rover_backs_out_and_keeps_working():
    n, cfg = nav(keep=True)
    log = run(n, 6.0, 3.8, 0.0, parked_world, seconds=3.0)
    start_edge = edge(6.0, 3.8)
    # never closer to the parked robot than where it started
    assert min(edge(r[1], r[2]) for r in log) >= start_edge - 0.02
    # moving almost the whole time: stationary for at most 0.3 s in total
    still = sum(0.05 for r in log if r[4] < 0.05)
    assert still <= 0.3, [(round(r[0], 2), r[5], r[6][:60]) for r in log if r[4] < 0.05][:6]
    # it got somewhere: clear of the margin and at least 0.8 m from the start
    t, x, y = log[-1][:3]
    assert math.hypot(x - 6.0, y - 3.8) >= 0.8
    assert edge(x, y) > cfg.safety_margin_m
    # and the record says why it moved
    assert any(r[5] == "repositioning" for r in log)


def test_repositioning_never_moves_toward_the_blocker():
    n, _ = nav(keep=True)
    n.plan(est(6.0, 3.8, 0.0, 0.0), [fuel(10, 7.9, 3.8, 0.0)], [robot(1, *PARKED, 0.0)], 0.0)
    rec = n.last_decision.get("keep_moving")
    assert rec is not None and rec["chosen"] is not None, rec
    for o in rec["options"]:
        if o["feasible"]:
            ux, uy = math.cos(math.radians(o["deg"])), math.sin(math.radians(o["deg"]))
            assert ux * 1.0 + uy * 0.0 <= 0.05 or o["end_edge_m"] >= edge(6.0, 3.8), o


def test_safety_stops_are_never_overridden():
    n, _ = nav(keep=True)
    bad = PoseEstimate(Pose2d(6.0, 3.8, 0.0), False, LocalizationSource.ODOMETRY_ONLY, 0.0,
                       odometry_fresh=True, quality=0.0)
    m = n.plan(bad, [fuel(10, 7.9, 3.8, 0.0)], [robot(1, *PARKED, 0.0)], 0.0)
    assert m.hard_stop or m.translation_inhibited
    assert math.hypot(m.vx_mps, m.vy_mps) == 0.0


def test_boxed_in_holds_with_reason():
    # Robots touching on every side: no move keeps clearance, so it holds and says so.
    n, _ = nav(keep=True)
    ring = [robot(i + 1, 6.0 + 1.35 * math.cos(a), 3.8 + 1.35 * math.sin(a), 0.0)
            for i, a in enumerate([k * math.pi / 3 for k in range(6)])]
    m = n.plan(est(6.0, 3.8, 0.0, 0.0), [fuel(10, 9.0, 3.8, 0.0)], ring, 0.0)
    assert math.hypot(m.vx_mps, m.vy_mps) < 0.05
    rec = n.last_decision.get("keep_moving")
    assert rec is not None and rec["chosen"] is None and "no safe move" in rec["why"]


def test_repositioning_stays_out_of_a_crossing_robots_path():
    # Parked blocker ahead plus a robot crossing behind us, left to right:
    # backing straight out would meet it, so the chosen move must keep the
    # hold-guard margin from its predicted path.
    n, cfg = nav(keep=True)

    def world(t):
        return [robot(1, *PARKED, t), fuel(10, 7.9, 3.8, t),
                robot(2, 4.6, 6.0 - 1.5 * t, t, vy=-1.5)]
    log = run(n, 6.0, 3.8, 0.0, world, seconds=2.0)
    for t, x, y, *_ in log:
        cx, cy = 4.6, 6.0 - 1.5 * t
        assert math.hypot(x - cx, y - cy) - 0.6 - 0.7 >= 0.0, (t, x, y)
    assert sum(0.05 for r in log if r[4] < 0.05) <= 0.5


def test_repositioning_respects_the_team_navgrid():
    # Live parked seed 10: the team navgrid blocks a buffer around the hub
    # up to x = 6.0 m; the rover starts at its edge.  An escape into the
    # buffer was refused by the goal publisher, so nothing reached Java.
    from frc_perception.navgrid import NavGrid
    n, cfg = nav(keep=True)
    cols, rows = 56, 27
    grid = [[(c * 0.3 < 5.99 and 2.6 < r * 0.3 < 5.2) for c in range(cols)] for r in range(rows)]
    n.planner.geometry.navgrid = NavGrid.from_dict(
        {"field_size": {"x": 16.8, "y": 8.1}, "nodeSizeMeters": 0.3, "grid": grid})
    nb = n.planner.geometry.navgrid
    log = run(n, 6.05, 3.8, 0.0, parked_world, seconds=2.0)
    for t, x, y, *_ in log:
        assert not bool(nb.blocked_at(x, y)), (t, x, y)
    assert any(r[5] == "repositioning" for r in log)
    assert sum(0.05 for r in log if r[4] < 0.05) <= 0.3


def test_crossing_hold_becomes_a_clear_move_instead_of_waiting():
    # A robot crosses our route at 1.2 m/s.  The crossing check brakes to a
    # hold; with keep-moving the rover keeps progressing while staying clear
    # of the crossing robot's predicted path.
    def world(t):
        return [fuel(10, 9.0, 3.8, t), fuel(11, 9.2, 3.9, t), robot(2, 7.2, 1.6 + 1.2 * t, t, vy=1.2)]

    def clear(log):
        return min(math.hypot(r[1] - 7.2, r[2] - (1.6 + 1.2 * r[0])) - 1.3 for r in log)
    base = run(nav(keep=False)[0], 5.5, 3.8, 0.0, world, seconds=4.0)
    keep = run(nav(keep=True)[0], 5.5, 3.8, 0.0, world, seconds=4.0)
    assert any(r[5] == "crossing_hold" for r in base)
    assert sum(0.05 for r in base if r[4] < 0.05) >= 1.0          # the old behaviour waits
    assert sum(0.05 for r in keep if r[4] < 0.05) <= 0.2
    assert clear(keep) >= 0.25
    assert keep[-1][1] >= base[-1][1] - 0.05                      # no less progress


def test_making_room_escape_respects_the_team_navgrid():
    # Live parked seeds 5 and 10: the rover sat just inside the hub's navgrid
    # buffer (x = 5.96, blocked below 6.0).  From there a sideways escape is
    # "not deeper" in clearance but ends in a blocked cell, so the goal
    # publisher refused it and the rover stayed idle.
    from frc_perception.navgrid import NavGrid
    n, cfg = nav(keep=False)
    grid = [[(c * 0.3 < 5.99) for c in range(56)] for r in range(27)]
    nb = NavGrid.from_dict({"field_size": {"x": 16.8, "y": 8.1}, "nodeSizeMeters": 0.3, "grid": grid})
    n.planner.geometry.navgrid = nb
    m = n.plan(est(5.96, 3.8, 0.0, 0.0), [], [robot(1, 8.2, 3.8, 0.0, vx=-1.2)], 0.0)
    g = n.last_decision.get("hold_guard")
    assert g is not None
    for o in g["options"][1:]:
        if o["feasible"]:
            ang = math.radians(float(o["name"].split()[1]))
            assert not bool(nb.blocked_at(5.96 + math.cos(ang), 3.8 + math.sin(ang))), o


def test_route_into_unobserved_space_is_traded_for_observed_space():
    # The follower heads straight at fuel through space the camera has not
    # seen (capped to 0.3 m/s).  With the tactical layer the rover angles
    # through observed space at speed instead of crawling.
    n, cfg = nav(keep=True)
    n.direction_speed_cap = lambda d: 0.3 if abs(math.atan2(math.sin(d), math.cos(d))) < math.radians(20) else 3.0
    m = n.plan(est(3.0, 4.0, 0.0, 0.0), [fuel(10, 8.0, 4.0, 0.0)], [], 0.0)
    rec = n.last_decision.get("keep_moving")
    assert rec is not None and rec["was"] == "visibility_throttled", rec
    d = math.degrees(math.atan2(m.vy_mps, m.vx_mps))
    assert math.hypot(m.vx_mps, m.vy_mps) > 0.5 and abs(d) >= 20, (m.vx_mps, m.vy_mps, rec["why"])


def test_route_through_observed_space_is_left_alone():
    n, cfg = nav(keep=True)
    n.direction_speed_cap = lambda d: 3.0
    n.plan(est(3.0, 4.0, 0.0, 0.0), [fuel(10, 8.0, 4.0, 0.0)], [], 0.0)
    rec = n.last_decision.get("keep_moving")
    assert rec is None or rec.get("was") != "visibility_throttled"


def test_rover_inside_a_navgrid_buffer_slides_out_instead_of_freezing():
    # Live parked seeds 1, 4, 6, 8 (tactical): started 3 cm inside the hub
    # buffer (x < 6.0) with the parked robot 1.35 m ahead.  Every way out of
    # the buffer was toward the robot, so it held for the whole trial.
    from frc_perception.navgrid import NavGrid
    n, cfg = nav(keep=True)
    cols, rows = 56, 27
    grid = [[(c * 0.3 < 5.99 and 2.6 < r * 0.3 < 5.2) for c in range(cols)] for r in range(rows)]
    n.planner.geometry.navgrid = NavGrid.from_dict(
        {"field_size": {"x": 16.8, "y": 8.1}, "nodeSizeMeters": 0.3, "grid": grid})
    nb = n.planner.geometry.navgrid
    n.navgrid_slide = True
    start_depth = float(nb.signed_distance(5.97, 3.8))
    log = run(n, 5.97, 3.8, 0.0, parked_world, seconds=2.0)
    assert sum(0.05 for r in log if r[4] < 0.05) <= 0.3
    for t, x, y, *_ in log:
        assert float(nb.signed_distance(x, y)) >= start_depth - 0.02, (t, x, y)
        assert edge(x, y) >= edge(5.97, 3.8) - 0.02
