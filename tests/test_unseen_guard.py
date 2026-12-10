"""Unseen-robot guard (stress suite finding, three_futures:reverses, a5251f2).

A robot that was seen, then left the narrow camera's view, was kept as a
parked obstacle at its last position.  The rover curved past that spot at
0.8 m/s while the robot -- unseen -- drove 0.8 m back into the lane:
contact.  Stopping when it left view would have avoided it.

Required behaviour: while a recently-seen robot is out of view, the rover
does not drive into the area that robot could have reached since it was
last seen (reach grows at ``unseen_robot_speed_mps``, capped); it stops
translating and turns to look at the last known position, and resumes
once the robot is seen again or the memory window ends.
"""

import math

from frc_perception.config import load_config
from frc_perception.field_geometry import NamedPose, parse_field_geometry
from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.types import LocalizationSource, ObjectRole, Pose2d, PoseEstimate, Track


def nav(mode="timed"):
    cfg = load_config("rover_mono").navigation
    cfg.drive_profile = "differential"
    cfg.opponent_radius_m = 0.35
    cfg.crossing_mode = mode
    geometry = parse_field_geometry({"schema": "frc-field-geometry/1", "id": "open", "verified": True,
                                     "field": {"length_m": 10.0, "width_m": 5.0}})
    n = PlanningNavigator(cfg, geometry)
    n.set_goal(NamedPose("goal", 9.0, 2.2, None, 0.15))
    return n, cfg


def est(x, y, th, t):
    return PoseEstimate(Pose2d(x, y, th), True, LocalizationSource.ODOMETRY_ONLY, t, odometry_fresh=True, quality=0.5)


def robot(x, y, last_seen, vx=0.25, vy=0.0):
    """A robot track; default velocity (0.3, 0) == it was seen MOVING when lost."""
    return Track(1, "robot", ObjectRole.UNKNOWN, x=x, y=y, vx=vx, vy=vy, last_seen=last_seen,
                 velocity_valid=True, kind="robot", confidence=0.9, hit_count=30, velocity_sigma=0.02)


def drive_until(n, robots_at, t_end, x0=4.1, y0=2.2):
    """Run the navigator at 50 Hz with a kinematic rover (no plant lag)."""
    x, y, th, t, out = x0, y0, 0.0, 0.0, []
    while t < t_end:
        m = n.plan(est(x, y, th, t), [], robots_at(t), t)
        v = m.vx_mps if not m.field_relative else math.hypot(m.vx_mps, m.vy_mps)
        x += v * math.cos(th) * 0.02
        y += v * math.sin(th) * 0.02
        th += m.omega_radps * 0.02
        out.append((t, x, y, th, v, m.omega_radps, m.stop_reason, m.reason))
        t += 0.02
    return out


def test_robot_lost_beside_our_route_stops_translation_and_turns_to_look():
    n, cfg = nav()
    # Seen at (5.2, 1.5), 1.3 m ahead-right, last 0.5 s ago, nearly stopped.
    rec = drive_until(n, lambda t: [robot(5.2, 1.5, last_seen=-0.5)], 1.5)
    d0 = math.hypot(4.1 - 5.2, 2.2 - 1.5)
    assert min(math.hypot(r[1] - 5.2, r[2] - 1.5) for r in rec) >= d0 - 0.02  # never closer
    guarded = [r for r in rec if r[6] == "unseen_robot"]
    assert guarded, "guard never engaged"
    assert all(abs(r[4]) < 1e-9 for r in guarded)  # no translation while guarded
    assert any(r[5] < 0.0 for r in guarded)  # turned RIGHT, toward where it was
    assert "out of view" in guarded[0][7]


def test_guard_ignores_a_lost_robot_whose_reach_does_not_meet_our_route():
    n, cfg = nav()
    rec = drive_until(n, lambda t: [robot(5.0, 4.6, last_seen=-0.5)], 1.0)  # 2.4 m to the side
    assert rec[-1][4] > 0.3 and rec[-1][6] in ("", None), rec[-1]


def test_guard_releases_when_the_robot_is_seen_again():
    n, cfg = nav()
    # Out of view until 1.0 s, then seen again (fresh), parked well clear.
    def robots(t):
        return [robot(5.2, 1.5, last_seen=-0.5)] if t < 1.0 else [robot(5.2, 0.6, last_seen=t, vx=0.0)]
    rec = drive_until(n, robots, 3.0)
    assert any(r[6] == "unseen_robot" for r in rec if r[0] < 1.0)
    assert rec[-1][4] > 0.3, rec[-1]


def test_guard_wait_is_bounded_by_the_memory_window():
    n, cfg = nav()
    rec = drive_until(n, lambda t: [robot(5.2, 1.5, last_seen=-0.5)], cfg.unseen_guard_max_age_s + 1.0)
    assert rec[-1][6] != "unseen_robot" and rec[-1][4] > 0.0, rec[-1]


def test_guard_applies_in_swept_mode_too():
    n, cfg = nav("swept")
    rec = drive_until(n, lambda t: [robot(5.2, 1.5, last_seen=-0.5)], 1.5)
    assert any(r[6] == "unseen_robot" for r in rec)


# ---------------------------------------------------------------------------
# Stress-suite finding (three_futures:reverses with the guard): a robot parked
# against our footprint (0.004 m edge clearance) left the rover replanning
# EVERY cycle for 20 s: the escape path's clearance was below the normal
# validity floor and the planner's own verification floor, so each new plan
# was immediately "obstructed" or "failed verification".  An escape route
# only has to keep (not lose) the clearance we start with.

def test_rover_pinned_by_a_parked_robot_escapes_without_plan_churn():
    n, cfg = nav()
    parked = lambda t: [robot(5.2, 2.30, last_seen=t, vx=0.0)]  # fresh, stationary
    # Our centre 0.70 m from its centre: footprints touching (0.35 + 0.35).
    rec = drive_until(n, parked, 12.0, x0=4.5, y0=2.33)
    reached = [r for r in rec if r[6] == "arrived"]
    assert reached, rec[-1]
    assert n.plans_total < 40, n.plans_total  # no per-cycle replanning
    # It never drove INTO the parked robot.
    assert min(math.hypot(r[1] - 5.2, r[2] - 2.30) for r in rec) >= 0.70 - 0.02


def test_look_turn_is_held_until_the_robot_is_seen_or_forgotten():
    # Stress-suite finding (three_futures:clears with the first guard): the
    # guard stopped us and started turning to look, then the follower (which
    # only wanted to turn back to the path) took over, the guard released,
    # and the rover oscillated between the two for 3 s.  Once engaged for a
    # robot, the look continues until that robot is seen again or forgotten.
    n, cfg = nav()
    # Lost 0.5 s ago 1.7 m to our right-front (bearing about -78 degrees).
    rec = drive_until(n, lambda t: [robot(4.55, 0.55, last_seen=-0.5)], 2.0, x0=4.2, y0=2.2)
    heading = [r[3] for r in rec]
    turned_right = min(heading)
    # It kept turning until the last known position was inside the look angle.
    assert turned_right < math.atan2(0.55 - 2.2, 4.55 - 4.2) + cfg.unseen_look_half_angle_rad + 0.05, turned_right
    # ...without swinging back and forth: heading changes sign of rate at most twice.
    rates = [b - a for a, b in zip(heading, heading[1:]) if abs(b - a) > 1e-6]
    flips = sum(1 for a, b in zip(rates, rates[1:]) if (a > 0) != (b > 0))
    assert flips <= 2, flips


def test_a_robot_last_seen_parked_does_not_trigger_repeated_looks():
    # Stress-suite finding (three_futures:brakes with the latch): a robot
    # PARKED beside our route left view each time we turned toward the
    # route, the guard looked back, saw it still parked, released, and the
    # rover looped for 20 s.  The guard is for robots that were MOVING
    # shortly before they were lost; a parked one keeps the planner's
    # ordinary staleness growth.
    n, cfg = nav()
    rec = drive_until(n, lambda t: [robot(5.2, 1.5, last_seen=-0.5, vx=0.0)], 1.5)  # never seen moving
    assert not any(r[6] == "unseen_robot" for r in rec)


def test_a_robot_seen_moving_then_lost_does_trigger_the_guard():
    n, cfg = nav()
    def robots(t):
        if t < 0.3:  # seen moving (+y, toward our lane) until 0.3 s
            return [robot(5.2, 1.2 + 0.4 * t, last_seen=t, vx=0.0, vy=0.4)]
        return [robot(5.2, 1.32, last_seen=0.3, vx=0.0, vy=0.02)]  # last estimate: nearly stopped
    rec = drive_until(n, robots, 2.0)
    assert any(r[6] == "unseen_robot" for r in rec)


def test_escape_relaxation_covers_only_the_escape_leg():
    # Regression found by scripts/crossing_scenarios.py (clears/swept): the
    # first version relaxed the validity floor for the WHOLE remaining path
    # whenever we started inside the margin, so a route that later ran into
    # a robot's predicted positions stayed "valid" -> contact.
    from frc_perception.planner import CircleObstacle
    from frc_perception.planning_navigator import ActivePlan, Candidate
    from frc_perception.planner import PlanResult
    n, cfg = nav()
    pose = Pose2d(4.0, 2.2, 0.0)
    near = CircleObstacle(4.0, 1.55, 0.35, 1, "observed")    # 0.30 m clearance: inside the margin
    ahead = CircleObstacle(6.0, 3.75, 0.35, 2, "predicted")  # 2nd leg: 0.40 m clearance (< normal floor, > relaxed)
    path = [(4.0, 2.2), (4.0, 3.0), (8.0, 3.0)]
    target = Candidate("goal:goal", "goal", 8.0, 3.0)
    n.active = ActivePlan(1, target, path, 0.0, PlanResult(True, path))
    ok, why = n._path_still_valid(pose, [near, ahead])
    assert not ok and "obstructed" in why
    ok, _ = n._path_still_valid(pose, [near])  # the escape leg alone is fine
    assert ok


# ---------------------------------------------------------------------------
# Stress-suite finding (trap:bottom_opens, a5251f2 and current): with no
# route, the rover held still facing away from the blocker that had already
# left; its remembered (stale) track kept the gap closed until it expired, so
# the rover restarted 7.8 s after the gap truly cleared.  While stopped for
# no_route, it now turns to look at the remembered robot it has not seen for
# longest, so the world model's in-view clearing can confirm or drop it.

def test_no_route_wait_turns_to_look_at_the_stalest_remembered_robot():
    geometry = parse_field_geometry({"schema": "frc-field-geometry/1", "id": "gap", "verified": True,
                                     "field": {"length_m": 10.0, "width_m": 3.0}})
    cfg = load_config("rover_mono").navigation
    cfg.drive_profile, cfg.opponent_radius_m = "differential", 0.35
    n = PlanningNavigator(cfg, geometry)
    n.set_goal(NamedPose("goal", 9.0, 1.5, None, 0.15))
    # A robot remembered across the whole 3 m corridor, last seen 2 s ago,
    # 60 degrees to our right: no route, and we are not looking at it.
    blocker = Track(1, "robot", ObjectRole.UNKNOWN, x=4.0, y=1.5, last_seen=-2.0, velocity_valid=True,
                    kind="robot", confidence=0.9, hit_count=30, velocity_sigma=0.02)
    blocker.radius_m = 1.2  # pragma: informational
    th = math.atan2(1.5 - 1.5, 4.0 - 1.0) + math.radians(60)
    m = n.plan(est(1.0, 1.5, th, 0.0), [], [blocker], 0.0)
    if m.stop_reason != "no_route":  # the corridor must really be blocked for this test
        cfg.max_stale_growth_m = 2.0
        n = PlanningNavigator(cfg, geometry); n.set_goal(NamedPose("goal", 9.0, 1.5, None, 0.15))
        m = n.plan(est(1.0, 1.5, th, 0.0), [], [blocker], 0.0)
    assert m.stop_reason == "no_route", m.reason
    assert abs(m.vx_mps) < 1e-9 and abs(m.vy_mps) < 1e-9
    assert m.omega_radps < 0.0, m  # turning right, toward it
    assert "looking" in m.reason
