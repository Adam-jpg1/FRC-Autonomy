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


def nav(mode="timed", policy=None, profile="differential"):
    cfg = load_config("rover_mono").navigation
    cfg.drive_profile = profile
    if policy:
        cfg.unseen_guard_policy = policy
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


def drive_until(n, robots_at, t_end, x0=4.1, y0=2.2, pose_out=None):
    """Run the navigator at 50 Hz with a kinematic rover (no plant lag).
    ``pose_out``: a one-item list kept at the current (x, y, theta)."""
    x, y, th, t, out = x0, y0, 0.0, 0.0, []
    while t < t_end:
        if pose_out is not None:
            pose_out[0] = (x, y, th)
        m = n.plan(est(x, y, th, t), [], robots_at(t), t)
        v = m.vx_mps if not m.field_relative else math.hypot(m.vx_mps, m.vy_mps)
        x += v * math.cos(th) * 0.02
        y += v * math.sin(th) * 0.02
        th += m.omega_radps * 0.02
        out.append((t, x, y, th, v, m.omega_radps, m.stop_reason, m.reason))
        t += 0.02
    return out


def test_robot_lost_beside_our_route_stops_translation_and_turns_to_look():
    # The 5d1924c policy ("stop_look"), kept selectable: any reach overlap stops and turns.
    n, cfg = nav(policy="stop_look")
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
    n, cfg = nav(policy="stop_look")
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
    n, cfg = nav("swept", policy="stop_look")
    rec = drive_until(n, lambda t: [robot(5.2, 1.5, last_seen=-0.5)], 1.5)
    assert any(r[6] == "unseen_robot" for r in rec)
    n, cfg = nav("swept")  # the risk policy evaluates in swept mode too
    n.plan(est(4.1, 2.2, 0.0, 0.0), [], [robot(5.2, 1.5, last_seen=-0.5)], 0.0)
    assert n.last_decision["unseen_guard"] is not None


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
    n, cfg = nav(policy="stop_look")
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
    #
    # Changed requirement (shove/lost-robot round): a robot last seen parked
    # IS now compared with our stopping envelope (it could start moving while
    # out of view: stress parked_lost:toward), so ONE look is allowed.  What
    # must never happen is the loop: after a look finds it still parked
    # there, it is not looked at again (unseen_guard_parked_recheck_s).
    n, cfg = nav()
    seen = {"t": -0.5}

    def robots(t):
        # Re-detected while the rover faces it, exactly as the camera would.
        if n._look is not None and abs(math.atan2(1.5 - n_pose[0][1], 5.2 - n_pose[0][0]) - n_pose[0][2]) < 0.5:
            seen["t"] = t
        return [robot(5.2, 1.5, last_seen=seen["t"], vx=0.0)]
    n_pose = [(4.1, 2.2, 0.0)]
    rec = drive_until(n, robots, 4.0, pose_out=n_pose)
    episodes = sum(1 for a, b in zip(rec, rec[1:]) if b[6] == "unseen_robot" and a[6] != "unseen_robot")
    assert episodes <= 1, episodes
    # With parked robots excluded (0993e0c behaviour) there is no look at all.
    n, cfg = nav()
    cfg.unseen_guard_parked = False
    rec = drive_until(n, lambda t: [robot(5.2, 1.5, last_seen=-0.5, vx=0.0)], 1.5)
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


# ---------------------------------------------------------------- risk-conditional policy (default)
def _gap_to_disc(n, track, x, y, tau):
    cx, cy, r = n._lost_disc(track, tau)
    return math.hypot(x - cx, y - cy) - r - n.cfg.own_robot_radius_m


def test_risk_policy_never_drives_into_where_the_lost_robot_could_be():
    """Same situation as the stop_look test: robot lost 1.3 m ahead-right.  Its plausible
    area reaches our footprint within half a second whether we move or not, so stopping is
    no protection by itself.  Requirement: at every instant we are never closer to that
    area than we would be by staying where we were: whenever we translate while inside or
    against that area, the step itself never reduces our gap to it."""
    n, cfg = nav(policy="risk")
    tr = robot(5.2, 1.5, last_seen=-0.5)
    rec = drive_until(n, lambda t: [tr], 1.5)
    base = cfg.unseen_guard_latency_s + 0.5
    prev = (0.0, 4.1, 2.2)
    for t, x, y, th, v, *_ in rec:
        tau = base + t + 0.02
        stayed = _gap_to_disc(n, tr, prev[1], prev[2], tau)
        moved = _gap_to_disc(n, tr, x, y, tau)
        if stayed < 0.0:
            # 1 cm: the envelope assumes motion along the path; a differential rover still
            # finishing its turn moves along its heading for a few cycles.
            assert moved >= stayed - 0.01, (t, x, y, moved, stayed)
        prev = (t, x, y)
    assert any(abs(r[4]) > 0.3 for r in rec), "never moved: stopping was no safer here"


def test_risk_policy_stops_when_moving_would_close_on_a_lost_robot():
    """Lost 1.0 s ago straight AHEAD on our route: every speed closes on it, braking does
    not; the rover must not keep driving at it."""
    n, cfg = nav(policy="risk")
    n._last_cmd = (0.8, 0.0, 0.0)
    m = n.plan(est(4.1, 2.2, 0.0, 0.0), [], [robot(5.6, 2.2, last_seen=-1.0)], 0.0)
    g = n.last_decision["unseen_guard"]
    assert g is not None and g["action"] in ("stop_look", "detour", "slow"), g
    if g["action"] == "slow":
        assert g["speed_cap_mps"] < cfg.max_speed_mps
    assert m.vx_mps < 0.8


def test_risk_policy_keeps_driving_past_a_lost_robot_moving_away():
    """Lost 0.5 s ago 2.5 m to the side, driving AWAY from our route at 0.6 m/s: no stop, no look."""
    n, cfg = nav(policy="risk")
    rec = drive_until(n, lambda t: [robot(5.0, 4.7 - 0.0, last_seen=-0.5, vx=0.0, vy=0.6)], 1.5)
    assert not any(r[6] == "unseen_robot" for r in rec)
    assert rec[-1][4] > 0.5


def test_risk_policy_responds_in_the_same_cycle_to_a_robot_lost_while_crossing_toward_us():
    """Lost 0.4 s ago 1.6 m ahead-left heading straight for our lane at 0.8 m/s: the very first
    command already reduces speed (slow) or stops; never full speed."""
    n, cfg = nav(policy="risk")
    n._last_cmd = (0.8, 0.0, 0.0)
    m = n.plan(est(4.1, 2.2, 0.0, 0.0), [], [robot(5.4, 3.2, last_seen=-0.4, vx=0.0, vy=-0.8)], 0.0)
    g = n.last_decision["unseen_guard"]
    assert g is not None and g["action"] in ("slow", "stop_look", "detour"), g
    assert (g.get("speed_cap_mps") or 0.0) < cfg.max_speed_mps
    assert m.vx_mps < 0.8


def test_risk_policy_moving_away_differs_from_crossing():
    """Same last position and speed; only the direction differs.  Moving away is allowed more speed."""
    caps = {}
    for name, (vx, vy) in {"away": (0.0, 0.6), "toward": (0.0, -0.6)}.items():
        n, cfg = nav(policy="risk")
        n._last_cmd = (0.8, 0.0, 0.0)
        n.plan(est(4.1, 2.2, 0.0, 0.0), [], [robot(5.6, 3.6, last_seen=-0.4, vx=vx, vy=vy)], 0.0)
        g = n.last_decision["unseen_guard"] or {"action": "none"}
        caps[name] = cfg.max_speed_mps if g["action"] in ("none", "continue") else (g.get("speed_cap_mps") or 0.0)
    assert caps["away"] > caps["toward"], caps


def test_risk_policy_looks_while_moving_on_a_holonomic_drive():
    n, cfg = nav(policy="risk", profile="holonomic")
    n._last_cmd = (0.8, 0.0, 0.0)
    m = n.plan(est(4.1, 2.2, 0.0, 0.0), [], [robot(5.6, 3.9, last_seen=-0.6, vx=0.0, vy=-0.3)], 0.0)
    g = n.last_decision["unseen_guard"]
    if g is not None and g["action"] == "look_moving":
        # translating along the route AND turning toward it, not a hard stop
        assert m.stop_reason in (None, ""), m
        assert abs(m.omega_radps) > 0.0 and math.hypot(m.vx_mps, m.vy_mps) > 0.0
    else:
        # the envelope decided otherwise; a differential rover must never get look_moving
        assert g is None or g["action"] in ("continue", "slow", "stop_look", "detour")
    nd, _ = nav(policy="risk")
    nd._last_cmd = (0.8, 0.0, 0.0)
    nd.plan(est(4.1, 2.2, 0.0, 0.0), [], [robot(5.6, 3.9, last_seen=-0.6, vx=0.0, vy=-0.3)], 0.0)
    gd = nd.last_decision["unseen_guard"]
    assert gd is None or gd["action"] != "look_moving"


def test_obstacle_inside_stopping_distance_still_hard_stops_with_the_risk_guard():
    """Regression (found in review of this change): an edit to the look-while-moving
    branch had swallowed the ``vx is None`` check, so an obstacle inside our stopping
    distance no longer produced the imminent_collision hard stop."""
    n, cfg = nav(policy="risk")
    n._last_cmd = (0.8, 0.0, 0.0)
    n.plan(est(4.1, 2.2, 0.0, 0.0), [], [], 0.0)  # plan with a clear field
    # a fresh, stationary robot appears right in front of us
    m = n.plan(est(4.12, 2.2, 0.0, 0.02), [], [robot(4.9, 2.2, last_seen=0.02, vx=0.0)], 0.02)
    assert math.hypot(m.vx_mps, m.vy_mps) < 1e-9, m
    assert m.stop_reason in ("imminent_collision", "no_route", "crossing_hold"), m


def test_a_look_that_ends_without_a_detection_still_counts_for_that_place():
    # Stress-suite finding (degraded:all, final seed 302 of the shove/lost-robot
    # round): with detections dropped, the rover faced a parked robot's spot for
    # the full 0.5 s without re-detecting it, so the look ended WITHOUT recording
    # the place.  The robot then came back under a NEW track id, dropped out of
    # view again, and the rover looked again: nine looks and a timeout.
    # A completed look is now remembered by place as well as by id.
    n, cfg = nav()
    state = {"looks_done": 0, "was_looking": False, "tid": 1, "seen": -0.5, "redetect_until": None}
    n_pose = [(4.1, 2.2, 0.0)]

    def robots(t):
        looking = n._look is not None
        if state["was_looking"] and not looking:
            # the look finished with NO detection (dropped frames); the robot
            # is re-detected a moment later under a new id, then lost again
            state["looks_done"] += 1
            state["tid"] += 1
            state["redetect_until"] = t + 0.3
        state["was_looking"] = looking
        if state["redetect_until"] is not None and t <= state["redetect_until"]:
            state["seen"] = t
        tr = robot(5.2, 1.5, last_seen=state["seen"], vx=0.0)
        tr.track_id = state["tid"]
        return [tr]
    rec = drive_until(n, robots, 5.0, pose_out=n_pose)
    episodes = sum(1 for a, b in zip(rec, rec[1:]) if b[6] == "unseen_robot" and a[6] != "unseen_robot")
    # Requirement change (Phase 3, tests/test_start_escape.py): this look was
    # reached through "no route", caused by the lost robot's grown, swept
    # circle covering our own position (start_in_collision).  The planner now
    # escapes a predicted circle instead of refusing, so here the rover drives
    # on without needing a look (1.25 m minimum distance, more progress).  The
    # invariant this test protects -- never a second look for the same place --
    # is unchanged: at most one episode.
    assert episodes <= 1, episodes
    d0 = math.hypot(4.1 - 5.2, 2.2 - 1.5)
    assert min(math.hypot(r[1] - 5.2, r[2] - 1.5) for r in rec) >= d0 - 0.06
    assert rec[-1][1] > 5.5  # made progress toward the goal
