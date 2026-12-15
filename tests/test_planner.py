"""Planner, followers and closed-loop navigation (requirement 5)."""

import math

import pytest

from frc_perception.config import NavigationConfig, load_config
from frc_perception.field_geometry import (
    FieldGeometryError, NamedPose, bounds_only, load_field_geometry, parse_field_geometry,
)
from frc_perception.navigation import Navigator, search_rotation
from frc_perception.planner import CircleObstacle, GridPlanner
from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.sim import RobotPlant
from frc_perception.types import LocalizationSource, ObjectRole, Pose2d, PoseEstimate, Track
from frc_perception.virtual_controller import VirtualController


def SimNav(**kw):
    """Simulation-only: these tests use the SYNTHETIC/unverified maps on purpose."""
    kw.setdefault("allow_unverified_geometry", True)
    return NavigationConfig(**kw)

FRC = bounds_only(16.541, 8.069)
PRACTICE = "data/fields/practice_synthetic.json"


def pose_est(x, y, theta=0.0, t=0.0, valid=True):
    return PoseEstimate(pose=Pose2d(x, y, theta), valid=valid,
                        source=LocalizationSource.ODOMETRY_TAG_CORRECTED, timestamp=t, quality=1.0,
                        invalid_reason="" if valid else "test")


def fuel(tid, x, y):
    return Track(track_id=tid, class_name="fuel", role=ObjectRole.GAME_PIECE, x=x, y=y,
                 confidence=0.9, last_seen=0.0, hit_count=5)


def robot(tid, x, y, vx=0.0, vy=0.0, last_seen=0.0, role=ObjectRole.UNKNOWN):
    return Track(track_id=tid, class_name="robot", role=role, x=x, y=y, vx=vx, vy=vy,
                 velocity_valid=bool(vx or vy), confidence=0.9, last_seen=last_seen,
                 hit_count=5, kind="robot")


# -- the reported reproduction ---------------------------------------------------

def test_reported_repro_legacy_navigator_drives_into_the_blocked_pocket():
    """BEFORE: the legacy reactive navigator (kept as mode=reactive)."""
    nav = Navigator(NavigationConfig())
    motion = nav.plan(pose_est(3, 4), [fuel(1, 8, 4)], [robot(2, 6.4, 4)], 0.0)
    assert nav.last_pockets[0].blocked
    assert motion.vx_mps == pytest.approx(2.0) and motion.vy_mps == pytest.approx(0.0)


def test_reported_repro_planner_routes_around_the_robot():
    """AFTER: desirability unchanged, but the route is feasible and bends."""
    cfg = SimNav()
    nav = PlanningNavigator(cfg, FRC)
    motion = nav.plan(pose_est(3, 4), [fuel(1, 8, 4)], [robot(2, 6.4, 4)], 0.0)
    plan = nav.last_decision["plan"]
    assert plan is not None and len(plan["path"]) >= 3
    need = cfg.own_robot_radius_m + cfg.opponent_radius_m  # contact distance to robot centre
    for a, b in zip(plan["path"], plan["path"][1:]):
        assert nav.planner.segment_clearance(tuple(a), tuple(b), nav.obstacles([robot(2, 6.4, 4)], 0.0)) \
            >= cfg.own_robot_radius_m + cfg.safety_margin_m - 0.08
    # The first command heads for the first waypoint, not straight through.
    first = plan["path"][1]
    heading = math.atan2(motion.vy_mps, motion.vx_mps)
    assert abs(heading - math.atan2(first[1] - 4, first[0] - 3)) < math.radians(20)
    assert abs(motion.vy_mps) > 0.0
    assert not motion.hard_stop and motion.plan_id == plan["plan_id"]


# -- planner geometry ------------------------------------------------------------

def test_no_route_through_an_inflated_obstacle_and_explicit_stop():
    cfg = SimNav()
    wall_of_robots = [robot(i, 6.4, 0.4 + 0.8 * i) for i in range(10)]
    nav = PlanningNavigator(cfg, FRC)
    motion = nav.plan(pose_est(3, 4), [fuel(100, 8, 4)], wall_of_robots, 0.0)
    rejected = [c["rejected"] for c in nav.last_decision["candidates"]]
    assert any(r.startswith("no_route") for r in rejected)
    assert motion.vx_mps == 0.0 and motion.vy_mps == 0.0
    assert motion.stop_reason == "no_route"
    assert motion.hard_stop or motion.translation_inhibited


def test_no_diagonal_corner_cutting():
    # Two squares touching at a corner: the diagonal gap between them is
    # zero width.  A point robot must not slip through it.
    geometry = parse_field_geometry({
        "schema": "frc-field-geometry/1", "field": {"length_m": 4, "width_m": 4},
        "obstacles": [
            {"name": "a", "type": "rect", "x_min": 1.0, "y_min": 1.0, "x_max": 2.0, "y_max": 2.0},
            {"name": "b", "type": "rect", "x_min": 2.0, "y_min": 2.0, "x_max": 3.0, "y_max": 3.0},
        ]})
    planner = GridPlanner(geometry, 0.1, 0.01, 0.0)
    result = planner.plan((1.5, 2.6), (2.6, 1.4))
    assert result.ok
    assert result.min_clearance_m >= 0.01 - 1e-9
    assert planner.path_clearance(result.path, []) >= 0.0


def test_wall_clearance_is_respected():
    planner = GridPlanner(bounds_only(6, 3), 0.1, 0.35, 0.15, 0.10)
    result = planner.plan((1, 1.5), (5, 1.5))
    assert result.ok
    for a, b in zip(result.path, result.path[1:]):
        assert planner.segment_clearance(a, b, []) >= 0.35 + 0.15 - 0.075
    # A goal hugging the wall is blocked (no tolerance) or moved (tolerance).
    assert planner.plan((1, 1.5), (5, 0.2)).reason == "goal_blocked"
    moved = planner.plan((1, 1.5), (5, 0.2), goal_tolerance_m=0.6)
    assert moved.ok and moved.goal_adjusted


def test_start_inside_inflation_only_escapes_outward():
    planner = GridPlanner(bounds_only(8, 5), 0.1, 0.35, 0.15)
    obstacle = [CircleObstacle(3.0, 2.5, 0.4)]
    # 0.8 m from centre: clearance 0.4 < 0.5 inflation, but no contact.
    result = planner.plan((3.8, 2.5), (7.0, 2.5), obstacle)
    assert result.ok and result.escaped_start
    assert planner.path_clearance(result.path, obstacle) >= 0.35
    # Deep overlap is treated as collision, not "escape".
    assert planner.plan((3.2, 2.5), (7.0, 2.5), obstacle).reason == "start_in_collision"


def test_planning_respects_its_time_budget():
    planner = GridPlanner(FRC, 0.05, 0.45, 0.15)
    result = planner.plan((1, 1), (15.5, 7), max_expansions=200)
    assert not result.ok and result.reason == "planning_budget_exceeded"


def test_moving_and_stale_robots_are_inflated_with_bounded_prediction():
    cfg = SimNav(prediction_steps=3, prediction_horizon_s=0.75, max_stale_growth_m=0.6)
    nav = PlanningNavigator(cfg, FRC)
    circles = nav.obstacles([robot(1, 5, 4, vx=1.0, last_seen=0.0)], now=0.1)
    assert len(circles) == 4  # observed + 3 predicted
    assert max(c.x for c in circles) == pytest.approx(5 + 0.1 + 0.75)
    stale = nav.obstacles([robot(2, 5, 4, last_seen=0.0)], now=10.0)
    assert stale[0].radius_m == pytest.approx(cfg.opponent_radius_m + 0.6)  # bounded
    assert stale[0].kind == "stale"


def test_teammates_are_obstacles_too():
    nav = PlanningNavigator(SimNav(), FRC)
    teammate = robot(5, 6.4, 4, role=ObjectRole.FRIENDLY)
    nav.plan(pose_est(3, 4), [fuel(1, 8, 4)], [teammate], 0.0)
    assert len(nav.last_decision["plan"]["path"]) >= 3


# -- target selection -------------------------------------------------------------

def test_desirability_is_separate_from_feasibility():
    nav = PlanningNavigator(SimNav(), FRC)
    # Near pocket behind a wall of robots; far pocket reachable.
    wall = [robot(10 + i, 5.0, 2.0 + 0.8 * i) for i in range(6)] + \
           [robot(20 + i, 5.0 + 0.8 * i, 6.0) for i in range(4)] + \
           [robot(30 + i, 5.0 + 0.8 * i, 2.0) for i in range(4)] + \
           [robot(40 + i, 8.2, 2.0 + 0.8 * i) for i in range(6)]
    motion = nav.plan(pose_est(3, 4), [fuel(1, 6.6, 4.0), fuel(2, 3.0, 7.0)], wall, 0.0)
    cands = {c["key"]: c for c in nav.last_decision["candidates"]}
    near, far = cands["fuel:1"], cands["fuel:2"]
    assert near["desirability"] > far["desirability"] - 1.0  # desirable...
    assert near["rejected"].startswith("no_route")           # ...but infeasible
    assert far["selected"] and motion.target == pytest.approx((3.0, 7.0))


def test_target_switch_hysteresis():
    cfg = SimNav(target_switch_margin=0.75, target_min_dwell_s=0.5, replan_period_s=0.1)
    nav = PlanningNavigator(cfg, FRC)
    a, b = fuel(1, 6.0, 4.0), fuel(2, 3.0, 6.5)
    nav.plan(pose_est(3, 4), [a, b], [], 0.0)
    assert nav.last_decision["selected"] == "fuel:1"
    # b becomes slightly better (a few cm closer) -- not enough to switch.
    b2 = fuel(2, 3.0, 6.0)
    nav.plan(pose_est(3.05, 4), [a, b2], [], 0.2)
    assert nav.last_decision["selected"] == "fuel:1"
    assert any(c["rejected"].startswith("hysteresis") for c in nav.last_decision["candidates"])
    # b becomes MUCH better: switch.
    nav.plan(pose_est(3.05, 4), [a, fuel(2, 3.3, 4.6), fuel(3, 3.5, 4.8), fuel(4, 3.1, 4.9)], [], 0.8)
    assert nav.last_decision["selected"] != "fuel:1"


def test_obstruction_triggers_replan():
    cfg = SimNav(replan_period_s=5.0)
    nav = PlanningNavigator(cfg, FRC)
    nav.plan(pose_est(3, 4), [fuel(1, 8, 4)], [], 0.0)
    first = nav.last_decision["plan"]["plan_id"]
    nav.plan(pose_est(3.01, 4), [fuel(1, 8, 4)], [robot(9, 5.5, 4)], 0.05)
    assert nav.last_decision["replan_reason"].startswith("path_obstructed")
    assert nav.last_decision["plan"]["plan_id"] != first


def test_pose_invalid_inhibits_translation():
    nav = PlanningNavigator(SimNav(), FRC)
    motion = nav.plan(pose_est(3, 4, valid=False), [fuel(1, 8, 4)], [], 0.0)
    assert motion.translation_inhibited and motion.vx_mps == 0 and motion.vy_mps == 0
    assert motion.stop_reason == "pose_invalid"


# -- search rotation settings ----------------------------------------------------

@pytest.mark.parametrize("moving,stationary", [(True, True), (True, False), (False, True), (False, False)])
def test_search_rotation_settings_are_independent(moving, stationary):
    cfg = SimNav(search_rotate_while_moving=moving, search_rotate_when_stationary=stationary)
    assert search_rotation(cfg) == (1.0 if moving else 0.0, 1.0 if stationary else 0.0)
    # Stationary: no search point configured.
    legacy = Navigator(cfg).plan(pose_est(3, 4), [], [], 0.0)
    planner = PlanningNavigator(cfg, FRC).plan(pose_est(3, 4), [], [], 0.0)
    for motion in (legacy, planner):
        assert motion.vx_mps == 0 and motion.vy_mps == 0
        assert motion.omega_radps == (cfg.search_rotation_radps if stationary else 0.0)
    # Moving: a search point is configured.
    cfg.search_point_field = (8.0, 4.0)
    legacy = Navigator(cfg).plan(pose_est(3, 4), [], [], 0.0)
    planner = PlanningNavigator(cfg, FRC).plan(pose_est(3, 4), [], [], 0.0)
    for motion in (legacy, planner):
        assert motion.vx_mps > 0
        assert motion.omega_radps == pytest.approx(cfg.search_rotation_radps if moving else 0.0, abs=1e-9) \
            or not moving and abs(motion.omega_radps) < 0.2


def test_deprecated_flag_only_controls_moving_search():
    cfg = SimNav(rotate_while_searching=False, search_rotate_while_moving=True,
                           search_rotate_when_stationary=True)
    assert search_rotation(cfg) == (0.0, 1.0)


# -- closed loop -----------------------------------------------------------------

def closed_loop(profile, geometry, start, goal=None, fuel_tracks=(), robots=(), cycles=1500):
    cfg = load_config(profile=profile)
    cfg.navigation.allow_unverified_geometry = True  # simulation on synthetic / unverified maps
    cfg.controller.enabled = True  # in-memory only: the plant is simulated
    nav = PlanningNavigator(cfg.navigation, geometry)
    controller = VirtualController(cfg.controller)
    plant = RobotPlant(cfg.navigation.drive_profile, *start)
    if goal is not None:
        nav.set_goal(goal)
    t, lateral, min_clear = 0.0, 0, math.inf
    for i in range(cycles):
        for r in robots:
            r.last_seen = t  # continuously observed (a stale track would grow)
        motion = nav.plan(pose_est(plant.x, plant.y, plant.theta, t), list(fuel_tracks), list(robots), t)
        state = controller.update(motion, plant.theta, t, True, i)
        if cfg.navigation.drive_profile == "differential" and abs(state.left_x) > 0:
            lateral += 1
        plant.step((state.left_x, state.left_y, state.right_x), cfg.controller, 0.02)
        min_clear = min(min_clear, float(nav.planner.clearance_at(plant.x, plant.y, nav.obstacles(robots, t))))
        t += 0.02
        if motion.stop_reason == "arrived":
            break
    return plant, motion, nav, lateral, min_clear


def test_differential_rover_reaches_taped_goal_pose_without_strafing():
    geometry = load_field_geometry(PRACTICE)
    goal = geometry.pose("taped_goal")
    plant, motion, nav, lateral, min_clear = closed_loop("rover_mono", geometry, (1.0, 1.0, 0.0), goal)
    assert motion.stop_reason == "arrived"
    assert math.hypot(plant.x - goal.x, plant.y - goal.y) <= goal.tolerance_m + 0.03
    assert abs(math.remainder(plant.theta - goal.theta, 2 * math.pi)) <= math.radians(6)
    assert lateral == 0 and plant.strafe_rejected == 0  # never commanded a strafe
    assert min_clear >= 0.35  # never touched the crate, post or walls
    assert motion.drive_profile == "differential"


def test_differential_rover_routes_around_the_crate_to_score():
    geometry = load_field_geometry(PRACTICE)
    goal = geometry.pose("score")
    plant, motion, nav, lateral, min_clear = closed_loop("rover_mono", geometry, (1.0, 2.1, 0.0), goal)
    assert motion.stop_reason == "arrived"
    assert math.hypot(plant.x - goal.x, plant.y - goal.y) <= goal.tolerance_m + 0.03
    assert min_clear >= 0.35 and lateral == 0


def test_holonomic_robot_reaches_fuel_around_a_robot():
    plant, motion, nav, _lateral, min_clear = closed_loop(
        "frc_dual_color", FRC, (3.0, 4.0, 0.0), fuel_tracks=[fuel(1, 8, 4)], robots=[robot(2, 6.4, 4)])
    assert motion.stop_reason == "arrived"
    assert math.hypot(plant.x - 8, plant.y - 4) <= 0.35
    assert min_clear >= 0.55  # own radius: never in contact
    assert nav.stats()["planning_cycles"] > 0


def test_unseen_robot_grows_until_the_goal_is_unreachable_then_stops_explicitly():
    nav = PlanningNavigator(SimNav(), FRC)
    ghost = robot(2, 6.4, 4, last_seen=0.0)
    nav.plan(pose_est(3, 4), [fuel(1, 8, 4)], [ghost], 0.0)
    assert nav.last_decision["plan"] is not None
    motion = nav.plan(pose_est(3, 4), [fuel(1, 8, 4)], [ghost], 1.0)  # unseen for 1 s
    assert motion.vx_mps == 0 and motion.vy_mps == 0 and motion.stop_reason == "no_route"
    assert "goal_blocked" in motion.reason


def test_field_geometry_validation():
    with pytest.raises(FieldGeometryError):
        parse_field_geometry({"schema": "frc-field-geometry/1", "field": {"length_m": 4, "width_m": 4},
                              "poses": {"p": {"x": 9, "y": 1}}})
    with pytest.raises(FieldGeometryError):
        parse_field_geometry({"schema": "frc-field-geometry/1", "field": {"length_m": 4, "width_m": 4},
                              "obstacles": [{"name": "c", "type": "rect", "x_min": 1, "y_min": 1,
                                             "x_max": 2, "y_max": 2}],
                              "poses": {"inside": {"x": 1.5, "y": 1.5}}})
    practice = load_field_geometry(PRACTICE)
    assert practice.synthetic and not practice.verified and "SYNTHETIC" in practice.label
    competition = load_field_geometry("data/fields/rebuilt_2026_competition.json")
    assert not competition.verified and competition.obstacles == []


def test_escape_shortcuts_reuse_clearance_inside_inflation(monkeypatch):
    planner = GridPlanner(FRC, .1, .6, .2)
    raw = [(5+(.9+.02*i)*math.sin(i*.055), 4.7-(.9+.02*i)*math.cos(i*.055))
           for i in range(35)] + [(8.5,5.5)]
    obstacles = [CircleObstacle(5., 4.7, .55)]
    calls = []
    check = planner.segment_clearance
    def measured(a,b,obs):
        calls.append((a,b))
        return check(a,b,obs)
    monkeypatch.setattr(planner, "segment_clearance", measured)
    result = planner.simplify(raw, obstacles, True)
    assert result[0] == raw[0] and result[-1] == raw[-1]
    assert len(calls) <= len(raw)+2


def test_shortcut_pruning_preserves_original_greedy_result():
    planner = GridPlanner(FRC, .1, .6, .2)
    obstacles = [CircleObstacle(5., 4.7, .55)]
    for side in (-1., 1.):
        raw = [(5+side*(.9+.02*i)*math.sin(i*.055), 4.7-(.9+.02*i)*math.cos(i*.055))
               for i in range(35)] + [(5+side*3.5,5.5)]
        # Original farthest-visible greedy search, including the escape leg.
        expected = [raw[0]]
        i = 0
        while i < len(raw)-1:
            clearance = planner.required_clearance
            if i == 0:
                clearance = min(clearance, planner.segment_clearance(raw[0], raw[1], obstacles))
            chosen = next((j for j in range(len(raw)-1, i+1, -1)
                           if planner.segment_clearance(raw[i], raw[j], obstacles) >= clearance-1e-9), i+1)
            expected.append(raw[chosen])
            i = chosen
        assert planner.simplify(raw, obstacles, True) == expected
