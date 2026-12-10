"""Timing-aware crossing decisions (crossing.py + PlanningNavigator, "timed").

The other robot is compared with OUR predicted position at the SAME future
instant; we continue, slow briefly, detour or hold, keep the current
maneuver while it stays feasible, and switch when it is blocked.  The
end-to-end scenarios (clears vs brakes, against the previous "swept"
behaviour) run the real PerceptionApp with SIMULATED observations.
"""

import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from frc_perception.config import WorldModelConfig, load_config
from frc_perception.crossing import CrossingEvaluator, moving_robots, simulate_route
from frc_perception.field_geometry import NamedPose, parse_field_geometry
from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.sim import RobotPlant
from frc_perception.types import LocalizationSource, ObjectRole, Pose2d, PoseEstimate, Track
from frc_perception.virtual_controller import VirtualController
from frc_perception.world_model import WorldModel

ROOT = Path(__file__).resolve().parents[1]


def nav_cfg(profile="differential"):
    cfg = load_config("rover_mono").navigation
    cfg.drive_profile = profile
    cfg.opponent_radius_m = 0.35
    return cfg


def open_field():
    return parse_field_geometry({"schema": "frc-field-geometry/1", "id": "open", "verified": True,
                                 "field": {"length_m": 8.0, "width_m": 5.0}})


def robot(tid, x, y, vx=0.0, vy=0.0, last_seen=0.0, sigma=0.02):
    return Track(tid, "robot", ObjectRole.UNKNOWN, x=x, y=y, vx=vx, vy=vy, last_seen=last_seen,
                 velocity_valid=True, kind="robot", confidence=0.9, hit_count=20, velocity_sigma=sigma)


class P:
    def __init__(self, x, y, theta=0.0):
        self.x, self.y, self.theta = x, y, theta


# ---------------------------------------------------------------------------
# Own-motion model
# ---------------------------------------------------------------------------


def test_route_model_respects_acceleration_braking_and_stops_at_the_end():
    cfg = nav_cfg()
    traj = simulate_route(cfg, (0.0, 0.0, 0.0), [(5.0, 0.0)], 0.0, 10.0, 0.05)
    speeds = [s[3] for s in traj.samples]
    assert max(speeds) <= cfg.max_speed_mps + 1e-9
    for a, b in zip(speeds, speeds[1:]):
        assert b - a <= cfg.max_accel_mps2 * 0.05 + 1e-9
        assert a - b <= cfg.max_decel_mps2 * 0.05 + 1e-9
    assert traj.reached_end and speeds[-1] == 0.0
    assert traj.samples[-1][1] == pytest.approx(5.0, abs=1e-6)


def test_differential_rover_turns_in_place_first_a_holonomic_robot_does_not():
    diff = simulate_route(nav_cfg("differential"), (0.0, 0.0, 0.0), [(0.0, 3.0)], 0.0, 4.0, 0.05)
    holo = simulate_route(nav_cfg("holonomic"), (0.0, 0.0, 0.0), [(0.0, 3.0)], 0.0, 4.0, 0.05)
    assert diff.samples[10][2] == pytest.approx(0.0, abs=1e-9)  # still turning at +0.5 s
    assert holo.samples[10][2] > 0.05


def test_a_millimetre_lead_in_stub_is_not_read_as_a_turn():
    """The follower's path starts at the closest point on the route, a few
    mm to the side; that must not become 'turn 90 degrees first'."""
    cfg = nav_cfg("differential")
    traj = simulate_route(cfg, (0.0, 0.0, 0.0), [(0.0, 0.004), (5.0, 0.004)], 0.8, 2.0, 0.05)
    assert traj.samples[4][1] > 0.1 and traj.stopped_s == 0.0


def test_a_yield_cap_is_reached_at_the_braking_limit_not_instantly():
    cfg = nav_cfg()
    traj = simulate_route(cfg, (0.0, 0.0, 0.0), [(6.0, 0.0)], 0.8, 3.0, 0.05, cap=(0.0, 3.0))
    stop_x = traj.samples[-1][1]
    assert stop_x == pytest.approx(0.8 ** 2 / (2 * cfg.max_decel_mps2), abs=0.03)


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------


def evaluate(ev, pose, path, v, tracks, now, detour=None):
    return ev.evaluate(pose, path, v, tracks, now, lambda: detour)


def test_a_robot_that_crosses_before_we_get_there_does_not_slow_us():
    """It is in our lane NOW but will be long gone when we arrive: 'swept'
    would treat its whole sweep as a wall; 'timed' continues."""
    cfg = nav_cfg()
    ev = CrossingEvaluator(cfg)
    r = robot(1, 4.0, 2.6, vy=-1.5)
    d = evaluate(ev, P(0.5, 2.2), [(7.5, 2.2)], 0.8, [r], 0.0)
    assert d.action == "continue" and d.speed_cap_mps is None


def test_a_robot_arriving_when_we_do_makes_us_yield_and_then_resume():
    cfg = nav_cfg()
    ev = CrossingEvaluator(cfg)
    actions = []
    x, v = 1.0, 0.8
    for k in range(200):
        t = k * 0.05
        ry = 4.6 - 0.45 * t
        d = evaluate(ev, P(x, 2.2), [(7.5, 2.2)], v, [robot(1, 4.2, ry, vy=-0.45, last_seen=t)], t)
        actions.append(d.action)
        cap = d.speed_cap_mps if d.speed_cap_mps is not None else cfg.max_speed_mps
        v = max(cap, v - cfg.max_decel_mps2 * 0.05) if v > cap else min(cap, v + cfg.max_accel_mps2 * 0.05)
        x += v * 0.05
        if ry < 0.4:
            break
    assert "yield" in actions or "hold" in actions
    first_slow = next(i for i, a in enumerate(actions) if a in ("yield", "hold"))
    assert "continue" in actions[first_slow:], "never resumed"
    # Kept while feasible: few changes, no flip-flopping.
    changes = sum(1 for a, b in zip(actions, actions[1:]) if a != b)
    assert changes <= 3, actions


def test_least_bad_option_is_chosen_when_nothing_meets_the_margin():
    """Late in an encounter nothing may meet the margin.  Braking is not
    automatically safest: it can stop us IN the robot's path while
    continuing passes ahead of it.  The evaluator picks the better one."""
    cfg = nav_cfg()

    def margins(x, y0):
        ev = CrossingEvaluator(cfg)
        d = evaluate(ev, P(4.0, 2.2), [(7.5, 2.2)], 0.8, [robot(1, x, y0, vy=-0.9)], 0.0)
        return d.action, {o["name"]: o["min_margin_m"] for o in d.record["options"]}

    # It arrives just after we pass in front: continuing is the lesser risk.
    action, m = margins(4.6, 4.2)
    assert m["continue"] < 0 and m["continue"] > m["hold"] + 0.05
    assert action == "continue"
    # It is about to cut across right in front of us: stopping is.
    action, m = margins(4.8, 3.6)
    assert m["hold"] < 0 and m["hold"] >= m["continue"]
    assert action == "hold"


def test_moving_requires_speed_beyond_the_estimate_noise():
    cfg = nav_cfg()
    noisy = robot(1, 5.0, 4.0, vx=0.3, sigma=0.2)
    clear = robot(2, 5.0, 4.0, vx=0.3, sigma=0.05)
    ids = {r.track_id for r in moving_robots(cfg, [noisy, clear], 0.0)}
    assert ids == {2}


def test_holonomic_robot_yields_by_scaling_its_whole_velocity():
    cfg = nav_cfg("holonomic")
    nav = PlanningNavigator(cfg, open_field())
    nav.set_goal(NamedPose("goal", 7.2, 2.2, 0.0, 0.15))
    pose = PoseEstimate(Pose2d(1.0, 2.2, 0.0), True, LocalizationSource.ODOMETRY_ONLY, 0.0,
                        odometry_fresh=True, quality=0.5)
    nav._last_cmd = (0.8, 0.0, 0.0)
    motion = nav.plan(pose, [], [robot(1, 4.2, 4.4, vy=-0.6, last_seen=0.0)], 0.0)
    crossing = nav.last_decision["crossing"]
    assert crossing["chosen"] == "yield"
    # Braking toward the cap at the configured deceleration (one 20 ms step).
    assert math.hypot(motion.vx_mps, motion.vy_mps) == pytest.approx(0.8 - cfg.max_decel_mps2 * 0.02, abs=1e-3)
    assert motion.field_relative and "crossing: yield" in motion.reason


def test_swept_mode_is_still_available_and_keeps_the_previous_obstacles():
    cfg = nav_cfg()
    cfg.crossing_mode = "swept"
    nav = PlanningNavigator(cfg, open_field())
    assert nav.crossing is None
    circles = nav.obstacles([robot(1, 4.0, 3.0, vy=-0.6)], 0.0)
    assert any(c.kind == "predicted" for c in circles)
    timed = PlanningNavigator(nav_cfg(), open_field())
    assert timed.obstacles([robot(1, 4.0, 3.0, vy=-0.6)], 0.0, exclude_moving=True) == []


def test_unknown_crossing_mode_is_refused():
    cfg = nav_cfg()
    cfg.crossing_mode = "magic"
    with pytest.raises(ValueError):
        PlanningNavigator(cfg, open_field())


# ---------------------------------------------------------------------------
# Memory for a narrow camera
# ---------------------------------------------------------------------------


def test_stale_growth_never_grows_into_our_own_required_clearance():
    cfg = nav_cfg()
    nav = PlanningNavigator(cfg, open_field())
    stale = robot(1, 5.2, 2.2, last_seen=0.0)
    stale.velocity_valid = False
    own = (4.16, 2.2)
    [circle] = nav.obstacles([stale], 5.0, own=own)
    clearance = math.hypot(own[0] - circle.x, own[1] - circle.y) - circle.radius_m
    assert clearance >= cfg.own_robot_radius_m + cfg.safety_margin_m - 1e-9 or circle.radius_m == cfg.opponent_radius_m
    far = nav.obstacles([stale], 5.0, own=(0.5, 0.5))[0]
    assert far.radius_m > cfg.opponent_radius_m  # away from us it still grows


def test_a_robot_out_of_view_is_remembered_and_cleared_once_seen_empty():
    model = WorldModel(WorldModelConfig(min_hits_to_confirm=1, expire_timeout_robot_s=6.0))
    from frc_perception.types import FieldObservation
    for i in range(5):
        model.update([FieldObservation("cam0", i * 0.05, "robot", ObjectRole.UNKNOWN, 0.9, 5.0, 2.0, 3.0)], i * 0.05)
    # Camera at (2, 2) looking +y: the robot at (5, 2) is out of view.
    assert model.clear_seen_empty([(2.0, 2.0, math.pi / 2, math.radians(70))], 3.0) == []
    model.update([], 3.0)
    assert len(model.all_tracks) == 1
    # Now looking straight at it, no detection: seen empty -> cleared.
    assert model.clear_seen_empty([(2.0, 2.0, 0.0, math.radians(70))], 3.1) != []
    assert model.all_tracks == []


# ---------------------------------------------------------------------------
# End to end: two scenarios that start identically
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scenarios(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("crossing_scenarios", ROOT / "scripts" / "crossing_scenarios.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["crossing_scenarios"] = module
    spec.loader.exec_module(module)
    out = tmp_path_factory.mktemp("crossing")
    results = {}
    for scenario in ("clears", "brakes"):
        for mode in ("timed", "swept"):
            results[(scenario, mode)] = module.run_case(scenario, mode, str(out / f"{scenario}_{mode}"))
    return module, results


def test_scenario_assertions_pass(scenarios):
    module, results = scenarios
    failed = [c for c in module.check(results) if not c["passed"]]
    assert not failed, failed


def test_decisions_are_identical_until_the_evidence_differs(scenarios):
    module, results = scenarios
    div = module.first_divergence(results[("clears", "timed")]["timeline"], results[("brakes", "timed")]["timeline"])
    assert div is not None and div["t"] >= module.T_BRAKE


def test_timed_keeps_more_clearance_than_the_previous_planner(scenarios):
    _module, results = scenarios
    cfg = results[("clears", "timed")]["cfg"].navigation
    for scenario in ("clears", "brakes"):
        assert results[(scenario, "timed")]["min_clearance_m"] >= cfg.crossing_margin_m
    assert results[("clears", "timed")]["min_clearance_m"] > results[("clears", "swept")]["min_clearance_m"]


def test_brakes_scenario_changes_route_and_clears_scenario_does_not(scenarios):
    _module, results = scenarios
    assert results[("clears", "timed")]["route_switches"] == 0
    assert results[("brakes", "timed")]["route_switches"] >= 1
    phases_brakes = {r["chosen"] for r in results[("brakes", "timed")]["timeline"]}
    assert "yield" in phases_brakes or "hold" in phases_brakes


def test_differential_rover_never_strafes_in_the_scenarios(scenarios):
    _module, results = scenarios
    for r in results.values():
        assert all(row["left_x"] == 0.0 for row in r["timeline"])
