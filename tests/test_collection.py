"""Pass selection, contact evidence and geometry under the team profile."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from frc_perception.collection import (
    CollectionConfig,
    Sweeps,
    footprint_fits,
    wall_pose,
)
from frc_perception.config import load_config
from frc_perception.field_geometry import bounds_only
from frc_perception.navgrid import load_navgrid
from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.types import (
    LocalizationSource,
    ObjectRole,
    Pose2d,
    PoseEstimate,
    Track,
)


def fuel(i, x, y, seen=0.0):
    return Track(
        i,
        "fuel",
        ObjectRole.GAME_PIECE,
        x,
        y,
        confidence=0.9,
        last_seen=seen,
        hit_count=4,
    )


def estimate(x=6.0, y=3.8, theta=0.0, valid=True):
    return PoseEstimate(
        pose=Pose2d(x, y, theta),
        valid=valid,
        quality=1.0,
        source=LocalizationSource.EXTERNAL,
        timestamp=0.0,
    )


def navigator():
    cfg = load_config("frc_7447").navigation
    cfg.collection.enabled = True
    field = bounds_only(16.541, 8.069)
    field.navgrid = load_navgrid(
        str(Path(__file__).parent / "fixtures/7447-reviewed-grid.json")
    )
    return PlanningNavigator(cfg, field)


def test_default_off():
    assert not load_config("frc_7447").navigation.collection.enabled


def test_line_continues_past_contacts_and_keeps_goal():
    nav = navigator()
    line = [fuel(i, 7.4 + i * 0.45, 3.8) for i in range(5)]
    cmd = nav.plan(estimate(), line, [], 0.0)
    assert not cmd.hard_stop and nav.active.target.x > line[-1].x
    target = nav.active.target
    assert target.sweep["strategy"] == "line"
    nav.plan(estimate(6.2), line[1:], [], 0.1)
    assert nav.active.target.x == target.x
    nav.plan(estimate(6.2, valid=False), line, [], 0.2)
    assert nav.active is None


def test_single_track_is_not_kept_indefinitely():
    nav = navigator()
    nav.plan(estimate(), [fuel(1, 8.0, 3.8)], [], 0.0)
    nav.plan(estimate(7.0), [], [], 0.3)
    assert nav.active
    nav.plan(estimate(7.0), [], [], 2.0)
    assert not nav.pursuing_fuel


def test_cooldown_requires_forward_intake_crossing():
    memory = Sweeps(CollectionConfig())
    active = {"hits": [(1, 8.0, 4.0), (2, 8.0, 4.8)]}
    memory.update_contacts(Pose2d(7.5, 4.0, 0.0), 0.0, active)
    memory.update_contacts(Pose2d(7.5, 4.1, 0.0), 0.05, active)
    assert not memory.cooldown
    memory.update_contacts(Pose2d(7.65, 4.1, 0.0), 0.1, active)
    assert set(memory.cooldown) == {1}
    memory.update_contacts(Pose2d(7.65, 4.1, 0.0), 2.0, None)
    assert not memory.cooldown


@pytest.mark.parametrize(
    "x,y,px,py",
    [(8, 0.16, 6, 0.75), (8, 7.91, 6, 7.3), (0.16, 4, 0.75, 2), (16.38, 4, 15.8, 2)],
)
def test_wall_lip_intersects_original_piece(x, y, px, py):
    c = CollectionConfig()
    tx, ty, h = wall_pose(c, Pose2d(px, py, 0.0), fuel(1, x, y), 16.541, 8.069)
    assert footprint_fits(c, tx, ty, h, 16.541, 8.069)
    assert (
        abs((x - tx) * math.cos(h) + (y - ty) * math.sin(h) - c.front) <= c.piece_radius
    )
    assert abs((y - ty) * math.cos(h) - (x - tx) * math.sin(h)) <= c.opening / 2


def test_narrow_corner_and_rotation_clearance():
    c = CollectionConfig()
    assert not footprint_fits(c, 0.46, 0.46, math.pi / 4, 16.541, 8.069)
    assert footprint_fits(c, 0.46, 0.46, 0.0, 16.541, 8.069)
    assert not wall_pose(c, Pose2d(2, 1, 0), fuel(1, 0.16, 0.16), 16.541, 8.069)
    nav = navigator()
    assert nav._wall_leg((6, 0.74), (8, 0.72), [])
    assert not nav._wall_leg(
        (6, 0.74), (8, 0.72), [SimpleNamespace(x=7, y=1, radius_m=0.5)]
    )
    assert not nav._wall_leg((6, 0.74), (8, 0.55), [])


def test_disjoint_followup_does_not_count_the_same_piece():
    nav = navigator()
    nav.plan(estimate(), [fuel(1, 7.6, 3.4), fuel(2, 8.2, 4.7)], [], 0)
    s = nav.active.target.sweep
    assert s["next"] and s["next"] not in [row[1:] for row in s["hits"]]


def test_wall_start_partly_inside_buffer_can_only_recover_outward():
    nav = navigator()
    assert nav._wall_leg((6, 0.70), (8, 0.72), [])
    assert not nav._wall_leg((6, 0.70), (8, 0.69), [])
    assert not nav._wall_leg((6, 0.59), (8, 0.72), [])
    cmd = nav.plan(estimate(6, 0.70), [fuel(1, 8, 0.16)], [], 0.0)
    assert not cmd.hard_stop and nav.active.target.sweep["wall"]


def test_blocked_piece_checked_before_coordinate_clamping():
    from frc_perception.goal_output import GoalOutputBuilder, GoalRequest

    cfg = load_config("frc_7447")
    nav = navigator()
    b = GoalOutputBuilder(
        cfg.jetson_outputs,
        (16.541, 8.069),
        cfg.navigation.own_robot_radius_m,
        nav.geometry.navgrid,
    )
    out = b.update(GoalRequest(True, Pose2d(6, 0.7, 0), (8, 0.16)), 0)
    assert not out.valid


def test_extension_cannot_silently_exceed_rotation_envelope():
    from frc_perception.config import validate_config

    cfg = load_config("frc_7447")
    cfg.navigation.collection.enabled = True
    assert not any(i.where == "navigation.collection" for i in validate_config(cfg))
    cfg.navigation.collection.extension = 0.1
    assert any(
        i.where == "navigation.collection" and i.severity == "FAIL"
        for i in validate_config(cfg)
    )


def test_stale_or_invalid_tracks_do_not_start_passes():
    nav = navigator()
    nav.plan(estimate(), [fuel(1, 7.0, 3.8)], [], 1.0)
    assert not nav.pursuing_fuel


def test_camera_occlusion_does_not_count_as_contact():
    sweeps = Sweeps(CollectionConfig())
    active = {"hits": [(1, 8.0, 4.0)]}
    sweeps.update_contacts(Pose2d(7.0, 4.0, 0.0), 0.0, active)
    sweeps.update_contacts(Pose2d(7.0, 4.0, 0.0), 0.1, active)
    assert not sweeps.cooldown
    sweeps.update_contacts(Pose2d(8.5, 4.0, 0.0), 0.14, active)
    assert not sweeps.cooldown


def test_pose_reset_clears_pass_memory():
    nav = navigator()
    nav.plan(estimate(), [fuel(1, 7.0, 3.8)], [], 0.0)
    nav.invalidate_route("test")
    assert not nav.active and not nav.sweeps.cooldown and nav.sweeps.previous is None


def test_lookahead_charges_collection_time_before_rewarding_a_detour():
    nav = navigator()
    tracks = [fuel(0, 7.5, 3.45)]
    tracks.extend(
        fuel(1 + 3 * i + j, 8.3 + 0.23 * i, 4.1 + 0.23 * j)
        for i in range(3)
        for j in range(3)
    )
    nav.plan(estimate(), tracks, [], 0.0)
    assert nav.active.target.count >= 8


@pytest.mark.parametrize(
    "key,value",
    [("extension", math.nan), ("max_tracks", 3.5), ("opening", 1.2), ("discount", -1)],
)
def test_reject_invalid_collection_configuration(key, value):
    from frc_perception.config import validate_config

    cfg = load_config("frc_7447")
    cfg.navigation.collection.enabled = True
    setattr(cfg.navigation.collection, key, value)
    assert any(
        i.where == "navigation.collection" and i.severity == "FAIL"
        for i in validate_config(cfg)
    )


def test_adaptive_empty_region_moves_and_releases_for_fuel():
    nav = navigator()
    nav.cfg.collection.adaptive = True
    nav.plan(estimate(), [], [], 0.0)
    assert nav.active.target.key.startswith("neutral:")
    nav.plan(estimate(), [fuel(1, 7.4, 3.8, 0.1)], [], 0.1)
    assert nav.active.target.kind == "fuel_pocket"


def test_rolling_density_survives_occlusion_and_clears_on_reset():
    nav = navigator()
    nav.cfg.collection.trajectory = nav.cfg.collection.adaptive = True
    nav.plan(estimate(), [fuel(i, 7.5 + i * 0.25, 3.8) for i in range(6)], [], 0.0)
    first = nav.active.target
    assert first.sweep and first.x > 8.75
    nav.plan(estimate(), [], [], 0.1)
    assert nav.active.target.key == first.key
    nav.invalidate_route("reset")
    assert not nav.corridors.cells


def test_single_behind_is_not_a_reversal_goal():
    nav = navigator()
    nav.cfg.collection.trajectory = nav.cfg.collection.adaptive = True
    nav.plan(estimate(), [fuel(1, 5.0, 3.8)], [], 0.0)
    assert nav.active.target.kind == "search_point"


def test_wall_pass_has_exit_and_cannot_outbid_dense_area():
    nav = navigator()
    nav.cfg.collection.trajectory = nav.cfg.collection.adaptive = True
    wall = fuel(1, 8.0, 0.16)
    start = estimate(6.0, 0.70)
    exit_goal = nav.corridors.wall_exit(nav, start.pose, [wall], 0.0)
    assert exit_goal and exit_goal.x > 8.3
    assert not nav.corridors.wall_exit(nav, start.pose, [wall], 0.1)
    nav.plan(
        start,
        [wall] + [fuel(2 + i, 7.5 + 0.22 * i, 1.2 + 0.08 * i) for i in range(7)],
        [],
        0.0,
    )
    assert nav.active.target.sweep and not nav.active.target.sweep["wall"]


def test_search_bearing_is_stable_across_lateral_motion():
    nav = navigator()
    nav.cfg.collection.trajectory = nav.cfg.collection.adaptive = True
    nav.plan(estimate(), [], [], 0.0)
    first = nav.active.target
    nav.plan(estimate(6.1, 3.88), [], [], 0.1)
    assert nav.active.target.key == first.key
    assert nav.active.target.final_heading == first.final_heading


def test_density_lip_crossing_discounts_stale_exposure_but_accepts_new_evidence():
    planner = navigator().corridors
    piece = fuel(1, 6.7, 3.9)
    key = (33, 19)
    planner.update(estimate().pose, [piece], [], 0.0)
    mass = planner.cells[key][0]
    planner.update(estimate(6.1).pose, [piece], [], 0.05)
    assert planner.cells[key][0] < mass
    planner.update(estimate(6.35).pose, [piece], [], 0.1)
    assert planner.cells[key][0] < mass / 4
    planner.update(estimate(6.4).pose, [fuel(1, 6.7, 3.9, 0.15)], [], 0.15)
    assert planner.cells[key][0] == pytest.approx(mass)
    planner.update(estimate().pose, [], [], 20.0)
    assert not planner.cells


def test_density_duplicate_tracks_do_not_multiply_expected_service():
    nav = navigator()
    cfg = nav.cfg.collection
    cfg.trajectory = cfg.adaptive = True
    cfg.throughput = 0.1
    pieces = [fuel(i, 7.5, 3.9) for i in range(18)]
    passes = nav.corridors.propose(nav, estimate().pose, pieces, [], 0.0, None)
    assert passes
    assert sum(v[0] for v in nav.corridors.cells.values()) == pytest.approx(0.9)
    assert all(
        p.sweep["expected"] <= cfg.throughput * p.sweep["duration"] for p in passes
    )


def test_corridor_search_yields_to_fuel_and_invalid_pose_stops_translation():
    nav = navigator()
    nav.cfg.collection.trajectory = nav.cfg.collection.adaptive = True
    nav.plan(estimate(), [], [], 0.0)
    assert nav.active.target.kind == "search_point"
    pile = [fuel(i, 7.5 + 0.2 * i, 3.8, 0.1) for i in range(6)]
    nav.plan(estimate(), pile, [], 0.1)
    assert nav.active.target.sweep
    motion = nav.plan(estimate(valid=False), pile, [], 0.2)
    assert motion.vx_mps == motion.vy_mps == 0
    assert nav.active is None


def coverage_nav():
    nav = navigator()
    cfg = nav.cfg.collection
    cfg.trajectory = cfg.adaptive = cfg.coverage = True
    return nav


@pytest.mark.parametrize("angle", [0, 15, 30, 45, 90])
@pytest.mark.parametrize("side", [-1, 1])
def test_intake_center_on_mirrored_groups(angle, side):
    nav = coverage_nav()
    h = math.radians(angle) * side
    x, y = 8 + 1.6 * math.cos(h), 4 + 1.6 * math.sin(h)
    pile = [
        fuel(i + 1, x - i * 0.2 * math.sin(h), y + i * 0.2 * math.cos(h))
        for i in (-1, 0, 1)
    ]
    nav.plan(estimate(8, 4), pile, [], 0.0)
    a = nav.active.target
    assert a.key.startswith("coverage:")
    assert abs(math.remainder(a.final_heading - h, math.tau)) < math.radians(5)
    assert len(a.sweep["hits"]) == 3


def test_execution_feedback_matches_sent_decision_and_expires():
    from frc_perception.coverage_planner import acknowledge

    published = {100: (1.0, Pose2d(6.8, 5.76, 2.09), "lane:658")}
    sample = [100, 4, 2, 1, 6.8, 5.76, 2.09, 0.8, 0.0, 1.0]
    assert acknowledge(sample, published, 1.1)["state"] == "exhausted"
    assert not acknowledge(sample, published, 1.21)
    assert not acknowledge([99, *sample[1:]], published, 1.1)
    assert not acknowledge([*sample[:4], 7.0, *sample[5:]], published, 1.1)
    assert not acknowledge([*sample[:-1], math.nan], published, 1.1)


def test_exhausted_goal_retires_only_the_matching_pass():
    nav = coverage_nav()
    pieces = [fuel(i, 7.4 + i * 0.22, 3.8) for i in range(7)]
    nav.plan(estimate(), pieces, [], 0.0)
    original = nav.active.target
    nav.execution_update({"key": "older", "state": "exhausted"}, 0.1)
    assert nav.active.target is original
    nav.execution_update({"key": original.key, "state": "short"}, 0.1)
    assert nav.active.target is original
    nav.execution_update({"key": original.key, "state": "exhausted"}, 0.15)
    assert nav.active is None
    nav.plan(estimate(), pieces, [], 0.16)
    assert (
        nav.active is None
        or math.hypot(
            nav.active.target.x - original.x, nav.active.target.y - original.y
        )
        >= nav.cfg.collection.opening / 2
    )
    assert nav.corridors.cells


@pytest.mark.parametrize("side", [-1, 1])
def test_lateral_velocity_compensated_for_during_approach(side):
    nav = coverage_nav()
    points = [fuel(i, 7.8 + i * 0.16, 3.8) for i in range(6)]
    nav.cfg.collection.alignment_lag_s = 0.18
    start = estimate()
    start.velocity_field = (1.0, side * 1.0)
    nav.plan(start, points, [], 0.0)
    assert nav.active.target.final_heading * side < 0


def test_remaining_strip_stays_available_after_sweep():
    nav = coverage_nav()
    points = [fuel(i, 7.0 + i * 0.22, 3.8) for i in range(5)]
    points.extend(fuel(i + 10, 7.0 + i * 0.22, 4.6) for i in range(5))
    for j in range(17):
        nav.corridors.update(
            estimate(6.0 + j * 0.1).pose, points if j == 0 else [], [], j * 0.05
        )
    left = sum(v for (_, y), (v, _) in nav.corridors.cells.items() if y >= 22)
    right = sum(v for (_, y), (v, _) in nav.corridors.cells.items() if y <= 20)
    assert left > 2 * right


@pytest.mark.parametrize("expired", [False, True])
def test_adjacent_return_preview_has_no_duplicate_cell_credit(monkeypatch, expired):
    # Isolate preview correctness and the fallback on a missed deadline.
    # Inject clocks only in the two planner modules, never in the scheduler.
    from types import SimpleNamespace
    from frc_perception import corridors, coverage_planner

    monkeypatch.setattr(corridors, "time", SimpleNamespace(perf_counter=lambda: 0.0))
    elapsed = 1.0 if expired else 0.001
    monkeypatch.setattr(coverage_planner, "time", SimpleNamespace(perf_counter=lambda: elapsed))
    nav = coverage_nav()
    nav.cfg.collection.sequence_s = 5.0
    points = [fuel(i, 7.4 + i * 0.2, 3.8) for i in range(6)]
    points.extend(fuel(i + 10, 7.4 + i * 0.2, 4.7) for i in range(6))
    nav.plan(estimate(), points, [], 0.0)
    a = nav.active.target.sweep
    if expired:
        assert nav.corridors.trace["budget_hit"]
        assert not a["future"]
        assert a["sequence_yield"] > 0
    else:
        assert a["future"]
    assert a["sequence_s"] <= 5.0
    assert a["sequence_yield"] <= sum(v for v, t in nav.corridors.cells.values())


def test_stale_wall_tracks_cannot_restart_missed_approach():
    nav = coverage_nav()
    robot = estimate(6.0, 0.7)
    missed = fuel(1, 8.0, 0.16)
    assert nav.corridors.wall_exit(nav, robot.pose, [missed], 0.0)
    assert not nav.corridors.wall_exit(nav, robot.pose, [missed], 7.0)
    assert nav.corridors.wall_exit(nav, robot.pose, [fuel(2, 8.0, 0.16, 7.0)], 7.0)


@pytest.mark.parametrize("x,y", [(0.16, 0.16), (8.0, 0.01), (12.0, 0.16)])
def test_wall_without_valid_contact_and_exit_is_skipped(x, y):
    nav = coverage_nav()
    assert (
        nav.corridors.wall_exit(nav, estimate(6.0, 0.7).pose, [fuel(1, x, y)], 0.0)
        is None
    )


def test_recovery_strip_trims_coast_before_inflated_grid_wall():
    # Recovery 211 proposed (8.36, 7.15), outside the inflated goal grid.
    nav = coverage_nav()
    start = estimate(7.87, 3.0, 1.45)
    pieces = [fuel(i, 8.2 + i * 0.1, 6.5) for i in range(4)]
    nav.plan(start, pieces, [], 0.0)
    assert nav.active is not None
    target = nav.active.target
    assert target.sweep and 6.5 < target.y < 7.05
    assert nav.planner.plan((7.87, 3.0), (target.x, target.y)).ok


def test_oblique_wall_pass_releases_by_translation_progress_not_heading():
    nav = coverage_nav()
    nav.plan(estimate(6.0, 0.70), [fuel(1, 8.0, 0.16)], [], 0.0)
    first = nav.active.target
    assert first.sweep["wall"]
    # Actual 31 replay at 1.83s. The lip has not reached the ball yet.
    nav.plan(estimate(7.68, 0.68, -0.88), [], [], 1.83)
    assert nav.active.target.key == first.key
    nav.plan(estimate(8.54, 0.73, -0.92), [], [], 2.60)
    assert nav.active is None or nav.active.target.key != first.key


@pytest.mark.parametrize("side", [-1, 1])
def test_swerve_has_heading_preserving_offset_pass(side):
    from frc_perception.coverage_planner import evaluate
    import numpy as np
    nav = coverage_nav()
    nav.cfg.collection.swerve = True
    xy = np.array([[7.7, 8, 8.3], [3.8 + side*.45]*3])
    choices = evaluate(nav, (6., 3.8), 0., (1.,0.), xy, np.ones(3), None, 4.5, 20, True)
    assert any(abs(c["heading"]) < 1e-5 and side*(c["end"][1]-3.8) > .4 for c in choices)


def test_swerve_rigid_body_and_combined_module_limit():
    from frc_perception.swerve import lip_velocity, module_peak, safe_speed
    cfg = CollectionConfig()
    assert lip_velocity(2, .5, 1, .43, .4) == pytest.approx((1.6, .93))
    assert lip_velocity(0, 2, 0, .43, 0)[0] == 0
    assert module_peak(cfg, 4., 0., 5.) > cfg.module_limit
    speed = safe_speed(cfg, 4., 5.)
    assert 0 < speed < 4
    assert module_peak(cfg, speed, 0., 5.) <= cfg.module_limit + 1e-8


def test_blocked_forward_corridor_has_lateral_options_only_with_clearance():
    from frc_perception.swerve import traffic_options
    from frc_perception.planning_navigator import Candidate
    nav = coverage_nav()
    pose = estimate().pose
    ahead = Candidate("straight", "search_point", 9., 3.8)
    obstacle = Track(8, "robot", ObjectRole.UNKNOWN, 7.95, 3.8, last_seen=1.)
    alternate = traffic_options(nav, pose, [ahead], [obstacle], 1.)
    assert alternate and all(c.key.startswith("bypass:") for c in alternate)
    assert all(abs(c.y-3.8) > 1. for c in alternate)
    obstacle.x = 6.3
    assert traffic_options(nav, pose, [ahead], [obstacle], 1.) == [ahead]


def test_camera_coverage_age_is_directional_and_cleared_on_epoch():
    from frc_perception.swerve import observe_regions
    from dataclasses import replace
    nav = coverage_nav()
    nav.cfg.collection.search_regions = ((9., 3.8), (6., 3.8))
    cam = load_config('frc_7447').cameras[0]
    pose = estimate(7.5,3.8).pose
    observe_regions(nav, cam, pose, 4.)
    observe_regions(nav, cam, pose, 3.)
    assert nav.search_seen == {0: 4.}
    observe_regions(nav, replace(cam,yaw_deg=180.), pose, 5.)
    assert nav.search_seen == {0: 4., 1: 5.}
    nav.invalidate_route("epoch changed")
    assert not nav.search_seen


@pytest.mark.parametrize('side',[-1,1])
def test_diagonal_lip_contact_matches_field_geometry(side):
    import numpy as np
    from frc_perception.swerve import intake_rays
    cfg = CollectionConfig(swerve=True)
    angle = side*.45
    x = 1.6*math.cos(angle)+cfg.front
    y = 1.6*math.sin(angle)+.1*side
    p,h,c,s,u,v = intake_rays(cfg,np.array([angle]),0.,np.array([x]),np.array([y]),0.,0.,0.)
    assert h[-1] == 0.
    assert u[-1,0]-cfg.front == pytest.approx(1.6)
    assert v[-1,0] == pytest.approx(.1*side)


def test_turning_lip_does_not_deplete_retreating_edge():
    nav = coverage_nav()
    cfg = nav.cfg.collection
    cfg.refine = cfg.swerve = True
    cfg.density_cell_m = .02
    policy = nav.corridors
    policy.cells = {(320, 185): (1.,0.), (320, 215): (1.,0.)}
    policy.previous = estimate(5.96,4.,-.2).pose, 0.
    policy.update(estimate(6.,4.).pose, [], [], .1)
    assert policy.cells[320,185][0] < .2
    assert policy.cells[320,215][0] > .9
