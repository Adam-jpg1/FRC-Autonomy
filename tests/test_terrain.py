"""Terrain-aware crossing of a bump (speed versus distance).

Footprint convention (the planner's): a circle of radius
``own_robot_radius_m`` around the robot centre.  For a robot driving +x:
front = x + r, rear = x - r.  The ramp occupies ramp_x0 <= x <= ramp_x1.

Requirements checked on a closed-loop simulated differential rover:
* it is already at or below the measured crossing limit when its FRONT
  reaches the ramp (slowdown happens before contact);
* it stays at or below the limit until its REAR clears the ramp;
* it is faster than the limit both before slowing and after clearing (so
  the limit is local, not a global speed cut);
* with no measured crossing limit the bump is impassable: the planner
  routes around a partial bump and stops with ``no_route`` when the bump
  spans the field.

Simulation only: the plant is ``sim.RobotPlant``; real crossing speeds must
be measured on the robot (``navigation.terrain_crossing_speed_mps``).
"""

import math

from frc_perception.config import load_config
from frc_perception.field_geometry import NamedPose, parse_field_geometry
from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.sim import RobotPlant
from frc_perception.types import LocalizationSource, Pose2d, PoseEstimate
from frc_perception.virtual_controller import VirtualController

RAMP_X0, RAMP_X1 = 6.0, 6.6
LIMIT = 0.30


def bump_field(y_min=0.0, y_max=4.0):
    return parse_field_geometry({
        "schema": "frc-field-geometry/1", "id": "test-bump", "verified": True,
        "field": {"length_m": 12.0, "width_m": 4.0},
        "terrain": [{"name": "bump", "kind": "bump", "type": "rect",
                     "x_min": RAMP_X0, "y_min": y_min, "x_max": RAMP_X1, "y_max": y_max}],
    })


def crossing_run(limits, geometry=None, cycles=1500):
    cfg = load_config("rover_mono")
    cfg.navigation.terrain_crossing_speed_mps = dict(limits)
    cfg.controller.enabled = True  # in memory only: simulated plant
    nav = PlanningNavigator(cfg.navigation, geometry or bump_field())
    nav.set_goal(NamedPose("goal", 10.0, 2.0, None, 0.15))
    controller = VirtualController(cfg.controller)
    plant = RobotPlant("differential", 1.0, 2.0, 0.0, max_accel_mps2=2.0, max_alpha_radps2=6.0)
    r = cfg.navigation.own_robot_radius_m
    samples, t, motion = [], 0.0, None
    for i in range(cycles):
        estimate = PoseEstimate(Pose2d(plant.x, plant.y, plant.theta), True,
                                LocalizationSource.ODOMETRY_ONLY, t, odometry_fresh=True, quality=0.5)
        motion = nav.plan(estimate, [], [], t)
        state = controller.update(motion, plant.theta, t, True, i)
        plant.step((state.left_x, state.left_y, state.right_x), cfg.controller, 0.02)
        samples.append({
            "t": t, "x": plant.x, "y": plant.y, "front": plant.x + r, "rear": plant.x - r,
            "speed": math.hypot(plant.vx, plant.vy), "commanded": abs(motion.vx_mps),
            "terrain": nav.last_decision.get("terrain"),
        })
        t += 0.02
        if motion.stop_reason in ("arrived", "no_route"):
            break
    return samples, motion, nav, r


def test_slows_before_front_reaches_ramp_and_holds_until_rear_clears():
    samples, motion, _nav, r = crossing_run({"bump": LIMIT})
    assert motion.stop_reason == "arrived"
    tol = 0.02
    on_ramp = [s for s in samples if s["front"] >= RAMP_X0 and s["rear"] <= RAMP_X1]
    assert on_ramp, "never crossed the ramp"
    # 1) at the first sample with the front on the ramp, already at the limit
    assert on_ramp[0]["speed"] <= LIMIT + tol, on_ramp[0]
    # 2) limited the whole time any part of the footprint is on the ramp
    worst = max(s["speed"] for s in on_ramp)
    assert worst <= LIMIT + tol, worst
    # 3) the limit is local: faster before the approach and after clearing
    before = [s["speed"] for s in samples if s["front"] < RAMP_X0 - 1.0]
    after = [s["speed"] for s in samples if s["rear"] > RAMP_X1 + 1.0]
    assert max(before) > LIMIT + 0.2 and max(after) > LIMIT + 0.2
    # 4) the slowdown started BEFORE contact (speed falls inside the approach)
    approach = [s for s in samples if RAMP_X0 - 1.0 <= s["front"] < RAMP_X0]
    assert approach[0]["speed"] > approach[-1]["speed"] + 0.15
    assert any((s["terrain"] or {}).get("state") == "approaching" for s in approach)


def test_unmeasured_bump_is_impassable_full_width_means_no_route():
    samples, motion, nav, r = crossing_run({})  # no measured limit for "bump"
    assert motion.stop_reason == "no_route"
    assert max(s["front"] for s in samples) < RAMP_X0  # never touched it
    assert all(s["speed"] < 1e-6 for s in samples[-5:])


def test_unmeasured_partial_bump_is_routed_around():
    # Leaves a 2.4 m gap at y > 1.6 (wide enough for footprint + margins).
    geometry = bump_field(y_min=0.0, y_max=1.6)
    samples, motion, nav, r = crossing_run({"bump": None}, geometry)
    assert motion.stop_reason == "arrived"
    # The footprint never overlaps the bump.
    for s in samples:
        assert float(geometry.terrain[0].distance(s["x"], s["y"])) >= r - 1e-6


def speed_profile_table(step_m: float = 0.25) -> str:
    """Speed versus front position, for a human (python -m tests.test_terrain)."""
    samples, _motion, _nav, r = crossing_run({"bump": LIMIT})
    rows = ["front_x  rear_x  speed  cap   state", "-------  ------  -----  ----  -----------"]
    next_x = samples[0]["front"]
    for s in samples:
        if s["front"] >= next_x:
            terrain = s["terrain"] or {}
            cap = terrain.get("cap_mps")
            on = RAMP_X0 <= s["front"] and s["rear"] <= RAMP_X1
            rows.append(f"{s['front']:7.2f}  {s['rear']:6.2f}  {s['speed']:5.2f}  "
                        f"{'' if cap is None else f'{cap:4.2f}':4}  "
                        f"{'ON RAMP' if on else terrain.get('state', '')}")
            next_x += step_m
    return "\n".join(rows)


if __name__ == "__main__":
    print(f"ramp {RAMP_X0}..{RAMP_X1} m, crossing limit {LIMIT} m/s (SIMULATED plant)")
    print(speed_profile_table())


# ---------------------------------------------------------------------------
# Stress-suite finding (terrain versus time, a5251f2): a mapped bump with a
# measured crossing limit was costed like flat floor, so the planner always
# took the bump, even when crossing it at 0.2 m/s is slower than a flat
# detour.  Route choice must use travel TIME on terrain, not distance.

def two_route_field():
    # Divider at x 5.4-6.6 above y 2.3; the bump fills the gap below it,
    # so "short" = straight over the bump, "long" = up and over the divider.
    return parse_field_geometry({
        "schema": "frc-field-geometry/1", "id": "test-two-routes", "verified": True,
        "field": {"length_m": 12.0, "width_m": 6.0},
        "obstacles": [{"name": "divider", "type": "rect", "x_min": 5.4, "y_min": 2.3, "x_max": 6.6, "y_max": 3.0}],
        "terrain": [{"name": "bump", "kind": "bump", "type": "rect",
                     "x_min": 5.6, "y_min": 0.0, "x_max": 6.4, "y_max": 2.3}],
    })


def _route(limit):
    cfg = load_config("rover_mono")
    cfg.navigation.terrain_crossing_speed_mps = {"bump": limit}
    nav = PlanningNavigator(cfg.navigation, two_route_field())
    res = nav.planner.plan((1.0, 1.15), (11.0, 1.15))
    assert res.ok, res.reason
    over_bump = any(float(nav.geometry.terrain[0].distance(x, y)) <= 0.0
                    for (ax, ay), (bx, by) in zip(res.path, res.path[1:])
                    for x, y in [(ax + (bx - ax) * k / 20, ay + (by - ay) * k / 20) for k in range(21)])
    return ("bump" if over_bump else "flat"), res


def test_slow_bump_loses_to_a_faster_flat_detour():
    # 0.8 m footprint crossing at 0.1 m/s takes ~16 s; the flat detour is a
    # few metres longer at 0.8 m/s.
    assert _route(0.1)[0] == "flat"


def test_fast_enough_bump_is_still_used():
    assert _route(0.6)[0] == "bump"


def test_route_choice_flips_once_as_the_limit_rises():
    kinds = [_route(v)[0] for v in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8)]
    assert kinds[0] == "flat" and kinds[-1] == "bump"
    flips = sum(1 for a, b in zip(kinds, kinds[1:]) if a != b)
    assert flips == 1, kinds


def test_unavoidable_strip_cost_reduces_expansions_without_changing_optimum():
    cfg = load_config("rover_mono")
    cfg.navigation.terrain_crossing_speed_mps = {"bump": LIMIT}
    planner = PlanningNavigator(cfg.navigation, bump_field()).planner
    for start, goal in [((1., 2.), (10., 2.)), ((10., 2.), (1., 2.))]:
        bounds = planner._strip_cost
        fast = planner.plan(start, goal)
        planner._strip_cost = None
        reference = planner.plan(start, goal)
        planner._strip_cost = bounds
        assert fast.ok and reference.ok
        assert fast.path == reference.path
        assert fast.expansions < reference.expansions
    partial = PlanningNavigator(cfg.navigation, bump_field(0., 1.)).planner
    assert partial._strip_cost is None
