"""Moving search with one front camera: scan around the travel direction.

Live evidence (Phase 2 report 6a, wide seed 75): while "searching while
moving", the rover spun continuously at the search rate, so for long
stretches it translated backwards into space its only camera had never
seen.  The unseen-space cap then held it at the 0.35 m/s floor.

``search_moving_mode = "scan"`` sweeps the heading back and forth within
``search_scan_amplitude_deg`` of the travel direction instead: the cameras
still sweep a wider sector than a fixed heading, and the travel direction
stays inside a front camera's view.  "spin" keeps the old behaviour.
"""

import math

import pytest

from frc_perception.config import validate_config, load_config
from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.types import Pose2d

from tests.test_planner import FRC, SimNav, pose_est


def _drive(nav, x, y, theta, cycles=150, dt=0.02):
    """Integrate the navigator's own command (ideal plant)."""
    trace = []
    t = 0.0
    for _ in range(cycles):
        m = nav.plan(pose_est(x, y, theta, t), [], [], t)
        vx, vy = m.vx_mps, m.vy_mps
        if not m.field_relative:
            c, s = math.cos(theta), math.sin(theta)
            vx, vy = c * vx - s * vy, s * vx + c * vy
        trace.append((t, x, y, theta, vx, vy, m.omega_radps))
        x, y, theta = x + vx * dt, y + vy * dt, theta + m.omega_radps * dt
        t += dt
    return trace


def _offsets(trace):
    out = []
    for t, x, y, th, vx, vy, w in trace:
        if math.hypot(vx, vy) > 0.2:
            out.append(math.degrees(math.remainder(th - math.atan2(vy, vx), math.tau)))
    return out


def test_scan_keeps_travel_within_the_scan_band_and_sweeps_both_ways():
    cfg = SimNav(search_point_field=(12.0, 4.0), search_moving_mode="scan",
                 search_scan_amplitude_deg=25.0)
    nav = PlanningNavigator(cfg, FRC)
    offsets = _offsets(_drive(nav, 3.0, 4.0, 0.0))
    assert len(offsets) > 50
    # Travel never leaves the band (one cycle of rate-limited overshoot allowed).
    assert max(abs(o) for o in offsets) <= 25.0 + math.degrees(cfg.search_rotation_radps * 0.02) + 1.0
    # It actually scans: both sides of the travel direction are visited.
    assert max(offsets) > 15.0 and min(offsets) < -15.0


def test_scan_turns_toward_travel_first_when_facing_away():
    cfg = SimNav(search_point_field=(12.0, 4.0), search_moving_mode="scan",
                 search_scan_amplitude_deg=25.0)
    nav = PlanningNavigator(cfg, FRC)
    trace = _drive(nav, 3.0, 4.0, math.pi, cycles=200)   # facing away from the search point
    offsets = _offsets(trace)
    first_in = next(i for i, o in enumerate(offsets) if abs(o) <= 26.0)
    assert all(abs(o) <= 27.0 for o in offsets[first_in:])


def test_spin_mode_is_unchanged():
    cfg = SimNav(search_point_field=(12.0, 4.0), search_moving_mode="spin")
    nav = PlanningNavigator(cfg, FRC)
    m = nav.plan(pose_est(3.0, 4.0, 0.0), [], [], 0.0)
    assert m.omega_radps == pytest.approx(cfg.search_rotation_radps)


def test_unknown_mode_fails_validation():
    cfg = load_config("frc_7447")
    cfg.navigation.search_moving_mode = "wobble"
    problems = validate_config(cfg)
    assert any("search_moving_mode" in p.where and p.severity == "FAIL" for p in problems)
