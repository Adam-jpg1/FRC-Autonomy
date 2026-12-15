"""Phase 2C: unseen space is not empty.

Reproduction of the Phase 1 failure mode: the motion reference requested
~3 m/s with travel almost opposite the only (front) camera.  Nothing behind
the robot had been observed, so no speed above a creep is justified there.
"""
import math

import pytest

from frc_perception.config import VisibilityConfig
from frc_perception.visibility import (
    CameraCone, VisibilityMap, camera_cones, coverage_gaps, stopping_cap)

HL, HW = 0.43, 0.42


def _map():
    return VisibilityMap(16.54, 8.07, VisibilityConfig())


def _front_cam(x, y, heading, near=0.41):
    # 0.41 m: nearest visible bumper top for the 0.5 m / 15 deg placeholder mount.
    return CameraCone(x + 0.4 * math.cos(heading), y + 0.4 * math.sin(heading), heading,
                      math.radians(70), near, 5.0, "front")


def _drive(vis, x0, y, h, x1, t0=0.0, dt=0.05, speed=1.0):
    """Observe while driving from x0 to x1 along +x (heading h); returns (x, t)."""
    x, t = x0, t0
    while x < x1:
        vis.observe([_front_cam(x, y, h)], t)
        x += speed * dt
        t += dt
    return x, t


def test_stopping_cap_solves_latency_plus_braking():
    v = stopping_cap(2.0, 2.0, 0.12)
    assert v * 0.12 + v * v / 4.0 == pytest.approx(2.0)
    assert stopping_cap(0.0, 2.0, 0.12) == 0.0


def test_backwards_travel_into_unobserved_space_is_capped():
    vis = _map()
    x, y, h = 6.0, 3.8, -2.0  # facing roughly -x/-y
    for k in range(10):
        vis.observe([_front_cam(x, y, h)], 0.05 * k)
    # Travel at +1.95 rad (the Phase 1 parked-blocker case): ~opposite to heading.
    vx, vy = 3.0 * math.cos(1.95), 3.0 * math.sin(1.95)
    cap = vis.speed_cap(x, y, vx, vy, HL, HW, h, 0.5)
    assert cap.limited
    assert cap.cap_mps <= VisibilityConfig().min_cap_mps + 1e-9
    assert "visibility" in cap.reason


def test_forward_travel_into_observed_space_is_not_capped():
    vis = _map()
    x, t = _drive(vis, 4.0, 3.8, 0.0, 6.0)
    cap = vis.speed_cap(x, 3.8, 2.5, 0.0, HL, HW, 0.0, t)
    assert not cap.limited and cap.cap_mps == pytest.approx(2.5)


def test_standstill_start_creeps_until_it_has_looked_then_recovers():
    """No history at all: the front-corner blind wedges of a 70 deg camera can
    hide a rotated robot touching our bumper, so the start is a creep.  Moving
    forward reveals the space ahead and the cap lifts (no self-sustaining creep)."""
    vis = _map()
    vis.observe([_front_cam(6.0, 3.8, 0.0)], 0.0)
    first = vis.speed_cap(6.0, 3.8, 2.5, 0.0, HL, HW, 0.0, 0.0)
    assert first.limited and first.cap_mps == pytest.approx(VisibilityConfig().min_cap_mps)
    x, t = _drive(vis, 6.0, 3.8, 0.0, 7.2, speed=VisibilityConfig().min_cap_mps)
    later = vis.speed_cap(x, 3.8, 2.5, 0.0, HL, HW, 0.0, t)
    assert later.cap_mps > 1.5


def test_strafe_uses_travel_direction_not_heading():
    vis = _map()
    x, t = _drive(vis, 4.0, 3.8, 0.0, 6.0)
    assert not vis.speed_cap(x, 3.8, 2.5, 0.0, HL, HW, 0.0, t).limited
    cap = vis.speed_cap(x, 3.8, 0.0, 2.5, HL, HW, 0.0, t)  # pure left strafe
    assert cap.limited


def test_rear_camera_removes_the_rear_limit():
    vis = _map()
    y, h = 3.8, 0.0
    x, t = 8.0, 0.0
    while x > 6.0:  # reversing with a rear camera
        vis.observe([_front_cam(x, y, h), CameraCone(x - 0.4, y, math.pi, math.radians(90), 0.41, 5.0, "rear")], t)
        x -= 0.05
        t += 0.05
    assert not vis.speed_cap(x, y, -2.5, 0.0, HL, HW, h, t).limited
    # Same history without the rear camera: capped.
    vis2 = _map()
    x, t = 8.0, 0.0
    while x > 6.0:
        vis2.observe([_front_cam(x, y, h)], t)
        x -= 0.05
        t += 0.05
    assert vis2.speed_cap(x, y, -2.5, 0.0, HL, HW, h, t).limited


def test_evidence_expires():
    vis = _map()
    x, t = _drive(vis, 4.0, 3.8, 0.0, 6.0)
    assert not vis.speed_cap(x, 3.8, 2.0, 0.0, HL, HW, 0.0, t).limited
    late = t + VisibilityConfig().fresh_s + 0.5
    assert vis.speed_cap(x, 3.8, 2.0, 0.0, HL, HW, 0.0, late).limited  # older than fresh_s


def test_space_behind_a_robot_is_occluded():
    vis = _map()
    x, y, h = 4.0, 3.8, 0.0
    vis.observe([_front_cam(x, y, h)], 0.0, occluders=[(6.0, 3.8, 0.6)])
    assert vis.age_at(5.2, 3.8, 0.0) == 0.0       # in front of it: seen
    assert math.isinf(vis.age_at(7.4, 3.8, 0.0))  # behind it: never seen
    assert vis.age_at(7.4, 5.4, 0.0) == 0.0       # beside its shadow: seen


def test_small_unseen_patch_does_not_force_a_stop():
    """A shadow too small to hide a robot (behind a 0.3 m object) limits nothing."""
    vis = _map()
    x, t = _drive(vis, 2.0, 3.8, 0.0, 4.0)
    vis.observe([_front_cam(x, 3.8, 0.0)], t, occluders=[(7.0, 3.8, 0.15)])
    cap = vis.speed_cap(x, 3.8, 3.0, 0.0, HL, HW, 0.0, t)
    assert cap.cap_mps >= 1.5


def test_clear_forgets_everything():
    vis = _map()
    vis.observe([_front_cam(6.0, 3.8, 0.0)], 0.0)
    vis.clear()
    assert math.isinf(vis.age_at(7.0, 3.8, 0.0))


def test_coverage_gaps_front_only_and_front_rear():
    gaps = coverage_gaps([(0.0, 70.0)])
    assert len(gaps) == 1 and gaps[0][1] - gaps[0][0] == pytest.approx(290.0, abs=1.0)
    gaps = coverage_gaps([(0.0, 90.0), (180.0, 90.0)])
    # Two side blind spots of 90 deg each.
    assert len(gaps) == 2 and all(b - a == pytest.approx(90.0, abs=1.0) for a, b in gaps)
    assert coverage_gaps([(0.0, 150.0), (180.0, 150.0)]) and \
        all(b - a == pytest.approx(30.0, abs=1.0) for a, b in coverage_gaps([(0.0, 150.0), (180.0, 150.0)]))


def test_camera_cones_from_config_compute_near_range():
    from frc_perception.config import CameraConfig
    from frc_perception.types import Pose2d
    cam = CameraConfig(name="front", mount_x_m=0.4, mount_z_m=0.5, pitch_deg=15.0, yaw_deg=0.0,
                       roll_deg=0.0, horizontal_fov_deg=70.0, width=1280, height=800)
    cone, = camera_cones([cam], Pose2d(5.0, 4.0, 0.0), 5.0)
    vfov = 2 * math.atan(math.tan(math.radians(35)) * 800 / 1280)
    assert cone.min_range_m == pytest.approx(0.5 / math.tan(math.radians(15) + vfov / 2))
    assert cone.x == pytest.approx(5.4)


def test_app_applies_the_cap_to_the_final_command():
    """End to end: the app lowers a rear-first command it cannot see."""
    from frc_perception.app import PerceptionApp
    from frc_perception.config import AppConfig, CameraConfig, NetworkTablesConfig
    from frc_perception.sim import ScriptedNT
    from frc_perception.types import DesiredMotion, PoseEstimate, Pose2d

    cfg = AppConfig(networktables=NetworkTablesConfig(server_override="127.0.0.1"))
    cfg.cameras = [CameraConfig(name="cam0", enabled=False)]
    cfg.logging.decision_log_enabled = False
    cfg.navigation.allow_unverified_geometry = True
    app = PerceptionApp(cfg, nt=ScriptedNT())
    assert app.visibility is not None
    from frc_perception.types import LocalizationSource
    pose = PoseEstimate(pose=Pose2d(6.0, 3.8, 0.0), valid=True, timestamp=1.0,
                        source=LocalizationSource.EXTERNAL)
    out = app._limit_by_visibility(DesiredMotion(vx_mps=-3.0, vy_mps=0.0, reason="drive"), pose, 1.0)
    assert math.hypot(out.vx_mps, out.vy_mps) <= cfg.visibility.min_cap_mps + 1e-9
    assert app._reference_speed_cap(3.5) <= cfg.visibility.min_cap_mps + 1e-9
    # A stop stays a stop; rotation untouched.
    stop = DesiredMotion.stopped("x")
    assert app._limit_by_visibility(stop, pose, 1.0) is stop
