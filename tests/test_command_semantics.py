"""Final drive command semantics: what is PUBLISHED, cycle by cycle.

Regression for the reported bug: a controller driving at left_y=-0.85
published -0.79 on the first invalid-pose cycle 20 ms later because the
slew limiter retained the old output.  These tests run the ENABLED
controller in memory (no network) and assert the published axes -- not
just the desired velocity.
"""

import math

import pytest

from frc_perception.config import ControllerConfig, NavigationConfig
from frc_perception.navigation import Navigator
from frc_perception.receiver_sim import ReceiverConfig, ReceiverSim
from frc_perception.types import DesiredMotion, LocalizationSource, Pose2d, PoseEstimate
from frc_perception.virtual_controller import VirtualController

DT = 0.02


def shipped_polarity() -> ControllerConfig:
    """The shipped defaults (inverted Y, 0.85 limit, 3.0/s slew), enabled."""
    return ControllerConfig(enabled=True)


def drive(vx=2.0, vy=0.0, omega=0.0, stamp=None):
    return DesiredMotion(vx, vy, omega, reason="drive", stamp=stamp)


def pose(valid, t):
    return PoseEstimate(
        Pose2d(3.0, 4.0, 0.0), valid,
        LocalizationSource.ODOMETRY_TAG_CORRECTED if valid else LocalizationSource.NONE,
        t, invalid_reason="" if valid else "odometry stale",
    )


def run_to_steady(controller, motion_fn, t, cycles=60):
    state = None
    for _ in range(cycles):
        t += DT
        state = controller.update(motion_fn(t), 0.0, t, True)
    return state, t


def test_reported_bug_first_invalid_cycle_publishes_zero_translation():
    controller = VirtualController(shipped_polarity())
    navigator = Navigator(NavigationConfig())
    state, t = run_to_steady(controller, lambda t: drive(stamp=t), 0.0)
    assert state.left_y == pytest.approx(-0.85)

    t += DT
    motion = navigator.plan(pose(False, t), [], [], t)
    assert motion.translation_inhibited and motion.vx_mps == 0.0
    state = controller.update(motion, 0.0, t, False)
    # BEFORE the fix this was -0.79.
    assert state.left_y == 0.0 and state.left_x == 0.0
    assert state.enabled is True
    assert controller.last_status.semantic == "translation_inhibited"
    assert set(controller.last_status.cleared_axes) == {"left_x", "left_y"}


def test_search_rotation_keeps_its_slew_limit_while_translation_is_inhibited():
    cfg = shipped_polarity()
    controller = VirtualController(cfg)
    navigator = Navigator(NavigationConfig(search_rotation_radps=1.0))
    _, t = run_to_steady(controller, lambda t: drive(stamp=t), 0.0)
    t += DT
    state = controller.update(navigator.plan(pose(False, t), [], [], t), 0.0, t, False)
    # 1.0 rad/s of 3.0 full scale, inverted: target -0.333; one 20 ms step of
    # 3.0/s slew is 0.06.
    assert state.right_x == pytest.approx(-0.06)


def test_rotation_suppressed_too_when_search_rotation_is_disallowed():
    controller = VirtualController(shipped_polarity())
    navigator = Navigator(NavigationConfig(allow_search_rotation_when_pose_invalid=False))
    _, t = run_to_steady(controller, lambda t: drive(stamp=t), 0.0)
    t += DT
    state = controller.update(navigator.plan(pose(False, t), [], [], t), 0.0, t, False)
    assert (state.left_x, state.left_y) == (0.0, 0.0)
    assert state.right_x == 0.0


def test_recovery_after_invalid_ramps_from_zero_under_normal_slew():
    controller = VirtualController(shipped_polarity())
    navigator = Navigator(NavigationConfig())
    _, t = run_to_steady(controller, lambda t: drive(stamp=t), 0.0)
    for _ in range(3):
        t += DT
        controller.update(navigator.plan(pose(False, t), [], [], t), 0.0, t, False)
    t += DT
    state = controller.update(drive(stamp=t), 0.0, t, True)
    assert state.left_y == pytest.approx(-0.06)  # one slew step from zero, not a jump
    state, t = run_to_steady(controller, lambda t: drive(stamp=t), t, cycles=30)
    assert state.left_y == pytest.approx(-0.85)


def test_ordinary_deceleration_is_still_slew_limited():
    controller = VirtualController(shipped_polarity())
    _, t = run_to_steady(controller, lambda t: drive(stamp=t), 0.0)
    t += DT
    state = controller.update(drive(vx=0.0, stamp=t), 0.0, t, True)
    assert state.left_y == pytest.approx(-0.79)  # ordinary driving keeps the limit
    assert controller.last_status.semantic == "drive"


def test_planner_failure_is_a_hard_stop_on_every_axis():
    controller = VirtualController(shipped_polarity())
    _, t = run_to_steady(controller, lambda t: drive(vx=2.0, omega=2.0, stamp=t), 0.0)
    t += DT
    state = controller.update(
        DesiredMotion.stopped("navigation stage failed", "planner_failure"), 0.0, t, True
    )
    assert (state.left_x, state.left_y, state.right_x) == (0.0, 0.0, 0.0)
    assert state.enabled is True  # actively commanding zero, not absent
    assert controller.last_status.semantic == "hard_stop"
    # and the next ordinary command starts from zero
    t += DT
    state = controller.update(drive(stamp=t), 0.0, t, True)
    assert state.left_y == pytest.approx(-0.06)


def test_disable_mid_drive_is_neutral_and_reenable_starts_from_zero():
    cfg = shipped_polarity()
    controller = VirtualController(cfg)
    _, t = run_to_steady(controller, lambda t: drive(stamp=t), 0.0)
    cfg.enabled = False
    t += DT
    state = controller.update(drive(stamp=t), 0.0, t, True)
    assert state.enabled is False and state.left_y == 0.0
    cfg.enabled = True
    t += DT
    state = controller.update(drive(stamp=t), 0.0, t, True)
    assert state.left_y == pytest.approx(-0.06)


def test_stale_command_is_published_as_a_hard_stop():
    controller = VirtualController(shipped_polarity())
    _, t = run_to_steady(controller, lambda t: drive(stamp=t), 0.0)
    t += DT
    old = drive(stamp=t - 0.5)  # computed from evidence half a second old
    state = controller.update(old, 0.0, t, True)
    assert (state.left_x, state.left_y, state.right_x) == (0.0, 0.0, 0.0)
    assert controller.last_status.semantic == "hard_stop"
    assert "stale command" in controller.last_status.reason


def test_status_distinguishes_requested_from_published():
    controller = VirtualController(shipped_polarity())
    controller.update(drive(vx=2.0, stamp=DT), 0.0, DT, True)  # first call: dt == 0
    t = 2 * DT
    controller.update(drive(vx=2.0, stamp=t), 0.0, t, True)
    status = controller.last_status
    assert status.requested_vx == 2.0
    assert status.published_left_y == pytest.approx(-0.06)
    assert status.applied_known is False  # only receiver feedback may set this


# ---------------------------------------------------------------------------
# Reference receiver (roboRIO side), simulated
# ---------------------------------------------------------------------------


def published(enabled=True, heartbeat=1, lx=0.1, ly=-0.5, rx=0.2):
    return {"enabled": enabled, "heartbeat": heartbeat, "left_x": lx, "left_y": ly, "right_x": rx}


def test_receiver_applies_jetson_axes_only_when_every_gate_is_open():
    receiver = ReceiverSim()
    out = receiver.update(0.0, published(), "autonomous", True)
    assert out.gate == "jetson" and out.left_y == -0.5 and out.applied_heartbeat == 1


@pytest.mark.parametrize(
    "mode,deadman,enabled,gate",
    [
        ("disabled", True, True, "robot_disabled"),
        ("teleop", True, True, "mode_blocked"),
        ("autonomous", False, True, "deadman_released"),
        ("autonomous", True, False, "jetson_disabled"),
    ],
)
def test_receiver_gates(mode, deadman, enabled, gate):
    out = ReceiverSim().update(0.0, published(enabled=enabled), mode, deadman)
    assert out.gate == gate
    assert (out.left_x, out.left_y, out.right_x) == (0.0, 0.0, 0.0)


def test_receiver_heartbeat_expiry_uses_its_own_clock_only():
    receiver = ReceiverSim(ReceiverConfig(heartbeat_timeout_s=0.15))
    receiver.update(10.0, published(heartbeat=7), "autonomous", True)
    assert receiver.update(10.1, published(heartbeat=7), "autonomous", True).gate == "jetson"
    out = receiver.update(10.2, published(heartbeat=7), "autonomous", True)
    assert out.gate == "heartbeat_expired" and out.left_y == 0.0
    # a new heartbeat reopens the gate
    assert receiver.update(10.25, published(heartbeat=8), "autonomous", True).gate == "jetson"


def test_driver_override_always_wins():
    out = ReceiverSim().update(
        0.0, published(), "autonomous", True, driver_axes=(0.0, 0.6, 0.0)
    )
    assert out.gate == "driver_override" and out.source == "driver" and out.left_y == 0.6


# ---------------------------------------------------------------------------
# The whole app, ENABLED, in memory: what is PUBLISHED on the
# VirtualController table across valid -> invalid -> recovery.
# ---------------------------------------------------------------------------

def _enabled_app():
    from frc_perception.app import PerceptionApp
    from frc_perception.config import AppConfig, CameraConfig, NetworkTablesConfig
    from frc_perception.field_geometry import NamedPose
    from frc_perception.sim import ScriptedNT

    cfg = AppConfig(networktables=NetworkTablesConfig(server_override="127.0.0.1"))
    cfg.cameras = [CameraConfig(name="cam0", enabled=False)]
    cfg.localization.require_tag_initialization = False
    cfg.logging.decision_log_enabled = False
    cfg.controller.enabled = True  # in memory only: nothing is connected
    cfg.navigation.allow_unverified_geometry = True  # simulation
    # These tests exercise command/slew semantics with NO camera at all; the
    # Phase 2 visibility cap (correctly) limits such a robot to a creep.  It
    # has its own tests in tests/test_visibility.py.
    cfg.visibility.enabled = False
    nt = ScriptedNT()
    app = PerceptionApp(cfg, nt=nt)
    app.navigator.set_goal(NamedPose("goal", 12.0, 4.0, None, 0.2))
    return app, nt


def _cycle(app, nt, t, odometry_rio_t):
    if odometry_rio_t is not None:
        nt.odometry = (3.0, 4.0, 0.0, odometry_rio_t)
    app.step(now=t)
    return nt.published_controller, nt.published_tables["VirtualControllerStatus"]


def test_app_publishes_exact_zero_translation_on_first_invalid_pose_cycle():
    app, nt = _enabled_app()
    t, published = 100.0, None
    for i in range(60):  # drive: the ramp builds up a large left_y
        published, status = _cycle(app, nt, t, 5.0 + i * 0.02)
        t += 0.02
    assert published["enabled"] and published["left_y"] < -0.5
    assert status["semantic"] == "drive" and not status["applied_known"]

    # Odometry stops; the first cycle that the pose is invalid must publish 0.
    last_driving = published["left_y"]
    for _ in range(40):
        published, status = _cycle(app, nt, t, None)
        t += 0.02
        if not app.estimator.last_estimate.valid:
            break
    assert not app.estimator.last_estimate.valid
    assert last_driving < -0.5
    assert published["left_y"] == 0.0 and published["left_x"] == 0.0
    assert status["semantic"] == "translation_inhibited"
    assert "left_y" in status["cleared_axes"]

    # Recovery ramps from zero again (slew limit preserved in ordinary driving).
    rio = 20.0
    ramp = []
    for i in range(10):
        published, status = _cycle(app, nt, t, rio + i * 0.02)
        t += 0.02
        ramp.append(published["left_y"])
    assert app.estimator.last_estimate.valid
    assert ramp[-1] < 0.0
    assert all(abs(b - a) <= 3.0 * 0.02 + 1e-9 for a, b in zip(ramp, ramp[1:]))


def test_app_marks_applied_only_with_fresh_receiver_feedback():
    app, nt = _enabled_app()
    _cycle(app, nt, 100.0, 5.0)
    status = nt.published_tables["VirtualControllerStatus"]
    assert status["applied_known"] is False and "applied_left_y" not in status
    nt.receiver_feedback = {"gate": "jetson", "applied_left_x": 0.0, "applied_left_y": -0.1,
                            "applied_right_x": 0.0, "applied_heartbeat": app.controller.heartbeat}
    _cycle(app, nt, 100.02, 5.02)
    status = nt.published_tables["VirtualControllerStatus"]
    assert status["applied_known"] is True and status["applied_left_y"] == -0.1
    # Feedback that stops echoing our heartbeat goes stale -> not "applied".
    for i in range(30):
        _cycle(app, nt, 100.04 + 0.02 * i, 5.04 + 0.02 * i)
    status = nt.published_tables["VirtualControllerStatus"]
    assert status["applied_known"] is False and "STALE" in status["receiver_gate"]
