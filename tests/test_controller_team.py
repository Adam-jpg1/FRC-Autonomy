"""K12: the virtual controller against the team's teleop.

It stays disabled by default and is NOT compatible with the team's teleop
(which reads only the physical Xbox controller on port 0); Option A
(Jetson/Goal -> Autopilot) replaces it.  If it is ever enabled:

* the team's FieldCentric request uses OPERATOR perspective: on red, "stick
  forward" drives toward -X.  A blue-origin field command must be rotated
  180 deg on red before it becomes stick axes, and with the alliance
  unknown no translation is sent at all;
* the team's translation deadband is 15 % of 4.94 m/s = 0.741 m/s: a
  smaller request would be silently ignored by the robot, so the Jetson
  refuses to send it (zero) and says why.
"""

import logging
import math

import pytest

from frc_perception.config import ControllerConfig, load_config
from frc_perception.types import DesiredMotion
from frc_perception.virtual_controller import VirtualController


def _ctl(**kw):
    base = dict(enabled=True, field_oriented_drive=True, invert_left_x=False, invert_left_y=False,
                invert_right_x=False, full_scale_speed_mps=4.94, full_scale_omega_radps=2 * math.pi,
                deadband=0.0, output_limit=1.0, slew_rate_per_s=None,
                operator_perspective=True, translation_deadband_mps=0.741)
    base.update(kw)
    return VirtualController(ControllerConfig(**base))


def _drive(vx=0.0, vy=0.0, omega=0.0):
    return DesiredMotion(vx, vy, omega, reason="test", confidence=1.0)


def test_still_disabled_by_default_including_the_team_profile():
    assert ControllerConfig().enabled is False
    assert load_config("frc_7447").controller.enabled is False


def test_team_profile_carries_the_team_teleop_settings():
    c = load_config("frc_7447").controller
    assert c.operator_perspective is True
    assert c.translation_deadband_mps == pytest.approx(0.741)
    assert c.field_oriented_drive is True


def test_blue_command_is_not_rotated():
    s = _ctl().update(_drive(vx=2.47), 0.0, 1.0, True, 1, is_red=False)
    assert s.left_y == pytest.approx(0.5) and s.left_x == pytest.approx(0.0)


def test_red_command_is_rotated_180_degrees():
    # Field +X (toward the red wall) is "stick backward" for a red driver.
    s = _ctl().update(_drive(vx=2.47, vy=1.0), 0.0, 1.0, True, 1, is_red=True)
    assert s.left_y == pytest.approx(-0.5)
    assert s.left_x == pytest.approx(-1.0 / 4.94)


def test_rotation_is_not_mirrored():
    s = _ctl().update(_drive(omega=math.pi), 0.0, 1.0, True, 1, is_red=True)
    assert s.right_x == pytest.approx(0.5)


def test_unknown_alliance_sends_no_translation():
    ctl = _ctl()
    s = ctl.update(_drive(vx=2.47, omega=math.pi), 0.0, 1.0, True, 1, is_red=None)
    assert s.left_x == 0.0 and s.left_y == 0.0
    assert s.right_x == pytest.approx(0.5)
    assert "alliance" in ctl.last_status.reason


def test_translation_below_the_team_deadband_is_refused_and_logged(caplog):
    ctl = _ctl()
    with caplog.at_level(logging.WARNING):
        s = ctl.update(_drive(vx=0.5), 0.0, 1.0, True, 1, is_red=False)
    assert s.left_x == 0.0 and s.left_y == 0.0
    assert ctl.last_status.semantic == "below_team_deadband"
    assert "0.741" in ctl.last_status.reason
    assert any("deadband" in r.message for r in caplog.records)
    # at the deadband it goes through
    s = ctl.update(_drive(vx=0.75), 0.0, 1.02, True, 2, is_red=False)
    assert s.left_y == pytest.approx(0.75 / 4.94)


def test_without_operator_perspective_nothing_changes():
    s = _ctl(operator_perspective=False, translation_deadband_mps=0.0).update(
        _drive(vx=0.5), 0.0, 1.0, True, 1, is_red=True)
    assert s.left_y == pytest.approx(0.5 / 4.94)
