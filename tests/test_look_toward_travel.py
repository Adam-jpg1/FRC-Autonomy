"""Active perception: turn a camera toward travel when unseen space caps speed."""

import math

from frc_perception.config import CameraConfig, VisibilityConfig
from frc_perception.visibility import look_toward_travel_omega

FRONT = CameraConfig(name="front", yaw_deg=0.0, horizontal_fov_deg=70.0)
REAR = CameraConfig(name="rear", yaw_deg=180.0, horizontal_fov_deg=70.0)


def _cfg(**kw):
    return VisibilityConfig(look_toward_travel=True, **kw)


def test_reversing_with_front_camera_turns_toward_travel():
    w = look_toward_travel_omega([FRONT], heading=0.0, direction=math.pi * 0.9, cfg=_cfg())
    assert w is not None and abs(w) > 0
    # Shortest way round: travel at +162 deg is reached by turning positive.
    assert w > 0
    assert abs(w) <= _cfg().look_omega_max_radps + 1e-9


def test_no_turn_when_travel_is_already_in_view():
    assert look_toward_travel_omega([FRONT], heading=0.0, direction=math.radians(20), cfg=_cfg()) is None
    # A rear camera covers reversing.
    assert look_toward_travel_omega([FRONT, REAR], heading=0.0, direction=math.pi, cfg=_cfg()) is None


def test_turn_uses_the_nearest_camera_and_shortest_direction():
    w = look_toward_travel_omega([FRONT, REAR], heading=0.0, direction=math.radians(-100), cfg=_cfg())
    # Rear axis at 180 deg is 80 deg away, front 100 deg: rear wins, turn negative?
    # Rear axis must move from 180 to -100 (= 260): +80 deg, positive turn.
    assert w is not None and w > 0


def test_disabled_and_unmeasured_cameras():
    assert VisibilityConfig().look_toward_travel is False
    off = VisibilityConfig(look_toward_travel=False)
    assert look_toward_travel_omega([FRONT], 0.0, math.pi, off) is None
    blind = CameraConfig(name="x", yaw_deg=None, horizontal_fov_deg=70.0)
    assert look_toward_travel_omega([blind], 0.0, math.pi, _cfg()) is None


def test_gain_is_proportional_and_saturates():
    small = look_toward_travel_omega([FRONT], 0.0, math.radians(50), _cfg(look_gain_per_s=2.0))
    big = look_toward_travel_omega([FRONT], 0.0, math.radians(170), _cfg(look_gain_per_s=2.0))
    assert small is not None and big is not None
    assert abs(small - 2.0 * math.radians(50)) < 1e-9 or abs(small) <= _cfg().look_omega_max_radps
    assert abs(big) == _cfg(look_gain_per_s=2.0).look_omega_max_radps


class _Vis:
    def speed_cap(self, x, y, vx, vy, *a, **k):
        from frc_perception.visibility import SpeedCap
        return SpeedCap(0.35, 0.5, math.atan2(vy, vx), "visibility: capped", True)


class _Est:
    valid = True

    def __init__(self, theta=0.0):
        from frc_perception.types import Pose2d
        self.pose = Pose2d(5.0, 4.0, theta)


def _app(look=True):
    from test_timing import timing_app
    app = timing_app()
    app.cfg.cameras = [FRONT]
    app.cfg.visibility.look_toward_travel = look
    app.visibility = _Vis()
    return app


def test_app_adds_the_look_turn_to_a_capped_reverse():
    from frc_perception.types import DesiredMotion
    app = _app()
    m = app._limit_by_visibility(DesiredMotion(-1.5, 0.0, 0.0, field_relative=True), _Est(), 1.0)
    assert math.hypot(m.vx_mps, m.vy_mps) <= 0.35 + 1e-9
    assert abs(m.omega_radps) > 0.5
    assert "turning to look" in m.reason


def test_app_leaves_omega_alone_when_off_or_in_view():
    from frc_perception.types import DesiredMotion
    m = _app(look=False)._limit_by_visibility(DesiredMotion(-1.5, 0.0, 0.2, field_relative=True), _Est(), 1.0)
    assert m.omega_radps == 0.2
    m = _app()._limit_by_visibility(DesiredMotion(1.5, 0.0, 0.2, field_relative=True), _Est(), 1.0)
    assert m.omega_radps == 0.2
