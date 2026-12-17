"""The receiver needs the observed-space ceiling even on a slow feedforward."""
import math

import pytest

from frc_perception.app import PerceptionApp
from frc_perception.config import AppConfig, CameraConfig, NetworkTablesConfig
from frc_perception.sim import ScriptedNT
from frc_perception.types import DesiredMotion, LocalizationSource, Pose2d, PoseEstimate


@pytest.mark.parametrize("fraction", [1e-7, 0.5, 1.0, 2.0])
def test_unknown_space_envelope_survives_slow_reference(fraction):
    cfg = AppConfig(networktables=NetworkTablesConfig(server_override="127.0.0.1"))
    cfg.cameras = [CameraConfig(name="cam0", enabled=False)]
    cfg.logging.decision_log_enabled = False
    cfg.navigation.allow_unverified_geometry = True
    app = PerceptionApp(cfg, nt=ScriptedNT())
    estimate = PoseEstimate(pose=Pose2d(6, 3.8, math.pi / 2), valid=True, timestamp=1.,
                            source=LocalizationSource.EXTERNAL)
    ceiling = cfg.visibility.min_cap_mps
    request = DesiredMotion(vx_mps=-fraction * ceiling, vy_mps=0., field_relative=False, reason="drive")
    out = app._limit_by_visibility(request, estimate, 1.)
    assert out.vx_mps == pytest.approx(-min(fraction, 1.) * ceiling)
    assert app.last_visibility["limited"] == (fraction > 1.)
    assert app._reference_speed_cap(3.5) == pytest.approx(ceiling)
    assert app._reference_speed_cap(ceiling / 2) == pytest.approx(ceiling / 2)
    app._limit_by_visibility(DesiredMotion.stopped("stop"), estimate, 1.1)
    assert app.last_visibility is None
