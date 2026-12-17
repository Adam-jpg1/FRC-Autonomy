from types import SimpleNamespace
from unittest.mock import Mock
import math
import numpy as np

from frc_perception.config import AppConfig, CameraConfig
from frc_perception.app import PerceptionApp
from frc_perception.types import Pose2d
from frc_perception.visibility import VisibilityMap


def test_turning_during_inference_does_not_clear_the_new_direction():
    app = object.__new__(PerceptionApp)
    app.cfg = AppConfig()
    app.cfg.cameras = [CameraConfig(name="cam0", enabled=True, yaw_deg=0, mount_x_m=0, mount_y_m=0)]
    app.world = Mock()
    app.world.clear_seen_empty.return_value = []
    app.world.collision_robots.return_value = []
    app.navigator = SimpleNamespace()
    app.cleared_seen_empty = 0
    app.synthetic_observations = None
    app.estimator = Mock()
    app.estimator.pose_at.return_value = (Pose2d(6, 4, 0), "")
    app._viewed_cameras = {"cam0"}
    app._view_times = {"cam0": 1.0}
    app.visibility = VisibilityMap(16, 8, app.cfg.visibility)
    est = SimpleNamespace(valid=True, pose=Pose2d(6, 4, math.pi/2))
    app._update_world([], est, 1.1)
    assert app.visibility.cameras[0].heading == 0
    assert np.max(app.visibility.last_seen) == 1.
    assert app.world.clear_seen_empty.call_args.args[0][0][2] == 0
    assert app.world.clear_seen_empty.call_args.args[1] == 1.0
    app.world.clear_seen_empty.reset_mock()
    app.estimator.pose_at.return_value = (None, "history gap")
    app._update_world([], est, 1.2)
    assert not app.visibility.cameras
    app.world.clear_seen_empty.assert_not_called()
