"""Offline replay must never silently start a live capture source."""

import pytest

from frc_perception.camera import ReplaySource, ThreadedCamera, build_camera_manager
from frc_perception.config import CameraConfig


@pytest.mark.parametrize("paths", [
    {"front": "."},
    {"cam0": "."},
    {"cam0": ".", "rear": ""},
    {"cam0": ".", "rear": "   "},
    {"cam0": ".", "rear": ".", "extra": "."},
    {"cam0": ".", "rear": "/dev/null"},
])
def test_replay_requires_exact_offline_mapping(paths):
    cameras = [CameraConfig(name="cam0"), CameraConfig(name="rear")]
    with pytest.raises(ValueError, match="replay"):
        build_camera_manager(cameras, 0.3, paths)


def test_sim_and_replay_are_exclusive(tmp_path):
    with pytest.raises(ValueError, match="replay"):
        build_camera_manager([CameraConfig(name="cam0", backend="sim")],
                             0.3, {"cam0": str(tmp_path)}, sim_feed=object(), sim_cfg=object())


def test_disabled_camera_needs_no_replay_and_live_default_is_unchanged(tmp_path):
    cameras = [CameraConfig(name="cam0"), CameraConfig(name="rear", enabled=False)]
    replay = build_camera_manager(cameras, 0.3, {"cam0": str(tmp_path)})
    assert [type(s) for s in replay.sources] == [ReplaySource]
    live = build_camera_manager(cameras, 0.3, {})
    assert [type(s) for s in live.sources] == [ThreadedCamera]


def test_cli_cannot_shadow_a_replay_source():
    from run import parse_replay
    with pytest.raises(SystemExit):
        parse_replay(["cam0=first", " cam0 =second"])
