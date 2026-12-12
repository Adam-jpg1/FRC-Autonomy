"""L2 and L3 from the round-1 audit.

L2: ``OdometryMonitor`` used ``if self._last_change_time`` where it meant
``is not None``, so a change recorded at local time 0.0 (a perfectly valid
monotonic reading in a simulator or test clock) was reported as never
having changed.

L3: ``perception_latency_ms`` mixed AprilTag frames with object-detection
frames.  The two are now reported separately (the combined key stays for
existing dashboards).
"""

import pytest

from frc_perception.config import LocalizationConfig
from frc_perception.localization import OdometryMonitor
from frc_perception.nt_io import build_perception_payload
from frc_perception.app import frame_latencies_ms
from frc_perception.config import CameraConfig
from frc_perception.types import Pose2d


def test_l2_a_change_at_time_zero_is_a_change():
    mon = OdometryMonitor(LocalizationConfig())
    reading = mon.update(Pose2d(1.0, 2.0, 0.0), rio_timestamp=5.0, now=0.0)
    # Later reading with the same RIO timestamp: no change, so the time of
    # change must stay 0.0, not jump to "now".
    reading = mon.update(Pose2d(1.0, 2.0, 0.0), rio_timestamp=5.0, now=0.3)
    assert reading.local_time_of_change == 0.0


class _F:
    def __init__(self, t):
        self.timestamp = t


def test_l3_detection_and_tag_frame_latency_are_separate():
    cams = [
        CameraConfig(name="tags", use_for_apriltags=True, use_for_objects=False),
        CameraConfig(name="color", use_for_apriltags=False, use_for_objects=True),
    ]
    frames = {"tags": _F(9.950), "color": _F(9.880)}
    det, tag = frame_latencies_ms(frames, cams, wall_now=10.0)
    assert det == pytest.approx(120.0)
    assert tag == pytest.approx(50.0)
    # No tag camera at all (the team's PhotonVision owns them): None, not 0.
    det, tag = frame_latencies_ms({"color": _F(9.9)}, cams[1:], wall_now=10.0)
    assert det == pytest.approx(100.0) and tag is None


def test_l3_payload_carries_both_keys():
    import inspect
    params = inspect.signature(build_perception_payload).parameters
    assert "detection_frame_latency_ms" in params
    assert "apriltag_frame_latency_ms" in params
