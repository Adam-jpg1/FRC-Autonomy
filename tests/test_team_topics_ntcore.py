"""K1/K4/K5 through a REAL ntcore server on localhost (needs pyntcore).

Skipped on Python 3.10 (no wheel).  ``scripts/check.sh`` runs it under the
bridge's Python 3.12 environment.
"""

import time

import pytest

ntcore = pytest.importorskip("ntcore")

from frc_perception.config import NetworkTablesConfig  # noqa: E402
from frc_perception.nt_io import NetworkTablesIO  # noqa: E402
from frc_perception.nt_structs import encode_chassis_speeds, encode_pose2d  # noqa: E402


@pytest.fixture
def server():
    inst = ntcore.NetworkTableInstance.create()
    port = 5900 + int(time.time() * 1000) % 500
    inst.startServer("", "127.0.0.1", 0, port)
    yield inst, port
    inst.stopServer()
    ntcore.NetworkTableInstance.destroy(inst)


def _client(port):
    cfg = NetworkTablesConfig(backend="direct", server_override="127.0.0.1")
    io = NetworkTablesIO(cfg)
    # NetworkTablesIO uses the default instance and port; point it at ours.
    io.connect()
    io._instance.setServer("127.0.0.1", port)
    deadline = time.monotonic() + 3.0
    while not io.connected and time.monotonic() < deadline:
        time.sleep(0.02)
    assert io.connected
    time.sleep(0.3)  # let the subscription reach the server
    return io


def test_every_published_pose_arrives_with_a_monotonic_value_time(server):
    inst, port = server
    io = _client(port)
    try:
        pose = inst.getRawTopic("DriveState/Pose").publish("struct:Pose2d")
        speeds = inst.getRawTopic("DriveState/Speeds").publish("struct:ChassisSpeeds")
        sent_at = []
        for i in range(40):  # 250 Hz, like CTRE's odometry thread
            sent_at.append(time.monotonic())
            pose.set(encode_pose2d(1.0 + 0.01 * i, 2.0, 0.25))
            speeds.set(encode_chassis_speeds(2.5, 0.0, 0.0))
            inst.flush()
            time.sleep(0.004)
        got = []
        deadline = time.monotonic() + 2.0
        while len(got) < 40 and time.monotonic() < deadline:
            got.extend(io.read_pose_samples())
            time.sleep(0.01)
        assert len(got) == 40, "sendAll + readQueue must deliver every sample, not 10 Hz"
        assert [round(s.pose.x, 2) for s in got] == [round(1.0 + 0.01 * i, 2) for i in range(40)]
        # Value times are in Jetson monotonic time, within a few ms of when we published.
        for s, t in zip(got, sent_at):
            assert abs(s.t - t) < 0.010
    finally:
        io.close()
