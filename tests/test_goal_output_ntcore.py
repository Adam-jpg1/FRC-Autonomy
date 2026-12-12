"""K10 over real ntcore: the team's Java reads Jetson/Goal with
``getTable("Jetson").getStructTopic("Goal", Pose2d.struct)`` -- type string
"struct:Pose2d", absolute name "/Jetson/Goal", schema published so
AdvantageScope can decode it.  Skipped without pyntcore."""

import struct
import time

import pytest

ntcore = pytest.importorskip("ntcore")

from frc_perception.config import JetsonOutputConfig, NetworkTablesConfig  # noqa: E402
from frc_perception.goal_output import GoalOutputBuilder, GoalRequest  # noqa: E402
from frc_perception.nt_io import NetworkTablesIO  # noqa: E402
from frc_perception.types import Pose2d  # noqa: E402


def test_jetson_goal_topics_as_the_robot_code_reads_them():
    port = 5813
    server = ntcore.NetworkTableInstance.create()
    server.startServer("", "127.0.0.1", 0, port)
    # AdvantageScope subscribes to every topic, schemas included; ntcore only
    # sends a schema to a peer that subscribes to it.
    schemas = ntcore.MultiSubscriber(server, ["/.schema/"])
    io = NetworkTablesIO(NetworkTablesConfig(backend="direct", server_override="127.0.0.1"))
    try:
        io.connect()
        io._instance.setServer("127.0.0.1", port)
        deadline = time.monotonic() + 3.0
        while not io.connected and time.monotonic() < deadline:
            time.sleep(0.02)
        assert io.connected
        table = server.getTable("Jetson")
        goal_sub = table.getRawTopic("Goal").subscribe("struct:Pose2d", b"")
        valid_sub = table.getBooleanTopic("GoalValid").subscribe(False)
        beat_sub = table.getIntegerTopic("Heartbeat").subscribe(-1)
        robots_sub = table.getDoubleArrayTopic("Robots").subscribe([])
        reason_sub = table.getStringTopic("GoalReason").subscribe("")
        b = GoalOutputBuilder(JetsonOutputConfig(), field_size=(16.54, 8.07), robot_radius_m=0.6)
        for i in range(5):
            out = b.update(GoalRequest(pose_valid=True, robot=Pose2d(5, 4, 0), target=(8.0, 4.0),
                                       approach_from=(5.0, 4.0), robots=[(10.0, 2.0, 0.55)],
                                       reason="fuel pocket"), now=i)
            io.publish_jetson_outputs(out.as_payload(), JetsonOutputConfig())
            io.flush()
            time.sleep(0.05)
        time.sleep(0.5)
        assert struct.unpack("<ddd", goal_sub.get()) == pytest.approx((8.5, 4.0, 0.0))
        assert valid_sub.get() is True
        assert beat_sub.get() == 5
        assert list(robots_sub.get()) == pytest.approx([10.0, 2.0, 0.55])
        assert reason_sub.get() == "fuel pocket"
        assert server.getTopic("/.schema/struct:Pose2d").exists()
        assert server.getTopic("/.schema/struct:Translation2d").exists()
        assert server.getTopic("/.schema/struct:Rotation2d").exists()
    finally:
        io.close()
        server.stopServer()
        schemas.close()
        ntcore.NetworkTableInstance.destroy(server)
