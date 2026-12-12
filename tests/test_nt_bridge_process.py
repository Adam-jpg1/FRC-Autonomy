"""A0: the bridge loop, with a fake NetworkTablesIO (no ntcore needed).

The real ntcore path is exercised by ``scripts/check.sh`` (bridge smoke
test) when pyntcore is installed.
"""

import socket
import time

import pytest

from frc_perception import ipc
from frc_perception.config import NetworkTablesConfig
from frc_perception.nt_io import BridgeNT
from frc_perception.types import Pose2d, PoseSample

bridge_mod = pytest.importorskip("nt_bridge.bridge")


def _port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class FakeNT:
    def __init__(self):
        self.connected = True
        self.samples = []
        self.perception = []
        self.tables = []
        self.red = None

    def connect(self): pass
    def close(self): pass
    def flush(self): pass
    def poll_connection(self): return self.connected
    def read_is_red_alliance(self): return self.red
    def time_status(self): return {"clock_offset_us": 12.0, "clock_drift_alarm": False}

    def read_pose_samples(self):
        out, self.samples = self.samples, []
        return out

    def publish_perception(self, payload): self.perception.append(payload)
    def publish_table(self, table, payload): self.tables.append((table, payload))


def test_bridge_forwards_both_ways_end_to_end():
    cfg = NetworkTablesConfig(backend="bridge", bridge_port=_port(),
                              bridge_perception_port=_port(), bridge_timeout_s=0.3)
    fake = FakeNT()
    bridge = bridge_mod.Bridge(cfg, nt=fake)
    perception = BridgeNT(cfg)
    perception.connect()
    try:
        fake.red = False
        fake.samples = [PoseSample(10.0 + 0.004 * i, Pose2d(1.0 + i, 2.0, 0.1)) for i in range(150)]
        got = []
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and len(got) < 150:
            bridge.step()
            got.extend(perception.read_pose_samples())
            time.sleep(0.002)
        assert len(got) == 150  # batched over several datagrams, none lost, in order
        assert [s.pose.x for s in got] == [1.0 + i for i in range(150)]
        assert perception.connected
        assert perception.read_is_red_alliance() is False

        perception.publish_perception({"pose_valid": False, "robot_x": float("nan")})
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not fake.perception:
            bridge.step()
            time.sleep(0.002)
        assert fake.perception[0]["pose_valid"] is False
        assert fake.perception[0]["robot_x"] != fake.perception[0]["robot_x"]  # NaN restored
        assert bridge.perception_alive
        status = dict(fake.tables)["Perception/bridge"]
        assert status["nt_connected"] is True and "clock_offset_us" in status

        fake.connected = False  # roboRIO link lost: perception must see disconnected
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and perception.connected:
            bridge.step()
            time.sleep(0.002)
        assert not perception.connected
        assert perception.read_is_red_alliance() is None
    finally:
        bridge.close()
        perception.close()


def test_bridge_forwards_sim_truth_only_when_enabled():
    from frc_perception.sim_camera import SimTruth

    truth = SimTruth(pose=(1.0, 2.0, 0.3), fuel=((4.0, 2.0, 0.075),),
                     robots=((6.0, 3.0, 0.0, True),), time=0.0)
    for enabled in (True, False):
        cfg = NetworkTablesConfig(backend="bridge", bridge_port=_port(),
                                  bridge_perception_port=_port(), read_sim_truth=enabled,
                                  sim_truth_period_s=0.0)
        fake = FakeNT()
        fake.read_sim_truth = lambda: truth
        bridge = bridge_mod.Bridge(cfg, nt=fake)
        perception = BridgeNT(cfg)
        perception.connect()
        try:
            got = None
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and got is None:
                bridge.step()
                perception.poll()
                got = perception.read_sim_truth()
                time.sleep(0.002)
            if enabled:
                assert got is not None and got.pose == truth.pose and got.robots == truth.robots
            else:
                assert got is None
        finally:
            perception.close()
            bridge.close()


def test_old_and_out_of_order_decisions_are_never_replayed():
    fake = FakeNT()
    forwarded = []
    fake.publish_jetson_outputs = lambda output, cfg: forwarded.append(output["created_at"])
    cfg = NetworkTablesConfig(bridge_port=_port(), bridge_perception_port=_port())
    bridge = bridge_mod.Bridge(cfg, nt=fake, clock=lambda: 10.)
    try:
        def burst(stamps):
            return [{"type": "jetson_outputs", "outputs": {"created_at": t, "topics": {}}}
                    for t in stamps]
        bridge.endpoint.receive_all = lambda: burst([9.4, 9.91, 9.99, 9.98])
        bridge.step()
        bridge.endpoint.receive_all = lambda: burst([9.98, 9.99, 10.4])
        bridge.step()
        assert forwarded == [9.99]
    finally:
        bridge.close()
