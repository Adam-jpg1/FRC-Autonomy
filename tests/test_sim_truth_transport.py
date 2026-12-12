"""Simulator ground truth reaches the sim camera -- and nothing else -- on both NT paths.

Direct path: NetworkTablesIO reads Sim/TruePose, Sim/Fuel, Sim/Robots.
Bridge path: the bridge reads them and forwards a ``sim_truth`` message.
Either way it is off unless explicitly enabled, so a robot config never
subscribes to simulator topics.
"""

from __future__ import annotations

import pytest

from frc_perception import ipc
from frc_perception.config import NetworkTablesConfig
from frc_perception.nt_io import BridgeNT, NTBackend
from frc_perception.nt_structs import encode_pose2d
from frc_perception.sim_camera import SimTruth, truth_from_row, truth_from_topics, truth_to_row


def test_truth_decodes_from_the_sim_topics():
    t = truth_from_topics(encode_pose2d(1.0, 2.0, 0.5),
                          [3.0, 4.0, 0.07, 5.0, 6.0, 0.30],
                          [7.0, 1.0, 3.1, 1.0, 9.0, 2.0, 0.0, 0.0], now=12.5)
    assert t == SimTruth(pose=(1.0, 2.0, 0.5),
                         fuel=((3.0, 4.0, 0.07), (5.0, 6.0, 0.30)),
                         robots=((7.0, 1.0, 3.1, True), (9.0, 2.0, 0.0, False)),
                         time=12.5)


@pytest.mark.parametrize("pose", [b"", b"\x00" * 10])
def test_no_or_malformed_true_pose_means_no_truth(pose):
    assert truth_from_topics(pose, [], [], now=1.0) is None


def test_ragged_arrays_drop_the_partial_entry():
    t = truth_from_topics(encode_pose2d(0, 0, 0), [1.0, 2.0, 0.1, 9.0], [1.0, 2.0, 0.0], now=0.0)
    assert t.fuel == ((1.0, 2.0, 0.1),) and t.robots == ()


def test_row_round_trip_and_fits_one_datagram_with_a_full_field():
    t = SimTruth(pose=(1.0, 2.0, 0.5),
                 fuel=tuple((i * 0.05, 4.0, 0.075) for i in range(504)),
                 robots=tuple((float(i), 1.0, 0.0, i % 2 == 0) for i in range(6)),
                 time=3.0)
    row = truth_to_row(t)
    assert len(ipc.encode("sim_truth", row)) <= ipc.MAX_DATAGRAM
    back = truth_from_row(ipc.decode(ipc.encode("sim_truth", row)), now=9.0)
    assert back.pose == t.pose and len(back.fuel) == 504 and back.robots == t.robots
    assert back.time == 3.0  # bridge and perception share the host monotonic clock


def test_backends_report_no_truth_by_default():
    assert NTBackend().read_sim_truth() is None


class _FakeEndpoint:
    def __init__(self, msgs):
        self.msgs = list(msgs)
        self.decode_errors = 0
        self.sent = []

    def send(self, kind, body):
        self.sent.append((kind, body))
        return True

    def receive_all(self):
        out, self.msgs = self.msgs, []
        return out


def _bridge_nt(read_sim_truth: bool):
    cfg = NetworkTablesConfig(read_sim_truth=read_sim_truth)
    nt = BridgeNT(cfg, clock=lambda: 50.0)
    t = SimTruth(pose=(1.0, 2.0, 0.0), fuel=((3.0, 2.0, 0.07),), robots=(), time=0.0)
    nt.endpoint = _FakeEndpoint([{"type": "sim_truth", **truth_to_row(t)}])
    nt.poll()
    return nt


def test_bridge_backend_delivers_forwarded_truth_only_when_enabled():
    on = _bridge_nt(True)
    truth = on.read_sim_truth()
    assert truth is not None and truth.fuel == ((3.0, 2.0, 0.07),) and truth.time == 0.0
    off = _bridge_nt(False)
    assert off.read_sim_truth() is None


def test_camera_sample_rejects_truncated_and_nonfinite_values():
    from frc_perception.sim_camera import truth_from_sample

    values = [3., 2., 1., 0., 1., 4., 2., 0.075]
    assert truth_from_sample(values, 1.).sequence == 3
    assert truth_from_sample(values[:-1], 1.) is None
    assert truth_from_sample(values + [0.], 1.) is None
    assert truth_from_sample(values[:-1] + [float("inf")], 1.) is None
