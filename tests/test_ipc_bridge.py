"""A0: the localhost IPC between the perception process and the NT bridge.

The perception process runs Python 3.10 on the Jetson, where pyntcore has
no wheel, so a separate Python 3.12 process (``nt_bridge/``) owns the only
ntcore connection and talks to perception over localhost UDP.  These tests
cover the wire format, a real UDP loopback, the ntcore<->monotonic clock
offset, and the safe behaviour when the bridge is unreachable.
"""

import json
import socket
import struct
import time

import pytest

from frc_perception import ipc
from frc_perception.config import NetworkTablesConfig
from frc_perception.nt_io import BridgeNT
from frc_perception.nt_time import ClockOffsetTracker, measure_offset_us


# -- codec -------------------------------------------------------------------


def test_codec_round_trip_adds_version_and_length_prefix():
    raw = ipc.encode("heartbeat", {"seq": 7})
    (length,) = struct.unpack(">I", raw[:4])
    assert length == len(raw) - 4
    body = json.loads(raw[4:].decode("utf-8"))
    assert body["v"] == ipc.VERSION == 1
    assert body["type"] == "heartbeat"
    msg = ipc.decode(raw)
    assert msg["type"] == "heartbeat" and msg["seq"] == 7


@pytest.mark.parametrize("mutate", [
    lambda raw: raw[:3],                                      # shorter than the prefix
    lambda raw: struct.pack(">I", len(raw)) + raw[4:],        # length disagrees
    lambda raw: raw[:4] + b"{not json" + raw[13:],            # garbage body
])
def test_codec_rejects_malformed_datagrams(mutate):
    with pytest.raises(ipc.IPCError):
        ipc.decode(mutate(ipc.encode("heartbeat", {"seq": 1})))


def test_codec_rejects_other_versions_and_unknown_types():
    body = json.dumps({"v": 2, "type": "heartbeat"}).encode()
    with pytest.raises(ipc.IPCError, match="version"):
        ipc.decode(struct.pack(">I", len(body)) + body)
    body = json.dumps({"v": 1, "type": "launch_missiles"}).encode()
    with pytest.raises(ipc.IPCError, match="type"):
        ipc.decode(struct.pack(">I", len(body)) + body)
    with pytest.raises(ipc.IPCError):
        ipc.encode("launch_missiles", {})


def test_codec_refuses_non_finite_numbers():
    # JSON has no NaN; a NaN pose must never be smuggled across as a string.
    with pytest.raises(ipc.IPCError):
        ipc.encode("pose_samples", {"samples": [[0.0, float("nan"), 0, 0]]})


# -- UDP loopback ------------------------------------------------------------


def _free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_udp_loopback_delivers_messages_in_order():
    pa, pb = _free_port(), _free_port()
    a = ipc.Endpoint("127.0.0.1", pa, "127.0.0.1", pb)
    b = ipc.Endpoint("127.0.0.1", pb, "127.0.0.1", pa)
    try:
        for seq in range(5):
            a.send("heartbeat", {"seq": seq})
        got = []
        deadline = time.monotonic() + 1.0
        while len(got) < 5 and time.monotonic() < deadline:
            got.extend(b.receive_all())
        assert [m["seq"] for m in got] == [0, 1, 2, 3, 4]
        assert b.decode_errors == 0
    finally:
        a.close()
        b.close()


def test_endpoint_counts_garbage_instead_of_raising():
    pa, pb = _free_port(), _free_port()
    b = ipc.Endpoint("127.0.0.1", pb, "127.0.0.1", pa)
    raw = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        raw.sendto(b"\x00\x00\x00\x05hello", ("127.0.0.1", pb))
        deadline = time.monotonic() + 1.0
        while b.decode_errors == 0 and time.monotonic() < deadline:
            assert b.receive_all() == []
        assert b.decode_errors == 1
    finally:
        raw.close()
        b.close()


# -- clock offset ------------------------------------------------------------


class FakeClocks:
    """ntcore ``_now()`` (us) = monotonic*1e6 + true offset; each call costs time."""

    def __init__(self, offset_us, gaps_us):
        self.offset_us = offset_us
        self.t = 100.0
        self.gaps = list(gaps_us)
        self.calls = 0

    def mono(self):
        return self.t

    def nt_now(self):
        gap = self.gaps[self.calls % len(self.gaps)] if self.gaps else 0.0
        self.calls += 1
        self.t += gap * 1e-6  # the time spent between the two reads
        return int(round(self.t * 1e6 + self.offset_us))


def test_offset_uses_the_reading_with_the_smallest_gap():
    clocks = FakeClocks(offset_us=5_000_000, gaps_us=[400, 30, 900, 2, 250])
    offset, gap = measure_offset_us(clocks.nt_now, clocks.mono, samples=10)
    # The best pair saw 2 us between the reads; the offset error is bounded by it.
    assert gap <= 4.0
    assert abs(offset - 5_000_000) <= 4.0


def test_offset_converts_both_directions():
    tracker = ClockOffsetTracker(drift_alarm_us=1000.0)
    tracker.update(offset_us=1_234_567.0, gap_us=3.0, now_mono=0.0)
    t_mono = 42.5
    t_nt = tracker.mono_to_nt_us(t_mono)
    assert t_nt == pytest.approx(42.5e6 + 1_234_567.0)
    assert tracker.nt_us_to_mono(t_nt) == pytest.approx(t_mono)


def test_offset_drift_beyond_one_millisecond_raises_an_alarm():
    tracker = ClockOffsetTracker(drift_alarm_us=1000.0)
    tracker.update(offset_us=1_000_000.0, gap_us=3.0, now_mono=0.0)
    tracker.update(offset_us=1_000_400.0, gap_us=3.0, now_mono=5.0)
    assert not tracker.drift_alarm
    tracker.update(offset_us=1_002_000.0, gap_us=3.0, now_mono=10.0)
    assert tracker.drift_alarm
    assert tracker.max_drift_us == pytest.approx(2000.0)


def test_unmeasured_offset_converts_nothing():
    tracker = ClockOffsetTracker(drift_alarm_us=1000.0)
    assert tracker.nt_us_to_mono(1e9) is None


# -- BridgeNT ----------------------------------------------------------------


def _bridge_cfg(**kw):
    cfg = NetworkTablesConfig(backend="bridge", bridge_perception_port=_free_port(),
                              bridge_port=_free_port(), bridge_timeout_s=0.2)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_unreachable_bridge_means_disconnected_no_pose_no_alliance():
    nt = BridgeNT(_bridge_cfg())
    nt.connect()
    try:
        time.sleep(0.05)
        assert nt.connected is False
        assert nt.read_pose_samples() == []
        assert nt.read_odometry() is None
        assert nt.read_is_red_alliance() is None
        nt.publish_perception({"pose_valid": False})  # must not raise
    finally:
        nt.close()


def _fake_bridge(cfg):
    return ipc.Endpoint("127.0.0.1", cfg.bridge_port, "127.0.0.1", cfg.bridge_perception_port)


def _pump(nt, until, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        nt.poll()
        if until():
            return True
        time.sleep(0.005)
    return False


def test_bridge_heartbeat_connects_and_its_absence_disconnects():
    cfg = _bridge_cfg()
    nt = BridgeNT(cfg)
    nt.connect()
    bridge = _fake_bridge(cfg)
    try:
        bridge.send("heartbeat", {"seq": 1, "nt_connected": True})
        assert _pump(nt, lambda: nt.connected)
        # NT itself down: the bridge is alive but the roboRIO link is not.
        bridge.send("heartbeat", {"seq": 2, "nt_connected": False})
        assert _pump(nt, lambda: not nt.connected)
        bridge.send("heartbeat", {"seq": 3, "nt_connected": True})
        assert _pump(nt, lambda: nt.connected)
        # Bridge goes silent: disconnected after bridge_timeout_s.
        assert _pump(nt, lambda: not nt.connected, timeout=1.0)
    finally:
        bridge.close()
        nt.close()


def test_bridge_forwards_alliance_and_receives_perception_status():
    cfg = _bridge_cfg()
    nt = BridgeNT(cfg)
    nt.connect()
    bridge = _fake_bridge(cfg)
    try:
        bridge.send("heartbeat", {"seq": 1, "nt_connected": True})
        bridge.send("alliance", {"is_red": True})
        assert _pump(nt, lambda: nt.read_is_red_alliance() is True)
        nt.publish_perception({"pose_valid": False, "frame_counter": 3})
        nt.publish_table("Perception/viz", {"x": 1.5})
        got = {}
        deadline = time.monotonic() + 1.0
        while len(got) < 3 and time.monotonic() < deadline:
            for m in bridge.receive_all():
                got.setdefault(m["type"], m)
        assert got["perception_status"]["payload"]["frame_counter"] == 3
        assert got["table"]["table"] == "Perception/viz"
        assert "heartbeat" in got  # perception's own heartbeat
    finally:
        bridge.close()
        nt.close()
