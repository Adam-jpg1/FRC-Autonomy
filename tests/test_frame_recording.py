"""Timestamped camera recording, playback and timing diagnostics (no cameras)."""

import json
import os
import threading
import time

import numpy as np
import pytest

from frc_perception.config import CameraConfig
from frc_perception.frame_recording import (
    RecordingWriter, is_recording, read_index, read_manifest, timing_report,
)
from frc_perception.types import Frame


def _encode(image):
    return np.asarray(image, dtype=np.uint8).tobytes()


def _frame(cam, seq, ts, recv=None, epoch=0, shape=(4, 6)):
    return Frame(cam, seq, ts, np.full(shape, seq % 255, np.uint8),
                 receive_time=ts + 0.012 if recv is None else recv,
                 timestamp_source="driver_monotonic", timestamp_uncertainty_s=0.002,
                 epoch=epoch)


def test_roundtrip_keeps_capture_metadata(tmp_path):
    w = RecordingWriter(str(tmp_path), [{"name": "front"}, {"name": "rear"}], _encode)
    for i in range(5):
        w.submit(_frame("front", i + 1, 10.0 + i / 30))
        w.submit(_frame("rear", i + 1, 10.005 + i / 30))
    w.close()
    assert is_recording(str(tmp_path))
    assert [c["name"] for c in read_manifest(str(tmp_path))["cameras"]] == ["front", "rear"]
    front = read_index(str(tmp_path), "front")
    assert [e.seq for e in front] == [1, 2, 3, 4, 5]
    assert front[2].timestamp == pytest.approx(10.0 + 2 / 30)
    assert front[2].receive_time == pytest.approx(front[2].timestamp + 0.012)
    assert front[2].timestamp_source == "driver_monotonic"
    assert front[2].shape == [4, 6]
    assert os.path.isfile(os.path.join(str(tmp_path), front[2].file))
    assert w.stats()["written"] == 10 and w.stats()["dropped"] == 0


def test_refuses_to_overwrite_existing_recording(tmp_path):
    RecordingWriter(str(tmp_path), [], _encode).close()
    with pytest.raises(FileExistsError):
        RecordingWriter(str(tmp_path), [], _encode)


def test_full_queue_drops_without_blocking(tmp_path):
    gate = threading.Event()

    def slow_encode(image):
        gate.wait(5.0)
        return b"x"

    w = RecordingWriter(str(tmp_path), [], slow_encode, max_queue=2)
    w.start()
    started = time.monotonic()
    results = [w.submit(_frame("front", i + 1, float(i))) for i in range(20)]
    elapsed = time.monotonic() - started
    assert elapsed < 0.5          # never waits for the disk
    assert results.count(False) >= 16
    gate.set()
    w.close()
    s = w.stats()
    assert s["dropped"] == results.count(False)
    assert s["written"] + s["dropped"] == 20


def test_encode_failure_is_counted_not_raised(tmp_path):
    def bad(image):
        raise OSError("disk full")
    w = RecordingWriter(str(tmp_path), [], bad)
    w.submit(_frame("front", 1, 0.0))
    w.close()
    assert w.stats()["errors"] == 1 and "disk full" in w.stats()["last_error"]


def test_torn_last_index_line_is_ignored(tmp_path):
    w = RecordingWriter(str(tmp_path), [], _encode)
    w.submit(_frame("front", 1, 0.0))
    w.close()
    with open(tmp_path / "index.jsonl", "a") as f:
        f.write('{"camera": "front", "seq"')
    assert len(read_index(str(tmp_path))) == 1


def _entries(tmp_path, frames):
    w = RecordingWriter(str(tmp_path), [], _encode)
    for f in frames:
        w.submit(f)
    w.close()
    return read_index(str(tmp_path))


def test_timing_report_finds_drops_gaps_reconnects_and_skew(tmp_path):
    frames = []
    # front: 30 fps, seq 11 lost by the pipeline, a 0.2 s camera stall, a reconnect
    t = 0.0
    for seq in range(1, 21):
        if seq == 11:
            t += 1 / 30
            continue
        if seq == 15:
            t += 0.2
        frames.append(_frame("front", seq, t))
        t += 1 / 30
    frames.append(_frame("front", 21, t + 1.0, epoch=1))
    frames.append(_frame("front", 22, t + 1.0 + 1 / 30, epoch=1))
    # rear: same rate, offset 8 ms
    for seq in range(1, 21):
        frames.append(_frame("rear", seq, seq / 30 - 1 / 30 + 0.008))
    rep = timing_report(_entries(tmp_path, frames), nominal_fps={"front": 30, "rear": 30})
    front = rep["cameras"]["front"]
    assert front["seq_missing"] == 1
    assert front["reconnects"] == 1
    assert front["timing_gaps"] == 2          # the lost frame and the stall
    assert front["longest_gap_s"] == pytest.approx(0.2 + 1 / 30, abs=1e-6)
    assert front["receive_minus_timestamp_s"]["p50"] == pytest.approx(0.012)
    assert front["timestamp_sources"] == {"driver_monotonic": 21}
    rear = rep["cameras"]["rear"]
    assert rear["timing_gaps"] == 0 and rear["seq_missing"] == 0
    assert rear["measured_fps"] == pytest.approx(30.0, rel=1e-6)
    skew = rep["nearest_frame_skew_s"]["front|rear"]
    assert skew["p50"] == pytest.approx(0.008, abs=1e-6)


def test_timing_report_counts_non_increasing_timestamps(tmp_path):
    frames = [_frame("front", 1, 1.0), _frame("front", 2, 1.0), _frame("front", 3, 0.9)]
    rep = timing_report(_entries(tmp_path, frames))
    assert rep["cameras"]["front"]["non_increasing_timestamps"] == 2


# ----------------------------------------------------------- playback

def _decode_from(path):
    def decode(file_path):
        data = open(file_path, "rb").read()
        return np.frombuffer(data, np.uint8).reshape(4, 6)
    return decode


def test_recorded_source_preserves_spacing_order_and_metadata(tmp_path):
    from frc_perception.camera import RecordedSource

    frames = [_frame("front", s, 100.0 + 0.05 * (s - 1)) for s in range(1, 5)]
    frames.append(_frame("rear", 1, 100.0))
    _entries(tmp_path, frames)
    cfg = CameraConfig(name="front")
    src = RecordedSource(cfg, str(tmp_path), freshness_s=0.5, loop=False,
                         decode=_decode_from(str(tmp_path)))
    seen = []
    src.start()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not src.exhausted:
        f = src.read_latest()
        if f is not None and (not seen or f.seq != seen[-1].seq):
            seen.append(f)
        time.sleep(0.002)
    src.stop()
    f = src.read_latest()
    if f is not None and (not seen or f.seq != seen[-1].seq):
        seen.append(f)
    assert [f.seq for f in seen] == [1, 2, 3, 4]
    assert all(f.camera_id == "front" for f in seen)
    gaps = [b.timestamp - a.timestamp for a, b in zip(seen, seen[1:])]
    assert gaps == pytest.approx([0.05, 0.05, 0.05], abs=1e-9)   # recorded spacing kept
    assert seen[0].receive_time - seen[0].timestamp == pytest.approx(0.012)
    assert seen[0].timestamp_source == "recorded:driver_monotonic"
    assert seen[0].timestamp_uncertainty_s == pytest.approx(0.002)
    assert seen[1].image[0, 0] == 2
    # rebased into this process's monotonic clock, never in the future
    assert seen[-1].timestamp <= time.monotonic()


def test_recorded_source_loop_keeps_seq_unique(tmp_path):
    from frc_perception.camera import RecordedSource

    _entries(tmp_path, [_frame("front", s, 0.01 * s) for s in range(1, 4)])
    src = RecordedSource(CameraConfig(name="front"), str(tmp_path), freshness_s=0.5,
                         loop=True, decode=_decode_from(str(tmp_path)))
    seqs = []
    src.start()
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline and len(set(seqs)) < 8:
        f = src.read_latest()
        if f is not None and (not seqs or f.seq != seqs[-1]):
            seqs.append(f.seq)
        time.sleep(0.001)
    src.stop()
    assert len(seqs) >= 6
    assert seqs == sorted(seqs) and len(seqs) == len(set(seqs))


def test_build_camera_manager_uses_recording_for_replay_dir(tmp_path):
    from frc_perception.camera import RecordedSource, build_camera_manager

    _entries(tmp_path, [_frame("front", 1, 0.0)])
    mgr = build_camera_manager([CameraConfig(name="front")], 0.5,
                               replay_paths={"front": str(tmp_path)})
    assert isinstance(mgr.sources[0], RecordedSource)


def test_recording_module_imports_without_numpy_or_cv2():
    import subprocess
    import sys
    code = ("import sys\n"
            "class B:\n"
            "  def find_spec(self, n, p=None, t=None):\n"
            "    if n.split('.')[0] in ('numpy','cv2'): raise ImportError(n)\n"
            "sys.meta_path.insert(0, B())\n"
            "import importlib.util, pathlib\n"
            "spec = importlib.util.spec_from_file_location('fr', 'frc_perception/frame_recording.py')\n"
            "m = importlib.util.module_from_spec(spec); sys.modules['fr'] = m; spec.loader.exec_module(m)\n"
            "print('ok')\n")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert out.stdout.strip() == "ok", out.stderr
