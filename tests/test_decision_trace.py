"""Decision records: bounded, non-blocking, replayable (requirement 7)."""

import json
import os
import threading
import time

from frc_perception.decision_trace import (
    DecisionRecorder, LatestOnlyPublisher, load_run, viz_payload,
)

HEADER = {"schema": "frc-decision-header/1", "run_id": "test-run", "config_sha256": "x"}


def snap(cycle):
    return {"schema": "frc-decision/1", "run_id": "test-run", "cycle": cycle, "t": cycle * 0.02,
            "pose": {"x": 1.0, "y": 2.0, "theta": 0.1, "valid": True},
            "navigation": {"plan": {"plan_id": 3, "path": [[1, 2], [3, 4]]},
                           "candidates": [{"x": 3, "y": 4, "selected": True}],
                           "motion": {"reason": "drive", "stop_reason": ""}},
            "tracks": [{"kind": "robot", "x": 5, "y": 5}], "value": float("nan")}


def test_recorder_never_blocks_and_counts_drops(tmp_path):
    gate = threading.Event()
    recorder = DecisionRecorder(str(tmp_path), HEADER, queue_size=4)
    original = recorder._write
    recorder._write = lambda s: (gate.wait(), original(s))  # a stalled disk
    started = time.perf_counter()
    for i in range(50):
        recorder.submit(snap(i))
    elapsed = time.perf_counter() - started
    assert elapsed < 0.05, "submitting must never wait for I/O"
    assert recorder.dropped >= 40
    gate.set()
    recorder.close()


def test_recorder_rotates_bounds_and_replays(tmp_path):
    recorder = DecisionRecorder(str(tmp_path), HEADER, max_records=10, max_files=2, synchronous=True)
    for i in range(35):
        recorder.submit(snap(i))
    recorder.close()
    files = sorted(os.listdir(tmp_path))
    assert len(files) == 2  # bounded on disk
    run = load_run(str(tmp_path))
    assert run["header"]["run_id"] == "test-run"
    assert [s["cycle"] for s in run["snapshots"]] == list(range(20, 35))
    assert run["snapshots"][0]["value"] is None  # NaN written as null, still valid JSON


def test_truncated_last_line_is_skipped(tmp_path):
    recorder = DecisionRecorder(str(tmp_path), HEADER, synchronous=True)
    recorder.submit(snap(1))
    recorder.close()
    path = os.path.join(tmp_path, os.listdir(tmp_path)[0])
    with open(path, "a") as handle:
        handle.write('{"schema": "frc-decision/1", "cyc')
    assert [s["cycle"] for s in load_run(path)["snapshots"]] == [1]


def test_latest_only_publisher_skips_instead_of_queueing():
    seen = []
    gate = threading.Event()
    publisher = LatestOnlyPublisher(lambda s: (gate.wait(), seen.append(s["cycle"])))
    for i in range(100):
        publisher.offer(snap(i))
    gate.set()
    time.sleep(0.2)
    publisher.close()
    assert seen[-1] == 99 and len(seen) < 10 and publisher.skipped > 80


def test_viz_payload_carries_the_cycle_and_the_consumed_plan():
    payload = viz_payload(dict(snap(7), trail=[[0, 0, 0], [1, 1, 0]]))
    assert payload["cycle"] == 7 and payload["plan_id"] == 3
    assert payload["plan_poses"] == [1.0, 2.0, 0.1, 3.0, 4.0, 0.1]
    assert json.loads(payload["snapshot_json"])["cycle"] == 7
    assert payload["target_pose"] == [3, 4, 0.0]
