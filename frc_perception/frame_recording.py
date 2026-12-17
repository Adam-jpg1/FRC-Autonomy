"""Timestamped multi-camera frame recording, playback index and timing report.

A recording is a directory::

    recording.json            manifest: format version, cameras, start time
    index.jsonl               one line per saved frame (all cameras)
    <camera>/<seq>.png        lossless image, mono kept mono

Each index line keeps the frame's capture ``timestamp``, ``receive_time``,
``timestamp_source``, ``timestamp_uncertainty_s``, ``seq`` and ``epoch`` exactly
as the live pipeline produced them, so timing problems seen on the robot
(drops, reconnects, latency, camera-to-camera skew) can be studied and
replayed later without the hardware.

Recording never blocks the caller: frames go into a bounded queue drained
by a writer thread, and a full queue counts a dropped frame instead of
waiting.  The writer is meant for bring-up and data collection; it is not
enabled in the competition control loop.

This module imports only the standard library.  Image encoding is supplied
by the caller (``encode``), so it stays testable without OpenCV.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

FORMAT_VERSION = 1
MANIFEST = "recording.json"
INDEX = "index.jsonl"


@dataclass
class FrameIndexEntry:
    camera: str
    seq: int
    epoch: int
    timestamp: float
    receive_time: Optional[float]
    timestamp_source: str
    timestamp_uncertainty_s: float
    file: str
    shape: Optional[List[int]] = None


def is_recording(path: str) -> bool:
    return os.path.isfile(os.path.join(path, MANIFEST))


def read_manifest(path: str) -> Dict[str, Any]:
    with open(os.path.join(path, MANIFEST)) as handle:
        manifest = json.load(handle)
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{path}: recording format {manifest.get('format_version')!r}, expected {FORMAT_VERSION}")
    return manifest


def read_index(path: str, camera: Optional[str] = None) -> List[FrameIndexEntry]:
    entries: List[FrameIndexEntry] = []
    index_path = os.path.join(path, INDEX)
    if not os.path.isfile(index_path):
        return entries
    with open(index_path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a torn last line after a power cut
            if camera is not None and row.get("camera") != camera:
                continue
            entries.append(FrameIndexEntry(**row))
    return entries


class RecordingWriter:
    """Non-blocking writer.  ``submit(frame)`` returns False when it dropped."""

    def __init__(
        self,
        path: str,
        cameras: Sequence[Dict[str, Any]],
        encode: Callable[[Any], bytes],
        extension: str = ".png",
        max_queue: int = 64,
        notes: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.path = path
        self._encode = encode
        self._extension = extension
        self._queue: "queue.Queue[Any]" = queue.Queue(maxsize=max(1, int(max_queue)))
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.submitted = 0
        self.dropped = 0
        self.written = 0
        self.errors = 0
        self.last_error: Optional[str] = None
        os.makedirs(path, exist_ok=True)
        if os.path.exists(os.path.join(path, INDEX)):
            raise FileExistsError(f"{path} already holds a recording")
        manifest = {
            "format_version": FORMAT_VERSION,
            "created_wall_time": time.time(),
            "created_monotonic": time.monotonic(),
            "cameras": list(cameras),
            "notes": dict(notes or {}),
        }
        with open(os.path.join(path, MANIFEST), "w") as handle:
            json.dump(manifest, handle, indent=2)
        self._index = open(os.path.join(path, INDEX), "a")

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="frame-recorder", daemon=True)
            self._thread.start()

    def submit(self, frame: Any) -> bool:
        with self._lock:
            self.submitted += 1
        try:
            self._queue.put_nowait(frame)
            return True
        except queue.Full:
            with self._lock:
                self.dropped += 1
            return False

    def close(self, timeout_s: float = 5.0) -> None:
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=timeout_s)
            self._thread = None
        else:
            self._drain()
        self._index.close()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {"submitted": self.submitted, "written": self.written,
                    "dropped": self.dropped, "errors": self.errors,
                    "last_error": self.last_error}

    def _run(self) -> None:
        while True:
            frame = self._queue.get()
            if frame is None:
                return
            self._write(frame)

    def _drain(self) -> None:
        while True:
            try:
                frame = self._queue.get_nowait()
            except queue.Empty:
                return
            if frame is not None:
                self._write(frame)

    def _write(self, frame: Any) -> None:
        camera = str(frame.camera_id)
        rel = os.path.join(camera, f"{int(frame.seq):08d}{self._extension}")
        try:
            data = self._encode(frame.image)
            os.makedirs(os.path.join(self.path, camera), exist_ok=True)
            with open(os.path.join(self.path, rel), "wb") as handle:
                handle.write(data)
            shape = getattr(frame.image, "shape", None)
            entry = FrameIndexEntry(
                camera=camera, seq=int(frame.seq), epoch=int(getattr(frame, "epoch", 0)),
                timestamp=float(frame.timestamp),
                receive_time=(None if frame.receive_time is None else float(frame.receive_time)),
                timestamp_source=str(getattr(frame, "timestamp_source", "unknown")),
                timestamp_uncertainty_s=float(getattr(frame, "timestamp_uncertainty_s", 0.0)),
                file=rel, shape=None if shape is None else [int(v) for v in shape])
            self._index.write(json.dumps(asdict(entry)) + "\n")
            self._index.flush()
            with self._lock:
                self.written += 1
        except Exception as exc:  # noqa: BLE001 - a full disk must not kill capture
            with self._lock:
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"


# ----------------------------------------------------------------- report

def _quantile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _summary(values: Sequence[float]) -> Optional[Dict[str, float]]:
    if not values:
        return None
    return {"n": len(values), "p50": _quantile(values, 0.5), "p95": _quantile(values, 0.95),
            "max": max(values)}


def timing_report(
    entries: Iterable[FrameIndexEntry],
    nominal_fps: Optional[Dict[str, float]] = None,
    gap_factor: float = 1.5,
) -> Dict[str, Any]:
    """Per-camera frame timing and camera-to-camera skew of a recording.

    ``gap_factor``: an interval longer than this many nominal periods (or
    median periods when no nominal rate is given) counts as a timing gap.
    Gaps and seq jumps are reported separately: a seq jump means the driver
    delivered a frame the pipeline never saw; a timing gap without one means
    the camera itself delivered late.
    """
    nominal_fps = nominal_fps or {}
    by_camera: Dict[str, List[FrameIndexEntry]] = {}
    for entry in entries:
        by_camera.setdefault(entry.camera, []).append(entry)
    cameras: Dict[str, Any] = {}
    for name, rows in sorted(by_camera.items()):
        rows.sort(key=lambda r: (r.epoch, r.seq))
        intervals = []
        backwards = 0
        seq_missing = 0
        epochs = sorted({r.epoch for r in rows})
        for a, b in zip(rows, rows[1:]):
            if b.epoch != a.epoch:
                continue
            dt = b.timestamp - a.timestamp
            if dt <= 0.0:
                backwards += 1
            else:
                intervals.append(dt)
            if b.seq > a.seq + 1:
                seq_missing += b.seq - a.seq - 1
        fps = nominal_fps.get(name)
        period = (1.0 / fps) if fps else _quantile(intervals, 0.5)
        gaps = [dt for dt in intervals if period and dt > gap_factor * period]
        latency = [r.receive_time - r.timestamp for r in rows if r.receive_time is not None]
        duration = rows[-1].timestamp - rows[0].timestamp if len(rows) > 1 else 0.0
        sources: Dict[str, int] = {}
        for r in rows:
            sources[r.timestamp_source] = sources.get(r.timestamp_source, 0) + 1
        cameras[name] = {
            "frames": len(rows),
            "duration_s": duration,
            "measured_fps": (len(rows) - 1) / duration if duration > 0 else None,
            "nominal_fps": fps,
            "interval_s": _summary(intervals),
            "timing_gaps": len(gaps),
            "longest_gap_s": max(gaps) if gaps else None,
            "seq_missing": seq_missing,
            "non_increasing_timestamps": backwards,
            "reconnects": max(0, len(epochs) - 1),
            "receive_minus_timestamp_s": _summary(latency),
            "max_timestamp_uncertainty_s": max(r.timestamp_uncertainty_s for r in rows),
            "timestamp_sources": sources,
        }
    skew: Dict[str, Any] = {}
    names = sorted(by_camera)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            tb = sorted(r.timestamp for r in by_camera[b])
            diffs = []
            for r in by_camera[a]:
                diffs.append(_nearest_abs(tb, r.timestamp))
            skew[f"{a}|{b}"] = _summary([d for d in diffs if d is not None])
    return {"cameras": cameras, "nearest_frame_skew_s": skew}


def _nearest_abs(sorted_times: List[float], t: float) -> Optional[float]:
    if not sorted_times:
        return None
    lo, hi = 0, len(sorted_times)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_times[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    best = None
    for j in (lo - 1, lo):
        if 0 <= j < len(sorted_times):
            d = abs(sorted_times[j] - t)
            best = d if best is None or d < best else best
    return best


__all__ = [
    "FORMAT_VERSION", "FrameIndexEntry", "RecordingWriter", "is_recording",
    "read_index", "read_manifest", "timing_report",
]
