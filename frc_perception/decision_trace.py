"""One versioned snapshot per decision, recorded and displayed OFF the control path.

Schema ``frc-decision/2`` -- one JSON object per control cycle (``/1`` logs still load)::

    schema, run_id, cycle, t                 identity + local monotonic time
    frames[]       camera, seq, epoch, timestamp, timestamp_source,
                   uncertainty_s, age_s      (which images this decision used)
    pose           valid; x, y, theta (NULL when invalid -- never a placeholder);
                   last_trusted {x, y, theta, t, age_s, source}; source,
                   invalid_reason, quality, odometry_age_s, tag_age_s,
                   estimate_time (when computed; not an age)
    tracks[]       id, kind, class, role, alliance, x/y (estimate),
                   observed_x/y (last measurement), predicted_x/y (now),
                   vx, vy, velocity_valid, age_s, freshness, hits, last_frame
    navigation     the navigator's own record: candidates with score terms
                   and rejection reasons, selected key, the EXACT path the
                   follower consumed (plan_id), obstacles, follower phase,
                   replan reason, planning time
    command        requested (navigation) / published (controller) / applied
                   (receiver feedback, ``null`` unless the receiver says so);
                   ack {status: acknowledged | previous | stale | none, ...}
                   says whether "applied" answers THIS cycle's heartbeat;
                   measured: robot-frame velocity from RIO odometry
    navigation.follower.path   the exact path the follower consumed
    visibility[]   camera field-of-view wedges: observed vs unseen space
    unknowns[]     explicit list of missing data -- never silently absent
    sim            OPTIONAL, evaluation only: simulated ground truth.  The
                   decision code never reads it.

The first line of every log file is a ``frc-decision-header/1`` record with
the run id, configuration id/hash, profile, field geometry id + sha256 and
the AprilTag layout identity, so a replay knows exactly what it shows.

Nothing here may delay driving.  :class:`DecisionRecorder` queues with
``put_nowait`` and DROPS (counting) when full; a background thread does all
JSON encoding and file I/O.  :class:`LatestOnlyPublisher` keeps only the
newest snapshot for the display and publishes from its own thread.
"""

from __future__ import annotations

import glob
import gzip
import hashlib
import json
import logging
import math
import os
import queue
import threading
import time
import uuid
from dataclasses import asdict, is_dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional

logger = logging.getLogger(__name__)

SCHEMA = "frc-decision/2"
#: Older logs this code still reads.
READABLE_SCHEMAS = ("frc-decision/1", SCHEMA)
HEADER_SCHEMA = "frc-decision-header/1"


def _clean(value: Any) -> Any:
    """JSON-safe: NaN/inf -> None, tuples -> lists, dataclasses -> dicts."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        return _clean(asdict(value))
    if hasattr(value, "value") and value.__class__.__module__.endswith("types"):
        return value.value  # Enum
    return value


def config_identity(cfg: Any) -> Dict[str, Any]:
    """Stable hash of the whole configuration (what the robot ran with)."""
    try:
        text = json.dumps(_clean(asdict(cfg)), sort_keys=True, default=str)
    except Exception:  # noqa: BLE001 - identity is best effort, never fatal
        text = repr(cfg)
    return {"config_sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
            "profile": getattr(cfg, "profile", "custom")}


def make_header(run_id: str, cfg: Any, geometry: Any = None, field_map: Any = None,
                extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    header = {
        "schema": HEADER_SCHEMA, "decision_schema": SCHEMA, "run_id": run_id,
        "created_unix": time.time(), **config_identity(cfg),
        "field_geometry": None if geometry is None else geometry.summary(),
        "tag_layout": None if field_map is None else {
            "path": getattr(field_map, "source_path", ""),
            "variant": getattr(field_map, "variant", "unknown"),
            "sha256": getattr(field_map, "sha256", ""),
            "length_m": field_map.length_m, "width_m": field_map.width_m,
        },
        "own_robot": {
            "radius_m": cfg.navigation.own_robot_radius_m,
            "drive_profile": cfg.navigation.drive_profile,
            "safety_margin_m": cfg.navigation.safety_margin_m,
        },
        # Display sizes. None = not configured: the viewer then draws an
        # explicitly ASSUMED size and says so.
        "dimensions": {
            "other_robot_radius_m": cfg.navigation.opponent_radius_m,
            "fuel_diameter_m": getattr(getattr(cfg, "detector", None), "fuel_diameter_m", None),
        },
    }
    if extra:
        header.update(extra)
    return _clean(header)


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


class DecisionRecorder:
    """Bounded, non-blocking JSONL writer with file rotation."""

    def __init__(self, directory: str, header: Dict[str, Any], queue_size: int = 256,
                 max_records: int = 36000, max_files: int = 10, synchronous: bool = False) -> None:
        self.directory = directory
        self.header = header
        self.max_records = max(1, max_records)
        self.max_files = max(1, max_files)
        self.synchronous = synchronous
        self.dropped = 0
        self.written = 0
        self.files: List[str] = []
        self._queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=max(1, queue_size))
        self._file = None
        self._in_file = 0
        self._thread: Optional[threading.Thread] = None
        os.makedirs(directory, exist_ok=True)
        if not synchronous:
            self._thread = threading.Thread(target=self._run, name="decision-recorder", daemon=True)
            self._thread.start()

    def submit(self, snapshot: Dict[str, Any]) -> bool:
        """Never blocks.  Returns False (and counts) if the record was dropped."""
        if self.synchronous:
            self._write(snapshot)
            return True
        try:
            self._queue.put_nowait(snapshot)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def close(self) -> None:
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._file is not None:
            self._file.close()
            self._file = None

    # -- writer thread -------------------------------------------------------

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                self._write(item)
            except Exception as exc:  # noqa: BLE001 - logging must never crash
                logger.warning("decision recorder write failed: %s", exc)

    def _open(self) -> None:
        if self._file is not None:
            self._file.close()
        name = os.path.join(self.directory, f"decisions-{self.header['run_id']}-{len(self.files):03d}.jsonl")
        self._file = open(name, "w", encoding="utf-8")
        self.files.append(name)
        self._file.write(json.dumps(self.header) + "\n")
        self._in_file = 0
        # Bounded on disk: keep only the newest max_files files of ANY run.
        existing = sorted(glob.glob(os.path.join(self.directory, "decisions-*.jsonl")), key=os.path.getmtime)
        for old in existing[:-self.max_files]:
            if old != name:
                try:
                    os.remove(old)
                except OSError:
                    pass

    def _write(self, snapshot: Dict[str, Any]) -> None:
        if self._file is None or self._in_file >= self.max_records:
            self._open()
        self._file.write(json.dumps(_clean(snapshot), separators=(",", ":")) + "\n")
        self._in_file += 1
        self.written += 1
        if self.synchronous:
            self._file.flush()


class LatestOnlyPublisher:
    """Publish only the NEWEST snapshot, from its own thread.

    ``offer`` overwrites a single slot and returns immediately; if the
    display is slow, intermediate snapshots are simply skipped.
    """

    def __init__(self, publish: Callable[[Dict[str, Any]], None], synchronous: bool = False) -> None:
        self._publish = publish
        self.synchronous = synchronous
        self.offered = 0
        self.published = 0
        self.skipped = 0
        self._slot: Optional[Dict[str, Any]] = None
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._stop = False
        self._thread: Optional[threading.Thread] = None
        if not synchronous:
            self._thread = threading.Thread(target=self._run, name="viz-publisher", daemon=True)
            self._thread.start()

    def offer(self, snapshot: Dict[str, Any]) -> None:
        self.offered += 1
        if self.synchronous:
            self._do(snapshot)
            return
        with self._lock:
            if self._slot is not None:
                self.skipped += 1
            self._slot = snapshot
        self._event.set()

    def _do(self, snapshot: Dict[str, Any]) -> None:
        try:
            self._publish(snapshot)
            self.published += 1
        except Exception as exc:  # noqa: BLE001 - display must never crash driving
            logger.debug("viz publish failed: %s", exc)

    def _run(self) -> None:
        while not self._stop:
            self._event.wait(0.5)
            self._event.clear()
            with self._lock:
                item, self._slot = self._slot, None
            if item is not None:
                self._do(item)

    def close(self) -> None:
        self._stop = True
        self._event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def viz_payload(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """NT4 keys for ``Perception/viz``: AdvantageScope-friendly arrays + JSON.

    ``robot_pose`` / ``target_pose`` are ``[x, y, theta_rad]``;
    ``plan_poses`` / ``trail_poses`` / ``robots_poses`` / ``fuel_poses`` are
    flat ``[x0, y0, th0, x1, ...]`` arrays (AdvantageScope's legacy Pose2d[]
    number-array form).  ``snapshot_json`` carries the full record for the
    decision inspector.  ``cycle`` lets a viewer match NT data to a log.
    """
    pose = snapshot.get("pose") or {}
    nav = snapshot.get("navigation") or {}
    plan = nav.get("plan") or {}
    follower = nav.get("follower") or {}
    # The path the follower consumed this cycle (falls back to the plan for
    # old records); empty when nothing is being followed.
    path = follower.get("path") or plan.get("path") or []
    flat_path: List[float] = []
    for i, p in enumerate(path):
        q = path[min(i + 1, len(path) - 1)] if len(path) > 1 else p
        r = path[i - 1] if i == len(path) - 1 and i > 0 else p
        a, b = (r, p) if i == len(path) - 1 and i > 0 else (p, q)
        flat_path += [float(p[0]), float(p[1]), math.atan2(b[1] - a[1], b[0] - a[0])]
    if pose.get("valid") and pose.get("x") is not None:
        robot_pose = [pose["x"], pose["y"], pose["theta"]]
    else:
        # Never a placeholder: an invalid pose publishes NO robot pose.  The
        # last trusted one (with its age) is in snapshot_json.
        robot_pose = []
    robots: List[float] = []
    fuel: List[float] = []
    for t in snapshot.get("tracks", []):
        (robots if t.get("kind") == "robot" else fuel).extend([t["x"], t["y"], 0.0])
    trail: List[float] = []
    for p in snapshot.get("trail", []):
        trail += [p[0], p[1], p[2]]
    target = None
    for c in nav.get("candidates", []):
        if c.get("selected"):
            target = [c["x"], c["y"], 0.0]
    return {
        "cycle": int(snapshot.get("cycle", 0)),
        "schema": SCHEMA,
        "robot_pose": robot_pose,
        "pose_valid": bool(pose.get("valid")),
        "plan_id": int(plan.get("plan_id", -1)),
        "plan_poses": flat_path,
        "trail_poses": trail,
        "robots_poses": robots,
        "fuel_poses": fuel,
        "target_pose": target or [],
        "decision": str((nav.get("motion") or {}).get("reason", "")),
        "stop_reason": str((nav.get("motion") or {}).get("stop_reason", "")),
        "snapshot_json": json.dumps(_clean(snapshot), separators=(",", ":")),
    }


# -- reading ----------------------------------------------------------------

def read_log(paths: Iterable[str]) -> Iterator[Dict[str, Any]]:
    """Yield header and snapshot records from one or more JSONL files.

    A truncated last line (power loss mid-write) is skipped, not fatal.
    """
    for path in paths:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("skipping unreadable line in %s", path)


def load_run(path_or_dir: str) -> Dict[str, Any]:
    """{header, snapshots} for a log file, or the newest run in a directory."""
    if os.path.isdir(path_or_dir):
        pattern = os.path.join(path_or_dir, "decisions-*.jsonl")
        files = glob.glob(pattern)
        files.extend(p for p in glob.glob(pattern + ".gz") if not os.path.exists(p[:-3]))
        files.sort(key=os.path.getmtime)
        if not files:
            raise FileNotFoundError(f"no decision logs in {path_or_dir}")
        run = os.path.basename(files[-1]).split("-")
        prefix = "-".join(run[:-1])
        files = sorted(f for f in files if os.path.basename(f).startswith(prefix))
    else:
        files = [path_or_dir]
    header = None
    snapshots = []
    for record in read_log(files):
        if record.get("schema") == HEADER_SCHEMA:
            header = header or record
        elif record.get("schema") in READABLE_SCHEMAS:
            snapshots.append(record)
    return {"header": header, "snapshots": snapshots, "files": files}


__all__ = [
    "DecisionRecorder",
    "HEADER_SCHEMA",
    "READABLE_SCHEMAS",
    "LatestOnlyPublisher",
    "SCHEMA",
    "config_identity",
    "load_run",
    "make_header",
    "new_run_id",
    "read_log",
    "viz_payload",
]
