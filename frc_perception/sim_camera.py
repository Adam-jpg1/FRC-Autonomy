"""Frame-free simulated colour camera (``camera.backend = "sim"``).

The ONLY module in the pipeline allowed to read simulator ground truth
(ROUND2 plan, spec 4.5).  It turns the simulator's true robot pose, FUEL
positions and other robots into the ``Detection`` boxes the YOLO detector
would produce, through the configured intrinsics, distortion and mount.
Everything downstream -- ranging, the airborne/in-robot FUEL rejection,
tracking, navigation and goal output -- is the real code, fed only these
boxes.

What it models (all values in :class:`SimCameraConfig`, all of them
simulation assumptions until ``scripts/compare_sim_to_real.py`` replaces
them with measurements):

* field of view and image bounds (boxes cut by the image edge are kept only
  if enough of them is visible, and then ranged from the truncated box --
  as the real camera would be);
* detection probability falling with distance, and a hard range limit;
* occlusion: an object more than ``occlusion_hide_fraction`` covered by a
  NEARER robot's body is not detected (a depth test on projected boxes);
* box-edge noise, missed detections and Poisson false positives;
* capture latency with jitter and dropped frames: frames are stamped with
  their capture time and only delivered once the latency has elapsed;
* FUEL that is lifted (in a hopper, or in the air) is drawn where it really
  is, so its box bottom is above the floor and the pipeline mis-ranges or
  rejects it exactly like a real image;
* bumper classes follow each robot's alliance (``bumper_red`` /
  ``bumper_blue``), or the generic ``robot`` class for single-class weights.

What it does NOT model: what the image looks like (lighting, blur,
colour), so it cannot test the detector itself.  That is the "rendered"
backend's job.  The ground truth arrives over NT with its own small delay,
so the "capture" pose is the newest truth sample, not an exact one.
"""

from __future__ import annotations

import math
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Sequence, Tuple

import numpy as np

from . import geometry
from .config import (
    CLASS_BUMPER_BLUE,
    CLASS_BUMPER_RED,
    CLASS_FUEL,
    CLASS_ROBOT,
    CameraConfig,
    SimCameraConfig,
)
from .camera import FrameSource
from .types import CameraHealth, Detection, DetectorHealth, Frame


@dataclass(frozen=True)
class SimTruth:
    """One simulator ground-truth sample (blue-origin field frame).

    pose:   our robot (x, y, heading rad)
    fuel:   (x, y, z) of each FUEL centre; z below the ball radius means resting
    robots: (x, y, heading rad, is_red) of each OTHER robot
    time:   Jetson monotonic time the sample was received
    """

    pose: Tuple[float, float, float]
    fuel: Tuple[Tuple[float, float, float], ...]
    robots: Tuple[Tuple[float, float, float, bool], ...]
    time: float
    sequence: int = 1


def truth_from_topics(pose_raw: bytes, fuel: Sequence[float], robots: Sequence[float],
                      now: float) -> Optional[SimTruth]:
    """Decode Sim/TruePose (Pose2d struct), Sim/Fuel [x,y,z,...], Sim/Robots [x,y,h,isRed,...]."""
    from .nt_structs import StructDecodeError, decode_pose2d

    try:
        pose = decode_pose2d(bytes(pose_raw))
    except StructDecodeError:
        return None
    f = list(fuel)
    r = list(robots)
    return SimTruth(
        pose=tuple(float(v) for v in pose),  # type: ignore[arg-type]
        fuel=tuple((float(f[i]), float(f[i + 1]), float(f[i + 2])) for i in range(0, len(f) - 2, 3)),
        robots=tuple((float(r[i]), float(r[i + 1]), float(r[i + 2]), r[i + 3] >= 0.5)
                     for i in range(0, len(r) - 3, 4)),
        time=float(now),
    )


def truth_from_sample(values, stamp):
    if len(values) < 5 or not all(math.isfinite(v) for v in values):
        return None
    seq, x, y, theta, count = values[:5]
    if count < 0 or count != int(count) or seq < 1 or seq != int(seq):
        return None
    end = 5 + 3 * int(count)
    if end > len(values) or (len(values) - end) % 4:
        return None
    return SimTruth((x, y, theta),
                    tuple(tuple(values[i:i + 3]) for i in range(5, end, 3)),
                    tuple((values[i], values[i+1], values[i+2], bool(values[i+3]))
                          for i in range(end, len(values), 4)), stamp, int(seq))


def truth_to_row(truth: SimTruth) -> dict:
    """JSON body of the bridge's ``sim_truth`` message (millimetre precision)."""
    return {
        "sample_time": truth.time,
        "sequence": truth.sequence,
        "pose": [round(v, 4) for v in truth.pose],
        "fuel": [round(v, 3) for p in truth.fuel for v in p],
        "robots": [round(float(v), 4) for r in truth.robots for v in r],
    }


def truth_from_row(row: dict, now: float) -> Optional[SimTruth]:
    try:
        pose, fuel, robots = row["pose"], row["fuel"], row["robots"]
        stamp = float(row["sample_time"])
        if len(pose) != 3 or len(fuel) % 3 or not math.isfinite(stamp):
            return None
        return truth_from_sample([row["sequence"], *pose, len(fuel)//3, *fuel, *robots], stamp)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def eval_render_pose(frame) -> Optional[Tuple[float, float, float]]:
    """SIMULATION, EVALUATION ONLY: the true pose a synthetic frame was
    rendered from, or None for any other frame.  Only diagnostic logging
    calls this; no decision code may use it."""
    image = getattr(frame, "image", None)
    if not isinstance(image, SimImage):
        return None
    return tuple(float(v) for v in image.truth.pose)  # type: ignore[return-value]


class SimImage:
    """Stands in for the image array: shape for the scheduler, scene for the detector."""

    def __init__(self, truth: SimTruth, cam: CameraConfig) -> None:
        self.truth = truth
        self.cam = cam
        self.shape = (cam.height, cam.width, 3)


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

_SPHERE_DIRS = np.array(
    [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
     if (dx, dy, dz) != (0, 0, 0)], dtype=float)
_SPHERE_DIRS /= np.linalg.norm(_SPHERE_DIRS, axis=1, keepdims=True)


def _distort(x: np.ndarray, y: np.ndarray, dist: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Forward OpenCV radial-tangential model; inverse of geometry.undistort_pixel."""
    return geometry.distort_normalized(x, y, dist)


class _Projector:
    """Field-frame points -> pixels and depth, for one camera at one robot pose."""

    MIN_DEPTH_M = 0.05

    def __init__(self, cam: CameraConfig, pose: Tuple[float, float, float]) -> None:
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        field_to_robot = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        robot_to_cam = geometry.camera_to_robot_rotation(cam).T
        self.rotation = robot_to_cam @ field_to_robot
        cam_in_robot = np.array([cam.mount_x_m, cam.mount_y_m, cam.mount_z_m])
        cam_in_field = np.array([x, y, 0.0]) + field_to_robot.T @ cam_in_robot
        self.origin = cam_in_field
        self.fx, self.fy, self.cx, self.cy = cam.effective_intrinsics()
        self.dist = cam.dist_coeffs

    def camera_points(self, field_points: np.ndarray) -> np.ndarray:
        return (field_points - self.origin) @ self.rotation.T

    def boxes(self, points):
        """Vectorized box() for an inventory of identical sampled spheres."""
        camera = self.camera_points(points)
        z = camera[..., 2]
        front = z > self.MIN_DEPTH_M
        divisor = np.where(front, z, 1.)
        x, y = _distort(camera[..., 0]/divisor, camera[..., 1]/divisor, self.dist)
        u, v = self.fx*x + self.cx, self.fy*y + self.cy
        def low(values):
            return np.where(front, values, np.inf).min(axis=1)
        values = np.stack([low(u), low(v), -low(-u), -low(-v), low(z)], axis=1)
        for row in values.tolist():
            yield tuple(row) if math.isfinite(row[4]) else None

    def box(self, field_points: np.ndarray) -> Optional[Tuple[float, float, float, float, float]]:
        """Bounding box (x1, y1, x2, y2) of the points in front of the camera, plus nearest depth."""
        pc = self.camera_points(field_points)
        front = pc[pc[:, 2] > self.MIN_DEPTH_M]
        if len(front) == 0:
            return None
        xn, yn = front[:, 0] / front[:, 2], front[:, 1] / front[:, 2]
        xd, yd = _distort(xn, yn, self.dist)
        u = self.fx * xd + self.cx
        v = self.fy * yd + self.cy
        return float(u.min()), float(v.min()), float(u.max()), float(v.max()), float(front[:, 2].min())


def _cuboid(x: float, y: float, heading: float, size: float, z0: float, z1: float) -> np.ndarray:
    h = size / 2.0
    c, s = math.cos(heading), math.sin(heading)
    corners = []
    for dx in (-h, h):
        for dy in (-h, h):
            for z in (z0, z1):
                corners.append((x + c * dx - s * dy, y + s * dx + c * dy, z))
    return np.array(corners, dtype=float)


def _clip(box, w: int, h: int):
    x1, y1, x2, y2 = box
    return max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)


def _area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _covered_fraction(box, occluders: List[Tuple[float, float, float, float]]) -> float:
    if not occluders or _area(box) <= 0.0:
        return 0.0
    xs = np.linspace(box[0], box[2], 7)
    ys = np.linspace(box[1], box[3], 7)
    gx, gy = np.meshgrid(xs, ys)
    covered = np.zeros_like(gx, dtype=bool)
    for o in occluders:
        covered |= (gx >= o[0]) & (gx <= o[2]) & (gy >= o[1]) & (gy <= o[3])
    return float(covered.mean())


def _detect_probability(distance: float, sc: SimCameraConfig) -> float:
    if distance > sc.max_range_m:
        return 0.0
    if distance <= sc.near_range_m:
        return sc.detect_prob_near
    if distance >= sc.far_range_m:
        return sc.detect_prob_far
    t = (distance - sc.near_range_m) / max(1e-9, sc.far_range_m - sc.near_range_m)
    return sc.detect_prob_near + t * (sc.detect_prob_far - sc.detect_prob_near)


def detections_for(
    truth: SimTruth,
    cam: CameraConfig,
    sc: SimCameraConfig,
    class_names: Sequence[str],
    rng: np.random.Generator,
    frame_sequence: int = 0,
    capture_timestamp: float = 0.0,
) -> List[Detection]:
    """The boxes the configured camera would report for this ground truth."""
    proj = _Projector(cam, truth.pose)
    w, h = cam.width, cam.height
    single_class = CLASS_ROBOT in class_names
    ox, oy = truth.pose[0], truth.pose[1]

    # Every other robot: its whole body (for occlusion) and its bumper band (the label).
    targets = []  # (distance, class, raw box, depth, robot index or -1)
    occluders = []  # (depth, clipped body box, robot index)
    for index, (rx, ry, rh, is_red) in enumerate(truth.robots):
        body = proj.box(_cuboid(rx, ry, rh, sc.robot_bumper_size_m, 0.0, sc.robot_body_height_m))
        if body is not None:
            occluders.append((body[4], _clip(body[:4], w, h), index))
        band = proj.box(_cuboid(rx, ry, rh, sc.robot_bumper_size_m, sc.bumper_bottom_m, sc.bumper_top_m))
        if band is None:
            continue
        name = CLASS_ROBOT if single_class else (CLASS_BUMPER_RED if is_red else CLASS_BUMPER_BLUE)
        if name in class_names:
            targets.append((math.hypot(rx - ox, ry - oy), name, band[:4], band[4], index))
    if CLASS_FUEL in class_names and len(truth.fuel):
        centers = np.array(truth.fuel, dtype=float, copy=True)
        centers[:, 2] = np.maximum(centers[:, 2], sc.fuel_radius_m)
        points = centers[:, None, :] + sc.fuel_radius_m * _SPHERE_DIRS
        # Keep inventory order, including occlusion and RNG consumption.
        boxes = proj.boxes(points) if len(points) >= 8 else map(proj.box, points)
        for (fx, fy, _), box in zip(truth.fuel, boxes):
            if box is not None:
                targets.append((math.hypot(fx - ox, fy - oy), CLASS_FUEL, box[:4], box[4], -1))

    out: List[Detection] = []
    for distance, name, raw, depth, owner in targets:
        clipped = _clip(raw, w, h)
        full = _area(raw)
        if full <= 0.0 or _area(clipped) / full < sc.min_visible_fraction:
            continue
        if min(clipped[2] - clipped[0], clipped[3] - clipped[1]) < sc.min_box_px:
            continue
        # A robot never hides its own bumper; only NEARER bodies occlude.
        nearer = [o for d, o, i in occluders if i != owner and d < depth - 0.05]
        if _covered_fraction(clipped, nearer) > sc.occlusion_hide_fraction:
            continue
        if rng.random() >= _detect_probability(distance, sc):
            continue
        noise = rng.normal(0.0, sc.box_noise_px, 4) if sc.box_noise_px > 0 else np.zeros(4)
        x1, y1, x2, y2 = (clipped[i] + noise[i] for i in range(4))
        x1, x2 = sorted((min(max(x1, 0.0), w), min(max(x2, 0.0), w)))
        y1, y2 = sorted((min(max(y1, 0.0), h), min(max(y2, 0.0), h)))
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            continue
        confidence = float(np.clip(0.92 - 0.04 * distance + rng.normal(0.0, 0.02), 0.55, 0.99))
        out.append(Detection(name, confidence, x1, y1, x2, y2, cam.name,
                             frame_sequence, capture_timestamp))

    if CLASS_FUEL in class_names and sc.false_positives_per_frame > 0:
        for _ in range(int(rng.poisson(sc.false_positives_per_frame))):
            size = float(rng.uniform(10.0, 40.0))
            x1 = float(rng.uniform(0.0, w - size))
            y1 = float(rng.uniform(h / 2.0, h - size))
            out.append(Detection(CLASS_FUEL, float(rng.uniform(0.41, 0.49)), x1, y1,
                                 x1 + size, y1 + size, cam.name, frame_sequence, capture_timestamp))
    return out


# ---------------------------------------------------------------------------
# FrameSource and detector backends
# ---------------------------------------------------------------------------


class SimFrameSource(FrameSource):
    """Produces frames at ``fps`` from the newest ground truth, released after latency."""

    def __init__(
        self,
        cam: CameraConfig,
        sc: SimCameraConfig,
        feed: Callable[[], Optional[SimTruth]],
        clock: Callable[[], float] = time.monotonic,
        freshness_s: float = 0.25,
    ) -> None:
        self.name = cam.name
        self.cam = cam
        self.sc = sc
        self.feed = feed
        self.clock = clock
        self.freshness_s = freshness_s
        self._rng = np.random.default_rng([sc.seed, zlib.crc32(cam.name.encode()), 1])
        self._pending: Deque[Tuple[float, Frame]] = deque()
        self._latest: Optional[Frame] = None
        self._next_capture: Optional[float] = None
        self._last_sample_time = -math.inf
        self._last_sample_seq = None
        self._seq = 0
        self._captured = 0
        self._dropped = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_error = ""

    def start(self) -> None:
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name=f"simcam-{self.name}", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll()
            self._stop.wait(0.005)

    def poll(self) -> None:
        """Capture every frame due by now and release every frame whose latency has elapsed."""
        now = self.clock()
        period = 1.0 / self.sc.fps
        if self._next_capture is None:
            self._next_capture = now
        with self._lock:
            while self._next_capture <= now:
                self._next_capture = now + period
                truth = self.feed()
                if truth is None:
                    self._last_error = "no simulator ground truth (is Sim/TruePose published?)"
                    continue
                capture_t = truth.time
                repeated = truth.sequence > 0 and truth.sequence == self._last_sample_seq
                if repeated or not 0 <= now - capture_t <= self.freshness_s or capture_t <= self._last_sample_time:
                    self._last_error = "stale or duplicate simulator ground truth"
                    continue
                self._last_sample_time = capture_t
                self._last_sample_seq = truth.sequence
                self._last_error = ""
                if self._rng.random() < self.sc.frame_drop_prob:
                    self._dropped += 1
                    continue
                latency = max(0.0, self._rng.normal(self.sc.latency_mean_s, self.sc.latency_jitter_s)
                              if self.sc.latency_jitter_s > 0 else self.sc.latency_mean_s)
                self._seq += 1
                frame = Frame(camera_id=self.name, seq=self._seq, timestamp=capture_t,
                              image=SimImage(truth, self.cam), receive_time=capture_t + latency,
                              timestamp_source="synthetic", timestamp_uncertainty_s=0.0)
                self._pending.append((capture_t + latency, frame))
            while self._pending and self._pending[0][0] <= now:
                _, frame = self._pending.popleft()
                if self._latest is None or frame.seq > self._latest.seq:
                    self._latest = frame
                    self._captured += 1

    def read_latest(self) -> Optional[Frame]:
        with self._lock:
            return self._latest

    def health(self) -> CameraHealth:
        now = self.clock()
        with self._lock:
            latest = self._latest
            age = now - latest.timestamp if latest is not None else float("inf")
            return CameraHealth(
                name=self.name, opened=True, healthy=age <= self.freshness_s,
                fps=self.sc.fps if age <= self.freshness_s else 0.0,
                frames_captured=self._captured, frames_dropped=self._dropped,
                last_frame_age_s=age, last_error=self._last_error,
            )


class SimDetector:
    """Drop-in for YoloDetector when the object cameras are simulated."""

    def __init__(self, class_names: Sequence[str], sc: SimCameraConfig) -> None:
        self.class_names = tuple(class_names)
        self.sc = sc
        self._model = self  # the scheduler only checks that a model is loaded
        self.mono_cameras: set = set()
        self.last_latency_ms = 0.0
        self.last_preprocess_ms = 0.0
        self.last_postprocess_ms = 0.0
        self.load_error = ""

    def load(self) -> bool:
        return True

    def close(self) -> None:
        pass

    def healthy(self) -> bool:
        return True

    def health(self) -> DetectorHealth:
        return DetectorHealth(backend="sim", loaded=True, healthy=True, classes_ok=True,
                              class_report="simulated detector: " + ", ".join(self.class_names),
                              model_path="(simulated: no weights)")

    def predict(self, frame: Frame, camera_id: str = "", capture_timestamp: float = 0.0) -> List[Detection]:
        image = frame.image
        if not isinstance(image, SimImage):
            return []
        rng = np.random.default_rng([self.sc.seed, zlib.crc32(frame.camera_id.encode()), 2, frame.seq])
        return detections_for(image.truth, image.cam, self.sc, self.class_names, rng,
                              frame.seq, capture_timestamp or frame.timestamp)


__all__ = ["SimDetector", "SimFrameSource", "SimImage", "SimTruth", "detections_for",
           "truth_from_row", "truth_from_topics", "truth_to_row", "eval_render_pose"]
