"""Shared data types for every layer of the perception stack.

These are deliberately dumb containers: no I/O, no hardware, no numpy
requirement beyond plain floats.  Every layer boundary in the pipeline
(cameras -> detection -> geometry -> localization -> world model ->
navigation -> controller -> NetworkTables) passes one of these types, so
a layer can be unit tested by constructing its inputs by hand.

UNITS (everywhere in this package unless a name ends in `_deg`):
    distance  meters
    angle     radians, counter-clockwise positive
    time      seconds, from ``time.monotonic()`` unless named ``rio_*``
    speed     meters/second, radians/second

FRAMES:
    robot   +X forward, +Y left, +Z up, origin at the robot center on
            the floor.  ``theta`` is CCW-positive.
    field   WPILib blue-origin: origin at the blue-alliance right-hand
            corner, +X toward the red alliance wall, +Y left when
            standing at the blue wall looking down field, +Z up.
    camera  OpenCV: +X image right, +Y image down, +Z out of the lens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class Alliance(Enum):
    """Which alliance WE are on, as reported by the FMS through the RIO."""

    RED = "red"
    BLUE = "blue"
    UNKNOWN = "unknown"


class ObjectRole(Enum):
    """What a detected class means to the rest of the stack.

    ``FRIENDLY`` exists so that friendly bumpers can be positively
    identified and then positively excluded from the obstacle list, which
    is safer than silently dropping them at the detector.
    """

    GAME_PIECE = "game_piece"
    OPPONENT = "opponent"
    FRIENDLY = "friendly"
    UNKNOWN = "unknown"


class LocalizationSource(Enum):
    """Where the currently published pose actually comes from."""

    NONE = "none"
    ODOMETRY_ONLY = "odometry_only"
    ODOMETRY_TAG_CORRECTED = "odometry_tag_corrected"
    TAG_ONLY = "tag_only"
    #: The team's fused pose (DriveState/Pose), published as is (K2).
    EXTERNAL = "external"


class TrackFreshness(Enum):
    """How much a world-model track should be trusted right now.

    Navigation must be able to tell "I saw this 80 ms ago" from "I last
    saw this a second ago and I am extrapolating".
    """

    RECENT = "recent"
    AGING = "aging"
    EXPIRED = "expired"


class RangeRejection(Enum):
    """Why a range estimate was refused.  ``NONE`` means the range is good."""

    NONE = "none"
    ABOVE_HORIZON = "above_horizon"
    DEGENERATE_RAY = "degenerate_ray"
    BEHIND_CAMERA = "behind_camera"
    TOO_FAR = "too_far"
    TOO_NEAR = "too_near"
    OUTSIDE_USABLE_IMAGE = "outside_usable_image"
    WIDTH_DISAGREEMENT = "width_disagreement"
    BAD_INTRINSICS = "bad_intrinsics"
    #: Round-1 H7: fuel inside or above a robot box in the same frame.
    INSIDE_ROBOT_BOX = "inside_robot_box"


# ---------------------------------------------------------------------------
# Cameras and detections
# ---------------------------------------------------------------------------


@dataclass
class Frame:
    """One captured image plus everything needed to reason about its age."""

    camera_id: str
    seq: int
    #: Best estimate of when the image was EXPOSED, in the Jetson's
    #: ``time.monotonic()`` domain.  See ``timestamp_source`` for how it was
    #: obtained; it is never later than ``receive_time``.
    timestamp: float
    #: 2-D (mono) or HxWxC ``numpy.ndarray``.  Typed ``Any`` so this module
    #: stays importable without numpy.  See ``image_format.py``.
    image: Any
    #: ``time.monotonic()`` when the capture call returned (``None`` for
    #: sources that only know one time, e.g. synthetic frames).
    receive_time: Optional[float] = None
    #: How ``timestamp`` was produced:
    #: ``"driver_monotonic"``   V4L2 buffer time, checked to be in our clock
    #: ``"receive_minus_latency"`` receive time minus a MEASURED fixed latency
    #: ``"receive_time"``       receive time, uncorrected (upper bound)
    #: ``"synthetic"``          supplied by a test / replay
    timestamp_source: str = "receive_time"
    #: Upper bound on |timestamp - true exposure time|, seconds.
    timestamp_uncertainty_s: float = 0.0
    #: Increments every time the device is (re)opened.  ``seq`` keeps
    #: increasing across reconnects, so (camera_id, seq) stays unique.
    epoch: int = 0
    #: Negotiated capture format, filled by the capture thread:
    #: {"fourcc": "MJPG", "width": .., "height": .., "channels": ..}
    capture_format: Optional[Dict[str, Any]] = None

    def age(self, now: float) -> float:
        return now - self.timestamp


@dataclass
class CameraHealth:
    """Snapshot of one capture thread, published for diagnostics."""

    name: str
    opened: bool = False
    healthy: bool = False
    fps: float = 0.0
    frames_captured: int = 0
    frames_dropped: int = 0
    reconnect_count: int = 0
    consecutive_failures: int = 0
    last_frame_age_s: float = float("inf")
    last_error: str = ""


@dataclass
class Detection:
    """One detected object box, in pixels.

    THIS IS THE HARDWARE BOUNDARY.  Whatever runs inference -- CUDA
    PyTorch, a TensorRT engine, or whatever accelerator comes next --
    produces exactly this type, and nothing downstream of it knows or
    cares which one did.  Geometry, the world model and navigation see
    only ``Detection``.

    ``camera_id`` and ``frame_sequence`` identify which frame this came
    from, and ``capture_timestamp`` is when that frame was GRABBED, not
    when inference finished.  Keeping the capture time attached is what
    lets the pipeline reject a result that became stale while it waited
    for the accelerator.
    """

    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    camera_id: str
    frame_sequence: int
    capture_timestamp: float

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        """(x1, y1, x2, y2) in pixels, top-left origin."""
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def bottom_center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, self.y2)

    @property
    def pixel_width(self) -> float:
        return self.x2 - self.x1

    @property
    def pixel_height(self) -> float:
        return self.y2 - self.y1


@dataclass
class InferenceResult:
    """One camera frame's detections, with the full timing chain attached.

    The scheduler produces these; the application decides whether each is
    young enough to act on.  Every timestamp is ``time.monotonic()``.
    """

    camera_id: str
    frame_sequence: int
    capture_timestamp: float
    inference_start: float
    inference_end: float
    detections: List[Detection] = field(default_factory=list)
    #: Size of the frame inference ran on (0 == unknown).
    image_width: int = 0
    image_height: int = 0
    frame_epoch: int = 0
    timestamp_source: str = ""
    #: Frames this camera produced and the scheduler skipped to get here.
    #: Skipping is correct -- an old frame is worthless on a moving robot --
    #: but the count is published so the rate is visible.
    skipped_frames: int = 0
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error

    @property
    def inference_latency_s(self) -> float:
        """Time the accelerator (plus pre/post-processing) actually took."""
        return self.inference_end - self.inference_start

    def result_age(self, now: float) -> float:
        """How long ago inference FINISHED."""
        return now - self.inference_end

    def frame_age(self, now: float) -> float:
        """End-to-end age: how old the underlying image is, right now.

        This is the number that matters for a moving robot. It includes
        capture, queueing, inference and everything since.
        """
        return now - self.capture_timestamp


@dataclass
class DetectorHealth:
    """What the detector backend is currently able to do.

    ``healthy`` False means NO new detections are being produced, and that
    is reported rather than hidden: tracks then age out on their own and
    navigation degrades safely.  A detector that cannot run must never
    emit fabricated or frozen boxes.
    """

    backend: str = "none"
    loaded: bool = False
    healthy: bool = False
    classes_ok: bool = False
    class_report: str = "not loaded"
    model_path: str = ""
    device_report: str = ""
    last_error: str = ""
    consecutive_failures: int = 0
    inferences: int = 0
    mean_latency_ms: float = 0.0
    #: Round-1 C8: probes let through while unhealthy, and model reloads.
    recovery_attempts: int = 0
    reloads: int = 0


@dataclass
class RangeResult:
    """Outcome of ranging one detection.  Always inspect ``valid`` first.

    An invalid result carries a ``rejection`` reason instead of a guessed
    position: the pipeline must never be handed a fabricated range.
    """

    valid: bool
    rejection: RangeRejection = RangeRejection.NONE
    x_robot_m: float = 0.0
    y_robot_m: float = 0.0
    range_m: float = 0.0
    bearing_rad: float = 0.0
    #: Raw camera-to-object ground distance before the calibration polynomial.
    raw_ground_distance_m: float = 0.0
    #: Independent pinhole-width distance, when the real width is known.
    width_distance_m: Optional[float] = None
    #: Relative disagreement between the two independent estimates.
    width_disagreement: Optional[float] = None
    #: 0..1 multiplier the world model applies to detection confidence.
    quality: float = 1.0
    #: Plane the box's lower edge was intersected with, metres above floor.
    contact_height_m: float = 0.0
    #: True when that height was NOT measured for this class (assumed).
    contact_height_assumed: bool = False
    #: Which box edge was ranged: "bottom" (ground contact, the default) or
    #: "frame_bottom" (a robot whose lower edge is cut by the image: the
    #: image's bottom row bounds its near face; treat as partial).
    edge: str = "bottom"


@dataclass
class RobotObservation:
    """A detection that has been successfully ranged, in the ROBOT frame."""

    camera_id: str
    #: Measurement (exposure) time of the source frame, Jetson monotonic.
    timestamp: float
    class_name: str
    role: ObjectRole
    confidence: float
    x_robot_m: float
    y_robot_m: float
    range_m: float
    bearing_rad: float
    quality: float = 1.0
    frame_sequence: int = -1
    #: Alliance COLOUR the detector claimed ("red" | "blue" | "unknown").
    #: Evidence only -- never a decision.  Always "unknown" in mono mode.
    alliance_hint: str = "unknown"
    #: Robots only: the MEASURED visible surface point (robot frame).  For a
    #: robot, x_robot_m/y_robot_m above is the estimated CENTRE.  None for
    #: game pieces and for the legacy near-face model.
    visible_x_robot_m: Optional[float] = None
    visible_y_robot_m: Optional[float] = None
    #: Radius around the centre that contains the robot's whole footprint
    #: for every orientation (physical occupancy only).  None == unknown,
    #: use the configured default radius.
    extent_radius_m: Optional[float] = None
    #: True when the box was clipped by the image edge.
    partial: bool = False
    #: Source detection box (x1, y1, x2, y2) in pixels, for diagnostics.
    box: Optional[Tuple[float, float, float, float]] = None


@dataclass
class FieldObservation:
    """A ranged detection transformed into WPILib field coordinates."""

    camera_id: str
    timestamp: float
    class_name: str
    role: ObjectRole
    confidence: float
    x_field_m: float
    y_field_m: float
    range_m: float
    quality: float = 1.0

    #: How many raw detections were merged into this observation by the
    #: cross-camera de-duplication stage (1 == seen by a single camera).
    merged_count: int = 1
    frame_sequence: int = -1
    alliance_hint: str = "unknown"
    #: Robot pose used to project this observation (the pose AT the frame's
    #: measurement time, not the cycle's pose).
    projected_with_pose: Optional["Pose2d"] = None
    #: Robots: measured visible surface point in the field frame.
    visible_x_field_m: Optional[float] = None
    visible_y_field_m: Optional[float] = None
    #: Robots: physical occupancy radius around the centre (see RobotObservation).
    extent_radius_m: Optional[float] = None
    #: Robots: the box was cut by the image edge, so the centre is less certain.
    partial: bool = False


# ---------------------------------------------------------------------------
# Poses and localization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pose2d:
    """A 2D pose.  Immutable so it can be shared between layers safely."""

    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0

    def is_finite(self) -> bool:
        return all(math.isfinite(v) for v in (self.x, self.y, self.theta))


@dataclass
class OdometryReading:
    """Raw odometry as published by the roboRIO, in blue-origin field coords.

    ``rio_timestamp`` is the RIO's own clock.  Freshness is decided by
    whether that number ADVANCES, never by when we happened to read it.
    """

    pose: Pose2d
    rio_timestamp: float
    #: ``time.monotonic()`` when ``rio_timestamp`` was last observed to change.
    local_time_of_change: float


@dataclass
class TagObservation:
    """One AprilTag seen by one camera, already solved to a robot pose."""

    camera_id: str
    timestamp: float
    tag_id: int
    #: Robot pose in field coordinates implied by this single tag.
    robot_pose: Pose2d
    #: Camera-to-tag distance in meters (the dominant error driver).
    distance_m: float
    decision_margin: float
    hamming: int
    #: pupil-apriltags ``pose_err``; lower is better.  None when unavailable.
    pose_error: Optional[float] = None
    #: Height above the floor the solve implies for the robot origin; a
    #: large value means the geometry is wrong.
    implied_height_m: float = 0.0
    #: Robot tilt implied by the solve, degrees.  Large means wrong.
    implied_tilt_deg: float = 0.0
    #: Identity of the camera frame this came from: (camera, epoch, seq).
    #: None for callers that do not know it (falls back to camera+timestamp).
    frame_key: Optional[Tuple[Any, ...]] = None


@dataclass
class TagPoseEstimate:
    """Fused-from-tags robot pose for one processing cycle."""

    pose: Pose2d
    timestamp: float
    tag_ids: List[int] = field(default_factory=list)
    #: Max spread between individual single-tag solutions, meters.
    consistency_error_m: float = 0.0
    consistency_error_rad: float = 0.0
    mean_distance_m: float = 0.0
    #: 0..1, higher is better.  Combines tag count, distance and spread.
    quality: float = 0.0
    #: Camera frames this estimate was built from; the estimator counts a
    #: frame only once.  Empty == unknown (legacy callers).
    frame_keys: Tuple[Tuple[Any, ...], ...] = ()
    #: Worst per-tag ``pose_err`` (ambiguity proxy); None when unavailable.
    max_pose_error: Optional[float] = None

    @property
    def tag_count(self) -> int:
        return len(self.tag_ids)


@dataclass
class PoseEstimate:
    """The pose the rest of the robot is allowed to act on.

    ``valid`` is the safety gate: False means field-coordinate navigation
    is NOT safe, regardless of whether ``pose`` contains numbers.
    """

    pose: Pose2d
    valid: bool
    source: LocalizationSource
    timestamp: float
    odometry_fresh: bool = False
    tag_pose_available: bool = False
    translation_disagreement_m: float = 0.0
    heading_disagreement_rad: float = 0.0
    tag_count: int = 0
    quality: float = 0.0
    invalid_reason: str = ""
    #: K7: measured chassis speeds from the pose stream (DriveState/Speeds),
    #: ROBOT-relative (vx, vy, omega), and the same rotated into the field
    #: frame (vx, vy).  None when no current measurement exists.
    speeds_robot: Optional[Tuple[float, float, float]] = None
    velocity_field: Optional[Tuple[float, float]] = None
    #: Shove recovery: "tracking" | "suspect" | "recovering".
    recovery_state: str = "tracking"
    recovery_reason: str = ""
    #: Increments every time the odometry-to-field correction is RESET by
    #: recovery (not by ordinary blending).  Consumers compare epochs.
    pose_epoch: int = 0


# ---------------------------------------------------------------------------
# World model
# ---------------------------------------------------------------------------


@dataclass
class Track:
    """A persistent field-space object.  Owned by ``world_model.py``."""

    track_id: int
    class_name: str
    role: ObjectRole
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    #: DISPLAY value: confidence_at_last_seen decayed to the last update.
    confidence: float = 0.0
    #: Confidence when last observed.  Decay is always computed from this
    #: (linear in time unseen); it is never compounded (round-1 H1).
    #: ``None`` (a Track built elsewhere) falls back to ``confidence``.
    confidence_at_last_seen: Optional[float] = None
    #: ``time.monotonic()`` of the most recent associated observation.
    last_seen: float = 0.0
    #: Seconds since the track was created.
    age: float = 0.0
    hit_count: int = 0
    #: Consecutive update cycles with no associated observation.
    misses: int = 0
    velocity_valid: bool = False
    #: "game_piece" or "robot".  Association is by KIND, so a robot whose
    #: colour prediction flickers keeps its identity.
    kind: str = ""
    #: Accumulated colour evidence for robots: {"red": w, "blue": w}.
    alliance_votes: Dict[str, float] = field(default_factory=dict)
    #: Alliance colour this track is CONFIRMED to be, or "unknown".
    alliance: str = "unknown"
    #: Last raw (unsmoothed) observed field position.
    observed_x: float = 0.0
    observed_y: float = 0.0
    #: (camera_id, frame_sequence) of the last associated observation.
    last_frame: Tuple[str, int] = ("", -1)
    #: Observations dropped because they were older than ``last_seen``.
    late_observations: int = 0
    #: Time span of the samples the velocity was fitted over (seconds).  A
    #: short span right after a long one means a maneuver was detected.
    velocity_span_s: float = 0.0
    #: True when the adaptive estimator cut the history because the older
    #: samples no longer fit one straight line (braking, reversing, turning).
    maneuver: bool = False
    #: 1-sigma uncertainty of each velocity component, m/s (inf = unknown).
    velocity_sigma: float = math.inf
    #: Physical occupancy radius around (x, y) for robots, metres.  None ==
    #: unknown (consumers use their configured default).  Read by the
    #: planner and published in Jetson/Robots.
    radius_m: Optional[float] = None
    #: Last measured visible surface point of a robot (field frame).
    visible_x: Optional[float] = None
    visible_y: Optional[float] = None
    #: True while ``radius_m`` comes only from views cut by the image edge
    #: (a conservative bound, not a measured size).
    extent_partial: bool = False
    #: Rate of change of the velocity's DIRECTION, rad/s (0 = straight or
    #: unknown).  Estimated only while the robot moves fast enough.
    turn_rate: float = 0.0

    def staleness(self, now: float) -> float:
        return now - self.last_seen

    def predict(self, now: float, max_horizon_s: float) -> Tuple[float, float]:
        """Constant-velocity extrapolation, clamped to a sane horizon."""
        if not self.velocity_valid:
            return (self.x, self.y)
        dt = min(max(now - self.last_seen, 0.0), max_horizon_s)
        return (self.x + self.vx * dt, self.y + self.vy * dt)


# ---------------------------------------------------------------------------
# Navigation and control
# ---------------------------------------------------------------------------


@dataclass
class DesiredMotion:
    """High-level motion RECOMMENDATION.  Nothing here moves the robot.

    ``vx_mps``/``vy_mps`` are FIELD-frame velocities when
    ``field_relative`` is True (the normal case) and robot-frame when it
    is False.  ``virtual_controller.py`` converts to stick axes.
    """

    vx_mps: float = 0.0
    vy_mps: float = 0.0
    omega_radps: float = 0.0
    reason: str = "idle"
    target: Optional[Tuple[float, float]] = None
    confidence: float = 0.0
    field_relative: bool = True
    #: EXPLICIT STOP SEMANTICS -- see ``virtual_controller.py``.
    #: ``hard_stop``: every axis is published as exactly 0.0 on THIS cycle and
    #: all slew history is cleared.  Planner failure, no route, stale command,
    #: arrival, routine abort.
    hard_stop: bool = False
    #: ``translation_inhibited``: the translation axes are published as
    #: exactly 0.0 on THIS cycle (their slew history cleared).  Rotation, if
    #: any, keeps its normal slew limit.  Pose invalid.
    translation_inhibited: bool = False
    #: Machine-readable reason for a stop/inhibit (``""`` when driving).
    stop_reason: str = ""
    #: ``time.monotonic()`` of the evidence this command was computed from.
    #: The controller refuses a command older than its limit.
    stamp: Optional[float] = None
    #: Identifier of the path the follower consumed (-1: no path).
    plan_id: int = -1
    #: "holonomic" | "differential" | "" (legacy reactive navigator).
    drive_profile: str = ""

    @staticmethod
    def stopped(reason: str, stop_reason: str = "stopped") -> "DesiredMotion":
        """A HARD stop: zero on every axis this cycle, history cleared."""
        return DesiredMotion(
            0.0, 0.0, 0.0, reason=reason, confidence=0.0,
            hard_stop=True, stop_reason=stop_reason or "stopped",
        )


@dataclass
class CommandStatus:
    """What happened to one command on its way to the robot.

    Three DIFFERENT things, never conflated:

    * ``requested``  -- what navigation asked for (``DesiredMotion``).
    * ``published``  -- the stick axes the Jetson actually put on
      NetworkTables this cycle, after clamping, deadband and slew.
    * ``applied``    -- what the roboRIO receiver says it fed to the drive.
      Only known when the receiver publishes feedback; otherwise
      ``applied_known`` is False and nothing may claim the robot moved.
    """

    cycle: int = 0
    semantic: str = "disabled"  # drive | translation_inhibited | hard_stop | disabled | no_command
    reason: str = ""
    requested_vx: float = 0.0
    requested_vy: float = 0.0
    requested_omega: float = 0.0
    requested_field_relative: bool = True
    published_left_x: float = 0.0
    published_left_y: float = 0.0
    published_right_x: float = 0.0
    published_enabled: bool = False
    heartbeat: int = 0
    #: Axes whose slew history was cleared on this cycle.
    cleared_axes: Tuple[str, ...] = ()
    command_age_s: float = 0.0
    applied_known: bool = False
    applied_left_x: float = 0.0
    applied_left_y: float = 0.0
    applied_right_x: float = 0.0
    applied_heartbeat: int = -1
    receiver_gate: str = "unknown"


@dataclass
class ControllerState:
    """Every axis and button of the virtual gamepad, published as a set.

    All fields are published every cycle so the roboRIO never has to
    infer a missing value.
    """

    enabled: bool = False
    heartbeat: int = 0

    left_x: float = 0.0
    left_y: float = 0.0
    right_x: float = 0.0
    right_y: float = 0.0

    left_trigger: float = 0.0
    right_trigger: float = 0.0

    a: bool = False
    b: bool = False
    x: bool = False
    y: bool = False

    left_bumper: bool = False
    right_bumper: bool = False

    back: bool = False
    start: bool = False

    left_stick: bool = False
    right_stick: bool = False

    #: WPILib POV convention: -1 == not pressed, otherwise degrees CW from up.
    pov: int = -1

    def as_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "heartbeat": self.heartbeat,
            "left_x": self.left_x,
            "left_y": self.left_y,
            "right_x": self.right_x,
            "right_y": self.right_y,
            "left_trigger": self.left_trigger,
            "right_trigger": self.right_trigger,
            "a": self.a,
            "b": self.b,
            "x": self.x,
            "y": self.y,
            "left_bumper": self.left_bumper,
            "right_bumper": self.right_bumper,
            "back": self.back,
            "start": self.start,
            "left_stick": self.left_stick,
            "right_stick": self.right_stick,
            "pov": self.pov,
        }


@dataclass
class MechanismCommand:
    """Neutral mechanism request produced by ``mechanism_policy``.

    Deliberately abstract: the mapping from these intents onto real
    buttons is robot specific and is NOT invented here.
    """

    intake: bool = False
    outtake: bool = False
    shoot: bool = False
    prepare_shot: bool = False
    note: str = ""


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


@dataclass
class LoopStats:
    """Rolling performance counters published for debugging.

    Every number here is MEASURED on the machine that is running. No
    expected frame rate is assumed or hard-coded anywhere in this project.
    """

    frame_counter: int = 0
    loop_fps: float = 0.0
    #: End-to-end age of the oldest frame that contributed to this cycle.
    perception_latency_ms: float = 0.0
    #: Wall time of the whole inference stage, all cameras.
    inference_ms: float = 0.0
    #: Accelerator latency of the most recent single inference.
    detector_latency_ms: float = 0.0
    preprocess_ms: float = 0.0
    postprocess_ms: float = 0.0
    apriltag_ms: float = 0.0
    publish_ms: float = 0.0
    #: Frames refused by the freshness check before reaching the detector.
    stale_frames_dropped: int = 0
    #: Results that finished too late to be worth using.
    stale_results_dropped: int = 0
    #: Frames the scheduler skipped in favor of a newer one from the same
    #: camera. Not an error -- this is the latest-frame policy working.
    frames_skipped: int = 0


@dataclass
class PoseSample:
    """One robot pose sample from the team's pose stream.

    ``t`` is the sample's NT value time converted to Jetson
    ``time.monotonic()`` seconds -- never a roboRIO or CTRE clock.
    ``speeds_robot`` is ``(vx, vy, omega)`` ROBOT-relative (m/s, rad/s)
    when the speeds stream supplied it, else None.
    """

    t: float
    pose: "Pose2d"
    speeds_robot: Optional[Tuple[float, float, float]] = None
    received_at: float = 0.0

    def to_row(self) -> List[float]:
        row = [self.t, self.pose.x, self.pose.y, self.pose.theta]
        if self.speeds_robot is not None:
            row.extend(self.speeds_robot)
        return row

    @staticmethod
    def from_row(row: Any, received_at: float = 0.0) -> Optional["PoseSample"]:
        try:
            values = [float(v) for v in row]
        except (TypeError, ValueError):
            return None
        if len(values) not in (4, 7) or not all(math.isfinite(v) for v in values):
            return None
        speeds = tuple(values[4:7]) if len(values) == 7 else None
        return PoseSample(values[0], Pose2d(values[1], values[2], values[3]),
                          speeds, received_at)  # type: ignore[arg-type]
