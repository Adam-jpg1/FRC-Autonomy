"""Single source of truth for every tunable constant in the system.

Nothing else in this package hard-codes a threshold, timeout, gain, gain
weight, or physical dimension.  If you are tuning at a competition, tune
here and nowhere else.

Units follow ``frc_perception/types.py``: meters, seconds, radians --
except for fields whose name ends in ``_deg``, which humans type in
degrees and the code converts.

MUST INPUT
----------
Any value that cannot be known without the physical robot, a calibration
run, a trained model, or the official FRC 2026 game manual is marked with
a ``# MUST INPUT:`` comment saying exactly what is needed and how to get
it.  ``python run.py --check`` scans this file for those markers and
reports the ones still holding placeholder values.  Never guess them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .collection import CollectionConfig


# ===========================================================================
# Cameras
# ===========================================================================


@dataclass
class CameraConfig:
    """One physical camera: capture settings, lens model, mounting pose.

    The mount pose describes where the camera sits in the ROBOT frame
    (+X forward, +Y left, +Z up, origin on the floor at the robot center).

    Mount rotation is applied yaw -> pitch -> roll (extrinsic Z, then Y,
    then X) to a camera whose optical axis starts pointing straight
    forward:

        R_robot_from_camera = Rz(yaw) @ Ry(pitch) @ Rx(roll) @ CV_TO_FORWARD

    ``mount_pitch_deg`` is POSITIVE when the camera is tilted DOWN toward
    the floor.  ``mount_yaw_deg`` is POSITIVE counter-clockwise (to the
    robot's left).  ``mount_roll_deg`` is rotation about the optical axis.
    """

    name: str
    # MUST INPUT: a PERSISTENT device path for this camera. On the Jetson,
    #   ls -l /dev/v4l/by-id/
    # gives paths that survive reboots and re-plugging; /dev/videoN numbers
    # do not, and two identical OV9782 modules will happily swap places
    # between boots. Each USB camera also claims two /dev/video nodes (the
    # second is metadata), so pick the one that
    #   v4l2-ctl -d <path> --list-formats-ext
    # shows real formats for.
    #
    # If both cameras are the same model with the same USB serial, by-id
    # will not distinguish them -- use /dev/v4l/by-path/ instead, which is
    # keyed on the physical USB port, and always plug each camera into the
    # same port.
    device_path: str = ""
    #: Fallback only, used when device_path is empty. Do NOT ship with this.
    device_index: int = 0

    # OV9782 native sensor format is 1280x800 global shutter.
    width: int = 1280
    height: int = 800
    fps: int = 60
    #: OV9782 needs MJPG to reach full resolution/rate over USB.
    fourcc: str = "MJPG"
    #: Fixed exposure keeps YOLO input consistent and kills motion blur.
    #: None = leave the driver on auto. Values are driver units, not seconds.
    manual_exposure: Optional[int] = None  # MUST INPUT (recommended): pick with scripts/camera_preview.py under real field lighting
    manual_gain: Optional[int] = None      # MUST INPUT (recommended): pick with scripts/camera_preview.py under real field lighting

    # -- Intrinsics, in pixels, from scripts/calibrate_intrinsics.py --------
    # Left as None until calibrated. Uncalibrated cameras fall back to an
    # ideal pinhole derived from horizontal_fov_deg, which is good enough
    # for bring-up but NOT good enough for AprilTag pose solving.
    fx: Optional[float] = None  # MUST INPUT: run scripts/calibrate_intrinsics.py
    fy: Optional[float] = None  # MUST INPUT: run scripts/calibrate_intrinsics.py
    cx: Optional[float] = None  # MUST INPUT: run scripts/calibrate_intrinsics.py
    cy: Optional[float] = None  # MUST INPUT: run scripts/calibrate_intrinsics.py
    #: OpenCV (k1, k2, p1, p2, k3). All zeros == ideal lens.
    dist_coeffs: Tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)  # MUST INPUT: run scripts/calibrate_intrinsics.py
    #: Reprojection error reported by the calibration, for the record.
    calibration_rms_px: Optional[float] = None

    # MUST INPUT: horizontal field of view of the lens actually fitted to
    # your OV9782 module. Arducam sells several variants; read the product
    # page or measure it. Only used as a fallback before calibration.
    horizontal_fov_deg: float = 70.0

    # -- Mounting pose, measured on the real robot -------------------------
    mount_x_m: float = 0.0     # MUST INPUT: lens center distance FORWARD of robot center, meters
    mount_y_m: float = 0.0     # MUST INPUT: lens center distance LEFT of robot center, meters
    mount_z_m: float = 0.0     # MUST INPUT: lens center height ABOVE THE FLOOR, meters (dominant range-error term)
    # Angles are Optional ON PURPOSE: ``None`` means "not measured yet" and
    # is reported as MUST INPUT, while an explicit 0.0 means "measured, and
    # it is zero" and is accepted.  The math treats None as 0.0 so an
    # unmeasured camera still runs (and produces obviously wrong ranges).
    #: True while the mount values are a stand-in rather than a measurement
    #: (the camera may not even be bought yet).  Simulation can use them;
    #: --check keeps reporting the mount as MUST INPUT until this is False.
    mount_placeholder: bool = False
    pitch_deg: Optional[float] = None  # MUST INPUT: downward tilt of the optical axis, degrees, DOWN is positive
    yaw_deg: Optional[float] = None    # MUST INPUT: pan of the optical axis, degrees, CCW/left is positive
    roll_deg: Optional[float] = None   # MUST INPUT: rotation about the optical axis, degrees (usually 0, but MEASURE it)

    # -- Empirical range correction ---------------------------------------
    #: Polynomial in numpy.polyval order (highest power first) mapping the
    #: raw geometric ground distance to the measured true distance.
    #: (1.0, 0.0) is the identity. Produced by scripts/calibrate_distance.py.
    distance_poly: Tuple[float, ...] = (1.0, 0.0)  # MUST INPUT: run scripts/calibrate_distance.py once the camera is mounted
    #: Range beyond which this camera's polynomial was never fitted; the
    #: correction is clamped there instead of extrapolating wildly.
    distance_poly_max_m: float = 8.0

    # -- Usable image region ----------------------------------------------
    #: Detections whose bottom edge falls outside this fraction of the image
    #: height are rejected: objects cut off by the frame edge have no valid
    #: ground contact point. 0.0 == top of image, 1.0 == bottom.
    usable_bottom_min_frac: float = 0.05
    usable_bottom_max_frac: float = 0.995

    # -- Pixel format ------------------------------------------------------
    #: "color": the sensor sees colour; bumper colour predictions are kept as
    #: alliance EVIDENCE.  "mono": the sensor is black-and-white; every
    #: bumper class is collapsed to a generic robot with UNKNOWN alliance
    #: before filtering or association (see world_model.py).  A "color"
    #: camera whose frames turn out to be gray is treated as mono at runtime.
    color_mode: str = "color"
    #: Resolution the intrinsics were MEASURED at.  None == "the configured
    #: width/height" (legacy behaviour).  Frames of any other size are not
    #: ranged and not used for AprilTags: intrinsics do not transfer.
    calibration_width: Optional[int] = None
    calibration_height: Optional[int] = None

    # -- Timing ------------------------------------------------------------
    #: MEASURED delay from exposure to ``read()`` returning, seconds (e.g.
    #: film a millisecond clock with the camera and compare).  None == not
    #: measured: the receive time is used as the timestamp and the frame is
    #: flagged with an uncertainty of one frame period plus
    #: ``max_receive_latency_s``.
    exposure_latency_s: Optional[float] = None  # MUST INPUT (recommended): measure with the procedure in docs/HARDWARE_BRINGUP.md
    #: Explicit limit used for the receive-time approximation's uncertainty.
    max_receive_latency_s: float = 0.05

    #: Camera model, for the record and preflight output (e.g. "Arducam
    #: B0385 (OV9782 colour)").  Informational; behaviour follows color_mode.
    model: str = ""
    #: Set False to keep a camera configured but out of the running system.
    enabled: bool = True
    #: Run the AprilTag detector on this camera's frames.
    use_for_apriltags: bool = True
    #: Run the object detector on this camera's frames.
    use_for_objects: bool = True
    #: Where frames come from.  "device": the real camera (or a replay file).
    #: "sim": frame-free simulated camera -- boxes computed from simulator
    #: ground truth (sim_camera.py); only usable against a running
    #: simulation.  "rendered": a 3D-rendered image fed through the real
    #: detector (slow, high fidelity).
    backend: str = "device"

    def effective_intrinsics(self) -> Tuple[float, float, float, float]:
        """Return (fx, fy, cx, cy), falling back to an FOV-derived pinhole."""
        if self.has_calibrated_intrinsics:
            assert self.fx is not None and self.fy is not None
            cx = self.cx if self.cx is not None else self.width / 2.0
            cy = self.cy if self.cy is not None else self.height / 2.0
            return (float(self.fx), float(self.fy), float(cx), float(cy))
        focal = (self.width / 2.0) / math.tan(math.radians(self.horizontal_fov_deg) / 2.0)
        return (focal, focal, self.width / 2.0, self.height / 2.0)

    @property
    def mount_angles_measured(self) -> bool:
        """True when every mount angle was entered (an explicit 0.0 counts)."""
        return None not in (self.pitch_deg, self.yaw_deg, self.roll_deg)

    def mount_rpy_rad(self) -> Tuple[float, float, float]:
        """(roll, pitch, yaw) radians; an unmeasured angle is treated as 0."""
        return tuple(  # type: ignore[return-value]
            math.radians(v or 0.0) for v in (self.roll_deg, self.pitch_deg, self.yaw_deg)
        )

    @property
    def calibration_size(self) -> Tuple[int, int]:
        return (
            self.calibration_width if self.calibration_width else self.width,
            self.calibration_height if self.calibration_height else self.height,
        )

    @property
    def is_mono(self) -> bool:
        return self.color_mode == "mono"

    @property
    def has_calibrated_intrinsics(self) -> bool:
        return bool(self.fx and self.fy and self.cx is not None and self.cy is not None)

    @property
    def source(self) -> object:
        """What to hand to ``cv2.VideoCapture``: persistent path if set."""
        return self.device_path if self.device_path else self.device_index

    @property
    def uses_persistent_path(self) -> bool:
        return bool(self.device_path)


# ===========================================================================
# Object detection (YOLO)
# ===========================================================================

#: The exact class names the model is trained with. Do not rename: the
#: training data.yaml, the detector validation, and the role routing below
#: all key off these strings.
CLASS_FUEL = "fuel"
CLASS_BUMPER_BLUE = "bumper_blue"
CLASS_BUMPER_RED = "bumper_red"
#: Generic robot (bumper of any colour).  Used by the "fuel_robot" weights
#: and as the canonical name every bumper detection is collapsed to in
#: mono mode.
CLASS_ROBOT = "robot"

#: The original three-class weights.  Still the default and still supported.
EXPECTED_CLASS_NAMES: Tuple[str, ...] = (CLASS_FUEL, CLASS_BUMPER_BLUE, CLASS_BUMPER_RED)
LEGACY_CLASS_NAMES = EXPECTED_CLASS_NAMES
#: New two-class weights: game piece + generic robot, colour-blind.
FUEL_ROBOT_CLASS_NAMES: Tuple[str, ...] = (CLASS_FUEL, CLASS_ROBOT)

#: Supported weight schemas.  ``DetectorConfig.model_schema`` selects one;
#: training/data*.yaml, validate_yolo.py and the runtime check all use this.
MODEL_SCHEMAS: Dict[str, Tuple[str, ...]] = {
    "legacy3": LEGACY_CLASS_NAMES,
    "fuel_robot": FUEL_ROBOT_CLASS_NAMES,
}

#: Every class that is a physical robot, whatever its colour claim.
ROBOT_CLASSES = frozenset({CLASS_BUMPER_BLUE, CLASS_BUMPER_RED, CLASS_ROBOT})
#: The colour a class CLAIMS.  Evidence for alliance, never a decision.
CLASS_ALLIANCE_HINT: Dict[str, str] = {CLASS_BUMPER_RED: "red", CLASS_BUMPER_BLUE: "blue"}

#: Coprocessors this project knows how to preflight.
KNOWN_PLATFORMS: Tuple[str, ...] = ("jetson_orin_nano_super", "generic_linux")


@dataclass
class DetectorConfig:
    # MUST INPUT: path to YOUR trained weights. Train with training/ and copy
    # best.pt here. The file is intentionally not in git (see .gitignore).
    model_path: str = "models/best.pt"
    #: "legacy3" (fuel, bumper_blue, bumper_red) or "fuel_robot" (fuel, robot).
    model_schema: str = "legacy3"
    class_names: Tuple[str, ...] = EXPECTED_CLASS_NAMES
    #: Channels the weights were trained on. Every Ultralytics model this
    #: project trains is 3: mono frames are replicated, colour is kept.
    model_input_channels: int = 3

    conf_threshold: float = 0.40
    iou_threshold: float = 0.50
    #: Inference letterbox size. 640 is a reasonable Orin Nano starting point.
    imgsz: int = 640
    #: "auto" resolves to cuda:0 when torch reports CUDA, else cpu.
    device: str = "auto"
    #: FP16. Ignored on CPU.
    half: bool = True
    #: Hard cap on boxes per frame; protects the downstream stages from a
    #: pathological frame.
    max_detections: int = 60
    #: Refuse to start on a CPU device. Leave True for competition: a silent
    #: CPU fallback hides a broken CUDA install behind a few frames per
    #: second while starving capture, AprilTags and the main loop of the
    #: cores they need. Set False for laptop development.
    require_cuda: bool = True
    #: Consecutive inference failures before the detector reports unhealthy.
    #: An unhealthy detector produces NO detections -- never fabricated or
    #: frozen ones -- so tracks age out and navigation degrades safely.
    failures_before_unhealthy: int = 5
    #: Round-1 C8: while unhealthy, let one frame through this often to see
    #: whether inference works again (a success restores health).
    recovery_probe_interval_s: float = 1.0
    #: ...and after this many consecutive failures, close and reload the
    #: model once, at most every ``reload_min_interval_s``.
    reload_after_failures: int = 20
    reload_min_interval_s: float = 30.0

    #: Per-class minimum confidence, applied on top of conf_threshold. Robot
    #: bumpers are usually easier than small distant game pieces.
    per_class_conf: Dict[str, float] = field(
        default_factory=lambda: {
            CLASS_FUEL: 0.40,
            CLASS_BUMPER_BLUE: 0.50,
            CLASS_BUMPER_RED: 0.50,
            CLASS_ROBOT: 0.50,
        }
    )

    # -- Physical sizes used by the pinhole-width range CROSS-CHECK --------
    # These are cross-checks only; the primary range is ray-to-ground.
    # FUEL is a 5.91 in (0.150 m) foam ball: FRC 2026 game manual, section
    # 5.10 (FUEL).  Published value, not a measurement of ours.  The width
    # cross-check is MANDATORY for fuel (round-1 H7: fuel is shot through
    # the air and sits in hoppers; the ground-plane range alone is wrong
    # for both), so an unset or invalid value FAILs validation.
    fuel_diameter_m: Optional[float] = 0.150
    # MUST INPUT: nominal width of an FRC robot's bumper face as it appears
    # to the camera, meters. Measure a real robot; bumper perimeter rules are
    # in the 2026 manual. Leave None to disable the cross-check for robots.
    bumper_width_m: Optional[float] = None


#: Class name -> semantic role BEFORE alliance is applied. Bumper classes
#: resolve to OPPONENT/FRIENDLY in ``alliance.py``; routing is by NAME, never
#: by model class index.
CLASS_TO_KIND: Dict[str, str] = {
    CLASS_FUEL: "game_piece",
    CLASS_BUMPER_BLUE: "bumper_blue",
    CLASS_BUMPER_RED: "bumper_red",
    CLASS_ROBOT: "robot",
}


# ===========================================================================
# Ranging / geometry
# ===========================================================================


@dataclass
class RangingConfig:
    #: Objects nearer/farther than these are treated as bad geometry.
    min_range_m: float = 0.25
    max_range_m: float = 8.0
    #: The ray must descend by at least this much (unitless z-component of
    #: the unit ray) before we accept a ground intersection. Guards the
    #: near-horizon singularity where range error explodes.
    min_ray_descent: float = 0.02
    #: Relative disagreement |width - geometric| / geometric above which the
    #: measurement is rejected outright.
    width_reject_ratio: float = 0.60
    #: Disagreement above which confidence is degraded but kept.
    width_warn_ratio: float = 0.30
    #: Quality multiplier applied when the width cross-check merely warns.
    width_warn_quality: float = 0.5
    #: Round-1 H7: fuel whose box centre lies over a robot box detected in
    #: the same frame, with its bottom edge above the robot box's bottom
    #: edge by more than this, is inside or above that robot (hopper, or
    #: shot over it) and is not ranged.
    fuel_in_robot_margin_px: float = 4.0
    #: Object center height above the floor, used as the ground plane for
    #: ray intersection. 0.0 == the box bottom touches the floor, which is
    #: the correct model for a game piece resting on the carpet.
    ground_plane_z_m: float = 0.0
    #: Height above the floor of the LOWER EDGE of each class's box, i.e. the
    #: plane the bottom-centre ray is intersected with.  Fuel sits on the
    #: carpet (0.0).  A bumper box's lower edge is the bottom of the bumper,
    #: which is ABOVE the floor; ranging it at z=0 over-estimates distance
    #: (see tests/test_mono_camera.py).  None == not measured: the class is
    #: ranged at ``ground_plane_z_m`` and the result is flagged
    #: ``contact_height_assumed``.
    class_contact_height_m: Dict[str, Optional[float]] = field(
        default_factory=lambda: {
            CLASS_FUEL: 0.0,
            # MUST INPUT: measure the bumper-bottom height on real robots (floor to
            # the lower edge of the bumper fabric) and the box your labels draw.
            CLASS_BUMPER_BLUE: None,
            CLASS_BUMPER_RED: None,
            CLASS_ROBOT: None,
        }
    )
    #: The bottom-centre of a bumper box is the robot's NEAR FACE.  The
    #: obstacle position is pushed this far further along the bearing to
    #: approximate the robot centre.  None == not applied (near face used,
    #: which is the conservative choice for collision checking).
    robot_face_to_center_m: Optional[float] = None
    #: How a robot box becomes an obstacle (Phase 2, audit M8).
    #:   "footprint" (default): the ranged point is the VISIBLE surface; the
    #:     centre is placed behind it along the view ray for an unknown
    #:     orientation and the occupancy radius covers every orientation
    #:     (frc_perception/robot_footprint.py).
    #:   "box_fit": as "footprint", but the centre is fitted to all four box
    #:     edges with a square bumper band (frc_perception/robot_box_fit.py).
    #:     Removes the image-position bias of the bottom-centre pixel.  Needs
    #:     robot_bumper_top_m; falls back to "footprint" for clipped boxes,
    #:     poor fits or when the top height is unknown.
    #:   "near_face": Phase 1 behaviour (visible point used as the centre,
    #:     plus robot_face_to_center_m when set).  Kept only for paired
    #:     benchmarks; it under-covers the far half of the robot.
    robot_center_model: str = "footprint"
    #: A robot box within this many pixels of the left/right image edge is
    #: treated as cut by the edge.  Box noise moves a truly clipped edge a few
    #: pixels inward; set to ~4x the measured box-edge noise.  Sim assumption.
    robot_clip_margin_px: float = 8.0
    #: Height of the TOP edge of other robots' bumper boxes above the floor,
    #: metres (the box_fit model).  None == unknown: box_fit falls back to
    #: the footprint estimate.  MUST INPUT for real robots: measure it on the
    #: labels your detector was trained with.
    robot_bumper_top_m: Optional[float] = None
    #: box_fit gates: largest RMS box-edge residual accepted (pixels, ~3x the
    #: box-edge noise) and largest move from the footprint estimate (metres).
    #: Sim assumptions.
    robot_box_fit_max_rms_px: float = 6.0
    robot_box_fit_max_shift_m: float = 0.5
    #: ASSUMED half side of another robot's bumpered footprint, metres.  The
    #: camera cannot measure it.  None == derive from
    #: navigation.opponent_radius_m / sqrt(2) (same assumption, one source).
    #: Use the largest robot you expect to meet: a smaller value shrinks the
    #: obstacle and moves the centre estimate toward us.
    other_robot_half_side_m: Optional[float] = None


# ===========================================================================
# Localization
# ===========================================================================


@dataclass
class AprilTagConfig:
    #: Official WPILib field layout JSON. Fetch with
    #: scripts/download_field_layout.py -- never hand-write this file.
    field_layout_path: str = "data/field_layout.json"  # MUST INPUT: the official FRC 2026 AprilTag layout JSON from WPILib
    #: Which 2026 field the events use: "welded" or "andymark" (they differ
    #: by ~2 cm in size and in tag positions).  "" == not stated.
    field_variant: str = ""
    tag_family: str = "tag36h11"
    # MUST INPUT: AprilTag black-square edge length in meters for FRC 2026,
    # from the official game manual / field drawings. 2024-2025 used 0.1651 m
    # (6.5 in) but that MUST be confirmed for 2026 before it is trusted.
    tag_size_m: Optional[float] = None

    # pupil-apriltags detector knobs.
    nthreads: int = 2
    quad_decimate: float = 2.0
    quad_sigma: float = 0.0
    refine_edges: int = 1
    decode_sharpening: float = 0.25

    # -- Per-tag acceptance filters ---------------------------------------
    max_tag_distance_m: float = 5.0
    min_decision_margin: float = 30.0
    max_hamming: int = 0
    #: pupil-apriltags pose_err above this is rejected (None disables).
    max_pose_error: Optional[float] = None
    #: A solve that puts the robot origin this far off the floor is wrong.
    max_implied_height_m: float = 0.35
    #: A solve that says the robot is tipped this far is wrong.
    max_implied_tilt_deg: float = 12.0
    #: Reject a solve that lands outside the field by more than this.
    field_bounds_margin_m: float = 1.0
    #: With several tags visible, discard single-tag solutions further than
    #: this from the median solution before averaging.
    multi_tag_outlier_m: float = 0.75
    #: Run the tag detector every Nth main-loop iteration (1 == every frame).
    detect_every_n_frames: int = 1


LOCALIZATION_MODES: Tuple[str, ...] = ("external", "fused", "tags_only")


@dataclass
class LocalizationConfig:
    # -- NetworkTables key names (see nt_io.py) ----------------------------
    #: Where the pose comes from (K2).
    #:   "external": the team's fused pose (CTRE Kalman estimator with their
    #:       PhotonVision cameras, DriveState/Pose) is the truth and is
    #:       published as is.  The Jetson's own AprilTag corrections and shove
    #:       recovery are OFF; validity is freshness (K4) plus sanity.  The
    #:       default profile frc_7447 uses this.
    #:   "fused": odometry corrected by the Jetson's own AprilTag fixes, with
    #:       shove recovery (the original behaviour; bench and rover).
    #:   "tags_only": Jetson AprilTag fixes alone, no odometry (bench).
    mode: str = "fused"
    #: K4: in external mode the newest team pose sample's NT value time
    #: must be no older than this (Jetson monotonic).  250 Hz publishing
    #: gives ~25 samples per window.  A software threshold, not measured.
    external_pose_timeout_s: float = 0.1
    #: A sample stamped further than this in OUR future means the ntcore
    #: clock offset is wrong; the pose is invalid until it is re-measured.
    external_pose_future_tolerance_s: float = 0.05
    #: K6: a step between consecutive team pose samples larger than
    #: ``max_robot_speed_mps * dt + pose_jump_tolerance_m`` is a reset
    #: (auto-start resetPose), not motion.  6.2 m/s = the team's
    #: kSpeedAt12Volts 4.94 m/s plus 25% (given in the Round 2 task).
    #: The tolerance must exceed a Kalman vision step: TUNE from steps
    #: measured in simulation and on the robot.
    max_robot_speed_mps: float = 6.2
    pose_jump_tolerance_m: float = 0.5
    #: A heading step beyond ``pose_heading_jump_limit_rad +
    #: max_robot_omega_radps * dt`` is a re-seed (seedFieldCentric).
    #: 11.8 rad/s = Autopilot's 540 deg/s pathfinding limit
    #: (commands/autopilot/Autopilot.java) plus the same 25% margin; the
    #: robot's true yaw-rate limit is not measured.
    pose_heading_jump_limit_rad: float = math.radians(20.0)
    #: External mode: treat the part of each team pose step that the
    #: robot's own reported speeds (DriveState/Speeds) do not explain as a
    #: correction of the FRAME (the team estimator's vision update), and
    #: move field-frame tracks and the pose history by it, so objects
    #: projected before and after the correction stay consistent.  Without
    #: it a pose gliding to the truth after a reset makes parked robots
    #: appear to move (Phase 3 parked benchmark).  Assumes the corrected
    #: error was already present when earlier observations were projected
    #: (true for drift and reset glides, not for a fresh shove, which the
    #: shove-recovery state handles).  Off until held-out evaluation.
    compensate_pose_corrections: bool = False
    #: Per-step correction below this is speed sampling noise (an
    #: acceleration of 5 m/s^2 changes a 20 ms step by about 1 mm).
    frame_correction_min_m: float = 0.003
    frame_correction_min_rad: float = 0.003
    #: How many per-step pose corrections (the step's departure from what
    #: the reported speeds predict) are kept for retuning the thresholds.
    correction_log_size: int = 4096
    max_robot_omega_radps: float = math.radians(540.0) * 1.25
    odometry_table: str = "Odometry"
    key_robot_x: str = "robot_x"
    key_robot_y: str = "robot_y"
    key_robot_theta: str = "robot_theta"
    key_timestamp: str = "timestamp"

    #: The RIO's odometry timestamp must ADVANCE within this many seconds or
    #: odometry is stale. Read repetition never counts as freshness.
    odometry_stale_timeout_s: float = 0.3
    #: How long a tag fix keeps being usable after it was taken.
    tag_stale_timeout_s: float = 1.0
    #: With odometry dead, a recent tag pose alone is trusted this long.
    tag_only_valid_s: float = 0.75

    # -- Correction strength ----------------------------------------------
    #: Blend weight of each accepted tag fix into the odometry correction.
    #: 0.0 ignores tags entirely; 1.0 snaps to every tag fix. This is an
    #: exponential complementary correction -- NOT a Kalman filter. See
    #: localization.py for the honest description of what it does.
    correction_alpha_translation: float = 0.15
    correction_alpha_heading: float = 0.10
    #: Scale the blend weight by the tag estimate quality (0..1).
    scale_alpha_by_quality: bool = True
    #: Never move the fused pose more than this per correction step. Stops a
    #: single bad tag solve from teleporting the robot.
    max_correction_step_m: float = 0.35
    max_correction_step_rad: float = math.radians(5.0)

    # -- Disagreement handling --------------------------------------------
    #: Log a warning above these.
    disagreement_warn_m: float = 0.75
    disagreement_warn_rad: float = math.radians(10.0)
    #: Above these, the tag fix is not blended at all (it is assumed wrong,
    #: or the odometry is wrong -- either way, do not average garbage).
    disagreement_reject_m: float = 2.0
    disagreement_reject_rad: float = math.radians(45.0)
    #: If disagreement stays above the reject threshold this long while tags
    #: are consistently visible, odometry is presumed broken and the pose is
    #: declared INVALID (we do not silently snap).
    disagreement_invalidate_after_s: float = 2.0

    # -- Shove recovery ----------------------------------------------------
    #: A shove (or wheel skid) moves the robot without the encoders seeing
    #: it, so odometry and the correction keep describing the OLD place.
    #: Tag fixes that disagree with the fused pose AT THEIR CAPTURE TIME by
    #: more than the trigger are not blended; they become recovery evidence.
    #: When ``recovery_confirm_frames`` distinct frames agree with EACH OTHER
    #: (and not with the current pose) the estimator enters RECOVERING: the
    #: pose is invalid and the app hard-stops every axis.  The correction is
    #: replaced (one reset, owned here) only when the evidence is sufficient;
    #: otherwise it stays RECOVERING and says why.  False disables all of
    #: this and restores the old reject-then-invalidate behaviour.
    #: Tuning on the real rover: docs/SHOVE_RECOVERY.md.
    recovery_enabled: bool = True
    recovery_trigger_m: float = 0.40
    recovery_trigger_rad: float = math.radians(12.0)
    #: Distinct frames whose implied poses agree, needed to enter RECOVERING.
    recovery_confirm_frames: int = 2
    #: Distinct frames needed to ACCEPT a new pose from one tag ID ...
    recovery_accept_frames: int = 4
    #: ... or from two or more independent tag IDs that corroborate it.
    recovery_accept_frames_multi: int = 2
    #: The accepted evidence must span at least this long (capture times),
    #: so one burst of near-identical exposures is not "several frames".
    recovery_min_span_s: float = 0.10
    #: Implied poses (all carried to the latest odometry sample) must agree
    #: within these to count as one consistent hypothesis.
    recovery_agree_m: float = 0.20
    recovery_agree_rad: float = math.radians(5.0)
    #: Evidence quality gates (single-tag geometry gets bad with distance).
    recovery_min_quality: float = 0.30
    recovery_max_tag_distance_m: float = 4.0
    #: pupil-apriltags ``pose_err`` ceiling (ambiguity proxy); None = unchecked.
    recovery_max_pose_error: Optional[float] = None
    #: Evidence older than this (capture time) is forgotten.
    recovery_evidence_window_s: float = 1.5
    #: Fresh frames agreeing with the CURRENT pose that cancel a suspicion
    #: (a single bad tag observation is a false alarm, not a shove).
    recovery_clear_frames: int = 2
    #: Frame keys remembered for "count a camera frame only once".
    recovery_seen_frames: int = 512

    # -- Validity ----------------------------------------------------------
    #: Require at least one accepted tag fix before the pose is ever valid.
    #: Leave True: without it, the fused pose is only as good as whatever
    #: the RIO happened to be initialized to.
    require_tag_initialization: bool = True
    #: Sanity bounds; a pose outside the field plus this margin is invalid.
    field_bounds_margin_m: float = 1.0

    apriltag: AprilTagConfig = field(default_factory=AprilTagConfig)

    # -- Time alignment ----------------------------------------------------
    #: Length of the timestamped fused-pose history used to project
    #: detections and tag fixes at THEIR measurement time.
    pose_history_s: float = 2.0
    #: A measurement newer than the newest pose sample by more than this is
    #: not extrapolated; it is dropped.
    max_pose_extrapolation_s: float = 0.05
    #: RIO odometry timestamps live in the RIO clock.  They are mapped into
    #: the Jetson's monotonic clock by a minimum-latency offset estimate.
    #: Until that converges, a sample is stamped with its RECEIVE time and
    #: carries this explicit latency bound.
    odometry_latency_limit_s: float = 0.05
    #: Samples used for the offset estimate (minimum filter).
    clock_offset_window: int = 50
    #: Offset jump beyond this means the RIO clock reset: history cleared.
    clock_reset_threshold_s: float = 0.25
    #: Tag observations whose frame is older than this are rejected.
    tag_max_age_s: float = 0.30
    #: Two or more tags that disagree by more than this (with no 3-tag
    #: majority) have no usable consensus: the whole fix is rejected.
    tag_consensus_m: float = 0.50
    tag_consensus_rad: float = math.radians(10.0)

    # Fallback field size used ONLY for bounds checks when the layout JSON is
    # absent. MUST INPUT if you run without the layout: official 2026 field
    # dimensions. Tag localization is disabled entirely without the layout.
    fallback_field_length_m: Optional[float] = None
    fallback_field_width_m: Optional[float] = None


# ===========================================================================
# World model
# ===========================================================================


@dataclass
class WorldModelConfig:
    #: Two detections of the same class from DIFFERENT cameras within this
    #: distance are treated as one object (cross-camera de-duplication).
    merge_distance_game_piece_m: float = 0.40
    merge_distance_robot_m: float = 0.90
    #: Two ROBOT detections from the SAME camera merge only within this
    #: distance (two bumper faces of one robot).  Two robots passing each
    #: other are ~0.8-0.9 m apart centre to centre; merging them at 0.90 made
    #: two robots one track.  UNVERIFIED DEFAULT: check against footage of
    #: one robot seen corner-on (two bumper boxes) at your mounting height.
    merge_distance_robot_same_camera_m: float = 0.65

    #: Gate for associating an observation with an existing track.
    gate_game_piece_m: float = 0.60
    gate_robot_m: float = 1.20

    #: Position smoothing weight applied to each new measurement.
    position_alpha: float = 0.5

    # -- Velocity ----------------------------------------------------------
    #: Velocity is fitted by least squares over RAW measurements inside this
    #: window -- never by differencing the smoothed position, which lags and
    #: biases the estimate low.
    velocity_window_s: float = 0.60
    #: A clipped (partial) robot box within this long of a full view keeps the
    #: track alive and refreshes its extent, but does not move it or enter the
    #: velocity fit: its centre is biased (up to ~0.4 m in simulation).
    partial_trust_window_s: float = 0.5
    #: ... but only while the clipped centre lies within this of the track's
    #: prediction (the clipped-centre error bound measured in simulation,
    #: ~0.4 m); farther means the robot maneuvered, and it is used.
    partial_consistency_m: float = 0.45
    velocity_min_samples: int = 3
    velocity_min_span_s: float = 0.15
    #: A robot's last valid velocity is kept for up to this long when the fit
    #: window holds too few samples (a gap in usable views), instead of being
    #: reset to "unknown" by one isolated detection.
    velocity_hold_s: float = 1.0
    #: Robot turn rate (rate of change of the velocity direction) is the
    #: direction change between valid velocity fits this far apart, used only
    #: while both speeds exceed turn_rate_min_speed_mps.
    turn_rate_window_s: float = 0.3
    turn_rate_min_speed_mps: float = 0.5
    max_speed_game_piece_mps: float = 6.0
    max_speed_robot_mps: float = 6.0
    #: "adaptive" (default): a straight-line fit over the window UNLESS a
    #: line that bends at one sample (a velocity change) explains the samples
    #: significantly better, judged against the measurement noise below; then
    #: the velocity after the bend is used.  Steady motion keeps the full
    #: low-noise window; a brake or reversal is followed within a few samples.
    #: "window": the previous fixed-window fit, kept for comparison.
    velocity_estimator: str = "adaptive"
    #: 1-sigma position noise of ONE field observation, per axis, metres.
    #: UNVERIFIED DEFAULT -- measure it: park a robot, record its track for
    #: 10 s at the ranges you care about, take the per-axis standard
    #: deviation.  Too small => the estimator treats noise as maneuvers and
    #: velocity gets noisier; too large => it reacts to maneuvers later.
    measurement_noise_robot_m: float = 0.05
    measurement_noise_game_piece_m: float = 0.05
    #: Required drop in squared residual (in units of noise variance) before
    #: a velocity change is accepted.  Higher = fewer false maneuvers on a
    #: steady robot, later reaction to a real one.
    maneuver_threshold: float = 16.0
    #: A robot's fitted speed below this many velocity sigmas is reported
    #: as zero (velocity still valid, sigma kept, so the prediction region
    #: still grows with the uncertainty).  A young track's few samples, or a
    #: centre that wobbles while WE turn, otherwise produce a confident
    #: false velocity that is coasted and acted on (close_parked_turn:
    #: 0.54 m/s from a parked robot, 1.5 sigma).  0 disables.  2 (offline
    #: bench, simulation): parked false motion 56 -> 21 frames in 20 noisy
    #: runs, start-from-rest detection unchanged (0.17 s), a steady 0.3 m/s
    #: robot zeroed in 1% of cycles (9% at 3).  TUNE with real detector noise.
    #: OFF (0) by default: live crowd, 2 x 10 seeds (simulation), contact
    #: time 9.2 s -> 57.6 s, 2 -> 7 of 20 trials over 1 s of contact
    #: (permutation p = 0.047) with this rule and the clipped-only rule on.
    #: Slow movers read as parked lose their predicted sweep.  Not promoted.
    velocity_zero_below_sigma: float = 0.0
    #: A velocity window holding only clipped boxes: motion within the
    #: clipped-centre bound (partial_consistency_m over velocity_window_s)
    #: reads zero.  Off by default for the same crowd result.
    clipped_drift_is_not_motion: bool = False

    # -- Aging -------------------------------------------------------------
    #: An observation must be seen this many times before it is reported.
    min_hits_to_confirm: int = 2
    #: Track is "recent" below this staleness, "aging" above it.
    fresh_timeout_game_piece_s: float = 0.5
    fresh_timeout_robot_s: float = 0.5
    #: Track is deleted above this staleness.
    expire_timeout_game_piece_s: float = 2.0
    #: 4 s (was 1.5): a robot we turned away from is still an obstacle.  In
    #: the Phase 2 parked-blocker benchmark a 1.5 s memory let the planner
    #: forget a parked robot behind us and strafe into it at 2.8 m/s.  A
    #: track in space a camera can see but that matches no detection is still
    #: cleared after clear_in_view_after_s.  TUNE on real footage.
    expire_timeout_robot_s: float = 4.0
    #: A CONFIRMED robot last seen PARKED (valid velocity at most
    #: ``view_clear_moving_mps``) is kept as an obstacle for up to this long
    #: out of view (s), instead of ``expire_timeout_robot_s``: time out of view
    #: is no evidence that it left.  It is still deleted as soon as a camera
    #: sees its spot empty (``clear_in_view_after_s``).  Phase 2 parked
    #: benchmark seed 5: a 4 s expiry during a search turn let the planner
    #: route through a parked robot at 1.7 m/s.  0 disables.  TUNE on footage
    #: (how long robots really stay parked; ghost obstacles block routes).
    hold_parked_robot_s: float = 30.0
    #: "Parked" for the hold above: fitted speed at most this (m/s).  Wider
    #: than view_clear_moving_mps because a parked robot's fitted velocity is
    #: noisy (parked_v4 seed 3 read 0.29 m/s and expired).  A held track is
    #: extrapolated at most max_prediction_horizon_s, so a slow robot is kept
    #: near where it was last heading.  TUNE with the real detector's noise.
    hold_parked_max_speed_mps: float = 0.5
    #: "Seen empty": a ROBOT track whose predicted position is clearly inside
    #: a camera's view (bearing at least ``view_clear_edge_margin_deg`` inside
    #: the edge, range below ``view_clear_range_m``) and that camera produced
    #: a frame, but no detection has matched it for this long, is deleted.
    #: Out of every view, it lives for ``expire_timeout_robot_s``.  Lets a
    #: narrow-camera robot remember a robot it has turned away from, without
    #: keeping ghosts in space it can see.  None disables.
    clear_in_view_after_s: Optional[float] = 0.5
    #: Range out to which the detector reliably sees a robot.  UNVERIFIED
    #: DEFAULT: measure the detection range of a bumper with your camera.
    view_clear_range_m: float = 5.0
    view_clear_edge_margin_deg: float = 5.0
    #: "Seen empty" needs the robot's whole visible width inside the view
    #: (bearing of its centre plus its angular half-width plus the edge
    #: margin), not just its centre: a robot half past the image edge gives
    #: clipped boxes that may not range (parked_v4 seed 5).  Physical half
    #: width of a robot frame with bumpers, not the occupancy radius (which
    #: includes position uncertainty).  0.43 m = the simulated robots' half
    #: side.  MUST INPUT for a season's typical robot size.
    view_clear_robot_half_width_m: float = 0.43
    #: A track moving faster than this (m/s) is not cleared "seen empty" once
    #: it has been unseen longer than ``max_prediction_horizon_s``: past the
    #: horizon its predicted position no longer follows it.
    view_clear_moving_mps: float = 0.2
    #: Confidence decays linearly to zero across the expire timeout.
    #: Tracks below this confidence are not reported to navigation.
    min_report_confidence: float = 0.15
    #: Reject observations projected this far outside the field.
    field_margin_m: float = 0.5
    #: Cap on how far a stale track is extrapolated for collision checks.
    max_prediction_horizon_s: float = 1.0
    #: Two robot centres can never be closer than this: half the width of the
    #: smallest robot plus half of the next one, face to face.  An UNOBSERVED
    #: robot track whose collision-check position (last seen + velocity,
    #: capped at max_prediction_horizon_s) lies this close to a robot observed
    #: this cycle is a stale duplicate of it and is dropped.  0.6 m sits well
    #: under two bumpered robots touching (>= ~0.75 m); assumption, not a
    #: measurement.  0 disables.
    robot_exclusion_m: float = 0.6
    #: Identity memory for a robot that left every view (e.g. the blind wedge
    #: between a front and a rear camera): after expiry it is no longer
    #: reported, but for this long (since last seen) a new observation close
    #: to where its own motion predicts it revives the SAME track.  0 disables.
    reacquire_window_s: float = 6.0
    #: The re-association gate grows by this much per second unseen
    #: (on top of gate_robot_m), up to reacquire_max_gate_m.
    reacquire_gate_growth_mps: float = 0.5
    reacquire_max_gate_m: float = 2.0
    #: When the alliance is unknown or stale, a detected robot cannot be
    #: classified. True (the conservative default) treats it as an obstacle;
    #: it is then reported in the opponent list, because "a robot we cannot
    #: identify" is exactly what we must not drive through. Setting this
    #: False makes the robot ignore unidentifiable robots -- do not.
    treat_unknown_robots_as_obstacles: bool = True
    #: NOTE (v2): the flag above now only affects the LEGACY
    #: ``opponents_field_*`` list.  Collision avoidance uses EVERY physical
    #: robot -- teammates and unknowns included -- regardless of it.

    # -- Alliance evidence (colour cameras only) ----------------------------
    #: A robot track's colour is CONFIRMED once one colour has accumulated
    #: this much confidence-weighted evidence...
    alliance_confirm_weight: float = 1.2
    #: ...and makes up at least this fraction of all colour evidence.
    #: Conflicting evidence (flicker, two cameras disagreeing) drops it back
    #: to unknown; the track's identity is unaffected either way.
    alliance_confirm_ratio: float = 0.8


# ===========================================================================
# Navigation
# ===========================================================================


@dataclass
class NavigationConfig:
    # -- Fuel target selection --------------------------------------------
    collection: CollectionConfig = field(default_factory=CollectionConfig)
    #: Fuel tracks within this radius of each other form one "pocket".
    cluster_radius_m: float = 1.00
    #: Round-1 H2: a pocket's COUNT is the number of confirmed fuel tracks
    #: in density-grid cells of this size within ``cluster_radius_m`` of the
    #: pocket centre -- meaningful even when association is imperfect.
    pocket_cell_m: float = 0.25
    #: Score weights. Higher total score wins.
    weight_density: float = 1.0        # per additional piece in the pocket
    weight_distance: float = 0.35      # subtracted per meter to the pocket
    weight_heading: float = 0.15       # subtracted per radian of turn needed
    weight_freshness: float = 0.60     # multiplied by mean track confidence
    weight_obstacle_risk: float = 2.5  # subtracted per unit of blocking risk
    #: A pocket whose straight-line path is blocked loses this much score.
    blocked_path_penalty: float = 4.0
    #: Ignore fuel further away than this.
    max_target_distance_m: float = 6.0
    #: Never target a point closer than this to a field wall.
    wall_margin_m: float = 0.50

    #: Autonomous motion from the planner needs field geometry marked
    #: ``verified: true`` (measured / taken from official drawings).  An
    #: unverified map -- e.g. the competition file, which has the perimeter
    #: only, or the SYNTHETIC practice map -- still plans and is displayed,
    #: but the navigator outputs a hard stop with stop_reason
    #: ``geometry_unverified``.  Set True ONLY for simulation, or after you
    #: have deliberately accepted the map (the offline demo sets it).
    allow_unverified_geometry: bool = False
    #: Terrain zone kind (field-geometry ``terrain[].kind``, e.g. "bump") ->
    #: the MEASURED speed at which THIS robot may cross it, m/s.  A kind that
    #: is missing or None is IMPASSABLE: the planner routes around it.  The
    #: navigator slows so that the footprint's leading edge reaches the zone
    #: at or below this speed, and holds it until the footprint has cleared.
    #: MUST INPUT before crossing any bump: drive it slowly on the real
    #: robot and record the highest speed that stays controlled.
    terrain_crossing_speed_mps: Dict[str, Optional[float]] = field(default_factory=dict)
    #: Deceleration used to plan the approach to terrain (<= max_decel_mps2).
    terrain_decel_mps2: float = 1.0

    # -- Approach ----------------------------------------------------------
    max_speed_mps: float = 2.0           # MUST INPUT: your drivetrain's safe assisted-driving speed cap, m/s
    max_omega_radps: float = 3.0         # MUST INPUT: your drivetrain's safe assisted-driving turn-rate cap, rad/s
    approach_kp: float = 1.6             # m/s per meter of position error
    heading_kp: float = 2.5              # rad/s per radian of heading error
    slow_radius_m: float = 1.20          # begin decelerating inside this radius
    arrive_tolerance_m: float = 0.30

    # -- Opponent avoidance ------------------------------------------------
    opponent_radius_m: float = 0.55      # MUST INPUT: half the diagonal of a bumpered FRC robot, meters (measure one)
    own_robot_radius_m: float = 0.55     # MUST INPUT: half the diagonal of YOUR bumpered robot, meters
    #: Half bumper length (along heading) and half width of YOUR robot, for
    #: direction-dependent checks.  None == own_robot_radius_m / sqrt(2).
    own_half_length_m: Optional[float] = None
    own_half_width_m: Optional[float] = None
    #: The robot's free top speed (informational; caps are max_speed_mps).
    robot_top_speed_mps: Optional[float] = None
    safety_margin_m: float = 0.35
    #: Escaping from inside a robot's margin, every planner step must gain
    #: clearance of at least this fraction of its length (0.5: no more than
    #: 60 deg from straight away).  0 = any strict gain, which let routes
    #: slide around a parked robot almost tangentially (parked run seed 6:
    #: 0.024 m corner clearance).  Tuning value, not a physical measurement.
    #: Off by default: 0.5 changes when the unseen-robot guard releases
    #: (tests/test_unseen_guard.py stop_look case moves closer to a lost
    #: robot), so it is benchmarked as a sim arm (FRC_SIM_ESCAPE_RATIO) first.
    escape_min_outward_ratio: float = 0.0
    #: The same rule for exploration only: plans to SEARCH points (no fuel
    #: in reach) must leave a robot's margin at this ratio.  A search point
    #: has no reason to scrape along a robot's face; the parked fixture's
    #: stay-put check failed 10/10 at da8e49a because search routes slid
    #: around the parked robot to 0.024 m.  Fuel and goal routes keep
    #: ``escape_min_outward_ratio``.  Tuning value, not a measurement.
    search_escape_min_outward_ratio: float = 0.5
    #: A stationary search turn is not started while any robot's footprint
    #: circle is within own_robot_radius_m + its radius + this margin: a
    #: turning rectangle swings its corners outward into a robot alongside
    #: (crowd bench: most contacts we started while stopped).  Simulation-
    #: tuned; check against the real bumper shape.
    search_turn_reach_margin_m: float = 0.05
    #: Opponent tracks are extrapolated this far ahead when checking paths.
    prediction_horizon_s: float = 0.75
    #: Strength of the sideways push away from a threatening opponent.
    avoid_gain: float = 1.5
    #: Opponents further than this are ignored for avoidance.
    avoid_consider_radius_m: float = 3.0

    # -- Search behavior ---------------------------------------------------
    #: Rotation used while searching. This is the ONLY motion permitted when
    #: the pose is invalid (see rule below) because spinning in place needs
    #: no field coordinates.
    search_rotation_radps: float = 1.0
    #: When the pose is INVALID the robot must never translate. Set False to
    #: also suppress the search rotation (fully neutral output).
    allow_search_rotation_when_pose_invalid: bool = True
    #: When the pose is VALID but no fuel is known, drive to this point.
    #: MUST INPUT: a sensible staging point in official 2026 field
    #: coordinates -- typically field center. Leave None and the robot will
    #: spin-search in place instead of driving anywhere.
    search_point_field: Optional[Tuple[float, float]] = None
    # Search rotation, made unambiguous.  Historically one flag,
    # ``rotate_while_searching``, controlled rotation WHILE MOVING to the
    # search point only; stationary search always rotated.  The two are now
    # separate settings:
    #: Spin while TRANSLATING to the search point (sweeps the cameras).
    search_rotate_while_moving: bool = True
    #: Spin while STATIONARY: no search point configured, or arrived at it.
    search_rotate_when_stationary: bool = True
    #: DEPRECATED alias.  None == unset.  If set, it overrides
    #: ``search_rotate_while_moving`` ONLY (its historical meaning), and
    #: validate_config warns.  It never controlled stationary search.
    rotate_while_searching: Optional[bool] = None
    #: How the moving search rotates (holonomic only, when rotating while
    #: moving is enabled).  "spin": continuous rotation at
    #: ``search_rotation_radps`` (the cameras sweep a full circle, but with
    #: front cameras only the robot often translates backwards into space no
    #: camera has seen, and the unseen-space cap holds it at its floor speed).
    #: "scan": sweep the heading back and forth within
    #: ``search_scan_amplitude_deg`` of the travel direction at the same rate,
    #: so the travel direction stays inside a front camera's view.
    search_moving_mode: str = "spin"
    #: Half-width of the "scan" sweep around the travel direction, degrees.
    #: Keep it below half the narrowest front camera's horizontal FOV, minus
    #: a margin, so the travel direction stays in view.  Assumption (the
    #: placeholder camera has a ~70 deg FOV): 25 deg.
    search_scan_amplitude_deg: float = 25.0

    # -- Planner (mode == "planner") ---------------------------------------
    #: "planner": grid A* over inflated static + dynamic obstacles, with a
    #: path follower (default).  "reactive": the legacy straight-line
    #: approach + repulsion push, kept for comparison only.
    mode: str = "planner"
    #: "holonomic" (swerve/mecanum FRC robot) or "differential" (a rover
    #: that cannot strafe: vy is always 0 in the robot frame).
    drive_profile: str = "holonomic"  # MUST INPUT: what your drivetrain actually is
    grid_resolution_m: float = 0.10
    #: K8: the team's PathPlanner navgrid (deploy/pathplanner/navgrid.json)
    #: as the static obstacle map, so the Jetson and PathPlanner agree on
    #: what is blocked.  Copy it with scripts/sync_navgrid.py.  Empty or
    #: missing: plan with field_geometry alone (logged).
    navgrid_path: str = ""
    #: Wall clearance = own_robot_radius_m + this.
    wall_margin_extra_m: float = 0.10
    #: Number of future samples a moving robot is inflated along.
    prediction_steps: int = 3
    #: Staging (off at 0): when the best fuel target is rejected because a
    #: robot covers it (goal_blocked), drive to the nearest point that keeps
    #: the full clearance within this distance (m) of that fuel, facing it,
    #: instead of holding.  Only if that gets us stage_min_progress_m closer.
    #: Crowd bench: 66-80% of goal_blocked fuel really had a robot within
    #: the clearance (simulation truth), so the clearance is not relaxed.
    stage_near_blocked_fuel_m: float = 0.0
    stage_min_progress_m: float = 0.3
    #: An unseen robot's obstacle grows this fast (m/s), bounded below.
    stale_robot_growth_mps: float = 1.0
    max_stale_growth_m: float = 0.6
    #: Unseen-robot guard.  A robot seen within ``unseen_guard_max_age_s``
    #: but not for ``unseen_guard_after_s`` may have moved anywhere within
    #: reach = min(unseen_robot_speed_mps * time unseen, unseen_guard_max_reach_m)
    #: of its last position.  If the next ``unseen_guard_lookahead_s`` of
    #: our route (plus stopping distance) would bring our footprint into that
    #: area AND closer than we are now, translation stops and the robot turns
    #: to look at the last known position (bounded wait: the memory window).
    #: ``unseen_robot_speed_mps`` is an ASSUMPTION about other robots, not a
    #: measurement: FRC robots can exceed 4 m/s; set it for the venue.
    #: While escaping from inside the clearance margin, a differential rover
    #: turns in place until within this angle of the escape leg.
    escape_align_rad: float = 0.12
    #: While stopped for no_route, turn in place toward the remembered robot
    #: unseen longest (within this range) so it can be confirmed or cleared.
    no_route_look: bool = True
    no_route_look_range_m: float = 5.0
    unseen_guard: bool = True
    #: ...only for robots seen MOVING (>= crossing_min_robot_speed_mps)
    #: within this long before they were last seen.  A robot last seen
    #: parked keeps the planner's ordinary staleness growth instead: guarding
    #: it made a rover passing a parked robot look back at it forever.
    unseen_guard_recent_motion_s: float = 1.0
    #: Also guard robots with an UNKNOWN velocity (seen too briefly to fit
    #: one) under the "risk" policy: it may already be moving at up to v_max,
    #: reach v_max * tau, bounded by unseen_guard_max_reach_m.  False restores
    #: 0993e0c (only robots seen moving are guarded).
    unseen_guard_unknown: bool = True
    #: Robots last seen PARKED (velocity measured ~0): reach from rest,
    #: 0.5 * a * tau^2 (<= v_max * tau).  With the assumed acceleration a
    #: parked robot near the route reaches the cap within a second or two of
    #: leaving view, so the usual response is ONE look (see
    #: ``unseen_guard_parked_recheck_s``); a robot that moved while unseen is
    #: then handled as a moving one.  False: parked robots keep only the
    #: planner's ordinary staleness growth (0993e0c behaviour).
    unseen_guard_parked: bool = True
    #: After a stop-to-look finds a parked robot still parked where it was,
    #: do not look at it again for this long (s) while its estimate stays
    #: within 0.25 m of that spot.  This is an ACCEPTED risk: if it starts
    #: moving while out of view in that window we only respond once it is
    #: seen again (or the hold guard sees it coming).
    unseen_guard_parked_recheck_s: float = 6.0
    unseen_guard_after_s: float = 0.3
    unseen_guard_max_age_s: float = 3.0
    unseen_robot_speed_mps: float = 1.0
    unseen_guard_max_reach_m: float = 1.2
    unseen_guard_lookahead_s: float = 1.0
    #: Stop turning once the last known position is within this angle of our
    #: heading (inside a 70 degree camera's view with some margin).
    unseen_look_half_angle_rad: float = 0.45
    #: How to respond to a lost robot (same candidates either way: seen moving
    #: within ``unseen_guard_recent_motion_s``, unseen for ``unseen_guard_after_s``
    #: .. ``unseen_guard_max_age_s``).
    #:   "risk"      -- compare where it could plausibly be (last estimate moved
    #:                  at its last velocity, plus a deviation disc that grows as
    #:                  0.5 * unseen_robot_accel_mps2 * tau^2, bounded by
    #:                  unseen_robot_speed_mps and unseen_guard_max_reach_m) with
    #:                  OUR timed footprint over the stopping envelope; choose the
    #:                  fastest of continue / slow while progressing (/ turn to
    #:                  look while moving on a holonomic drive) that keeps
    #:                  ``unseen_guard_margin_m``; otherwise a clear detour;
    #:                  otherwise stop and turn to look.
    #:   "stop_look" -- the 5d1924c behaviour: any route sample inside the
    #:                  reach disc around the LAST position stops and turns.
    unseen_guard_policy: str = "risk"
    #: ASSUMPTIONS about OTHER robots and our own pipeline (not measured):
    #: an FRC drivetrain accelerates ~3 m/s^2 on carpet; camera-to-command
    #: latency is unverified until timed on the Jetson.
    unseen_robot_accel_mps2: float = 3.0
    unseen_guard_latency_s: float = 0.10
    unseen_guard_margin_m: float = 0.10
    #: speed caps tried, as fractions of max_speed_mps, fastest first
    unseen_guard_speed_fractions: Tuple[float, ...] = (1.0, 0.75, 0.5, 0.3, 0.15)
    #: Hard budgets.  Exceeding either fails the plan with a reason.
    max_plan_time_s: float = 0.020
    max_expansions: int = 40000
    #: A per-cycle planning-time deadline; misses are counted and reported.
    planning_deadline_s: float = 0.020
    #: Experimental shared cutoff. Long blocked routes can starve recovery.
    shared_route_budget: bool = False
    #: Replan at least this often even if nothing changed...
    replan_period_s: float = 0.5
    #: ...and never more often than this, except on an obstruction.
    min_replan_interval_s: float = 0.10
    #: Candidate targets planned per cycle (best desirability first).
    max_candidates_planned: int = 4
    #: Target-switch hysteresis: a new target must beat the current one by
    #: this much score, and the current must be held at least this long.
    target_switch_margin: float = 0.75
    target_min_dwell_s: float = 0.5
    #: Route hysteresis: on a PERIODIC replan to the same target (the current
    #: path is still collision-free), only switch to the new path if it is
    #: shorter than what is left of the current one by this much.  Stops a
    #: rover flip-flopping between two routes around a moving robot.
    route_switch_margin_m: float = 0.75
    #: After an obstruction forced a new route, keep it (while it stays
    #: collision-free) for at least this long before a periodic replan may
    #: switch back: a slowly crossing robot otherwise causes route flapping.
    route_commit_after_obstruction_s: float = 2.5
    #: Keep following a committed fuel target this long after it drops out
    #: of the confirmed track list (it left the camera's view while the
    #: route turned away).  Marked "remembered" in the decision record.
    target_memory_s: float = 2.0
    # -- Follower ----------------------------------------------------------
    max_accel_mps2: float = 1.5       # MUST INPUT: drivetrain's safe assisted acceleration
    max_decel_mps2: float = 2.0       # MUST INPUT: measured braking deceleration (stopping distance)
    max_alpha_radps2: float = 6.0
    lookahead_m: float = 0.6
    arrive_heading_tolerance_rad: float = math.radians(5.0)
    #: Differential only: turn in place when the heading error exceeds this.
    diff_turn_in_place_rad: float = math.radians(35.0)
    #: Keep this much free distance ahead beyond the stopping distance.
    stopping_buffer_m: float = 0.15

    # -- Timing-aware crossing (see crossing.py) ------------------------------
    #: "timed" (default): a MOVING robot is checked against our predicted
    #: position at the SAME future instants; we continue, slow briefly,
    #: detour or hold.  "swept": the previous behaviour, kept for comparison
    #: -- the robot's predicted positions become static circles the route
    #: must avoid, whenever we would get there.
    crossing_mode: str = "timed"
    #: Robots slower than this are stationary obstacles for the route planner.
    crossing_min_robot_speed_mps: float = 0.20
    #: ...and so are robots whose speed is within this many standard
    #: deviations of zero (a far, parked robot's range noise looks like motion).
    crossing_speed_sigmas: float = 2.5
    #: After a yield or hold, continuing must be clear by this much MORE than
    #: the margin before we resume (deadband against flip-flopping).
    crossing_resume_margin_m: float = 0.15
    #: The CURRENT maneuver stays chosen while its margin is above minus this
    #: (still clear of contact by margin - slack), so estimate noise near the
    #: threshold does not flip the decision every cycle.
    crossing_keep_slack_m: float = 0.10
    #: A robot estimate older than this is not extrapolated; the planner
    #: treats it as a (growing) stale obstacle instead.
    crossing_max_track_age_s: float = 1.0
    #: How far ahead both motions are compared, and the step.
    crossing_horizon_s: float = 4.0
    crossing_dt_s: float = 0.05
    #: Required edge-to-edge distance at the closest instant (on top of both
    #: footprints).  Defaults to the planner's safety margin.
    crossing_margin_m: float = 0.35
    #: Hold / turn-in-place traffic guard.  While our command has no
    #: translation (holding, turning in place, stopped to look, no route,
    #: searching, arrived), each VISIBLE moving robot's predicted path
    #: (constant velocity, its footprint growing by
    #: ``hold_guard_growth_mps``) is compared with our footprint for
    #: ``hold_guard_horizon_s``.  If holding (or finishing the turn: our
    #: footprint is a circle, so turning does not change it) keeps less than
    #: ``hold_guard_margin_m`` edge to edge, short escape moves (forward /
    #: back on a differential drive, eight directions on a holonomic one, at
    #: ``hold_guard_speed_frac`` of max speed, at most ``hold_guard_max_m``,
    #: checked against walls, structures and every other robot) are compared
    #: and the one that keeps the most clearance is taken if it improves on
    #: holding by ``hold_guard_min_gain_m``.  Otherwise we hold and the record
    #: says contact may be unavoidable from what we can see.
    hold_guard: bool = True
    hold_guard_horizon_s: float = 2.0
    hold_guard_margin_m: float = 0.15
    hold_guard_growth_mps: float = 0.15
    hold_guard_speed_frac: float = 0.6
    hold_guard_max_m: float = 1.0
    hold_guard_min_gain_m: float = 0.10
    #: The guard also checks SLOW motion (at most this speed, m/s): the
    #: follower creeping back toward its route is compared with the escape
    #: options exactly like a hold.  Faster motion is the crossing check's job.
    hold_guard_apply_below_mps: float = 0.40
    #: When even holding would end in contact, escape at full speed rather than
    #: ``hold_guard_speed_frac``.
    hold_guard_escape_full_speed: bool = True
    #: Keep an escape move at least this long (s) unless it becomes infeasible,
    #: so it does not alternate with the follower every cycle.
    hold_guard_commit_s: float = 0.6
    #: Keep moving.  When the planner would otherwise stand still for a
    #: planning reason -- no feasible route, nothing known, holding heading
    #: near a robot -- compare short moves in ``keep_moving_directions``
    #: directions (accelerating at ``max_accel_mps2`` toward
    #: ``keep_moving_speed_frac`` of max speed, at most ``keep_moving_max_m``)
    #: and take the most useful one that is safe: never deeper into a
    #: structure's or a robot's margin than now, and clear of moving robots'
    #: predicted paths for ``keep_moving_horizon_s`` by the hold-guard margin.
    #: Useful = progress toward the most desirable blocked target, getting
    #: out of a margin we start inside, and ending where a route to it exists
    #: (checked for the ``keep_moving_route_checks`` best options).  Safety
    #: stops (pose, geometry, stale data, imminent collision) are never
    #: overridden, and Java's veto still checks every request.  It holds only
    #: when no move is safe, and says so.
    keep_moving: bool = False
    keep_moving_directions: int = 16
    keep_moving_horizon_s: float = 1.0
    keep_moving_max_m: float = 1.2
    keep_moving_speed_frac: float = 0.8
    keep_moving_route_checks: int = 3
    #: Keep the previous direction unless another scores this much better.
    keep_moving_min_gain: float = 0.15
    keep_moving_commit_s: float = 0.6
    #: How keep-moving picks its move.  "tactical" (frc_perception/tactical.py):
    #: samples velocity commands (directions x speeds) from the current
    #: velocity, checks each against every robot track at the same future
    #: instants with the roboRIO veto's own model (react, then brake), and
    #: scores progress on a cost-to-go map that routes around structures and
    #: robots.  "sample": the earlier fixed-speed direction sampler.
    keep_moving_mode: str = "tactical"
    #: Mirror of the roboRIO veto (Constants.Jetson.OBSTACLE_*) so the Jetson
    #: never asks for a motion Java would refuse.  UNVERIFIED on hardware:
    #: change both sides together after measuring braking.
    tactical_react_s: float = 0.2
    tactical_brake_mps2: float = 2.0
    tactical_hard_margin_m: float = 0.10
    tactical_growth_accel_mps2: float = 0.3
    tactical_horizon_s: float = 1.2
    tactical_directions: int = 24
    #: Reachable viewpoint.  When there is no route only because of a robot
    #: track we can no longer see (its last position blocks a gap), compare
    #: WAITING for the track to expire with DRIVING to a nearby spot from
    #: which a camera can actually observe that position -- within
    #: ``viewpoint_range_m``, at least ``viewpoint_edge_margin_deg`` inside
    #: the field of view, line of sight clear of mapped structures and other
    #: robots -- so the "seen empty" rule (world_model.clear_in_view_after_s)
    #: can clear it.  The viewpoint must be reachable by a planned route; the
    #: usual stopping-distance limits apply while driving there.  The track
    #: lifetime is NOT changed.  ``viewpoint_range_m`` must stay below
    #: world_model.view_clear_range_m (validated at startup).  UNVERIFIED:
    #: both ranges depend on the real detector's range.
    viewpoint_search: bool = True
    viewpoint_range_m: float = 4.5
    viewpoint_edge_margin_deg: float = 8.0
    viewpoint_min_gain_s: float = 1.0
    viewpoint_max_candidates: int = 6
    #: The other robot's position uncertainty grows this fast with
    #: prediction time (doubled while its track reports a maneuver), capped.
    crossing_uncertainty_mps: float = 0.10
    crossing_max_uncertainty_m: float = 0.30
    #: Yield options: speed caps (fractions of max_speed_mps) and durations;
    #: the shortest clear duration of each cap is considered.
    crossing_yield_speed_fractions: Tuple[float, ...] = (0.5, 0.25, 0.0)
    crossing_yield_durations_s: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    #: Option cost = estimated time to the end of the route + these.
    crossing_stop_penalty: float = 0.5      # per second spent stopped
    crossing_detour_penalty_s: float = 0.75  # a new route has its own risks
    #: Seconds of predicted motion recorded for the display.
    crossing_display_s: float = 2.0


# ===========================================================================
# Virtual controller
# ===========================================================================


@dataclass
class ControllerConfig:
    #: SAFETY DEFAULT. While False the adapter publishes a fully neutral
    #: gamepad and enabled=false. The roboRIO must ALSO gate on its own
    #: deadman; the Jetson is never the last line of defense.
    enabled: bool = False

    #: True when your teleop drive code interprets the sticks as
    #: field-relative. False means robot-relative sticks, and the adapter
    #: rotates the field-frame command by -heading before mapping.
    field_oriented_drive: bool = True  # MUST INPUT: match your robot's teleop binding

    # MUST INPUT: verify all three of these with the robot ON BLOCKS.
    # Joystick polarity differs between robot codebases and there is no
    # convention safe enough to assume. WPILib's examples negate the Y axis
    # of a pushed-forward stick, hence the defaults -- confirm anyway.
    invert_left_x: bool = True   # left stick X drives strafe
    invert_left_y: bool = True   # left stick Y drives forward/back
    invert_right_x: bool = True  # right stick X drives rotation

    #: Command magnitude that maps to full stick deflection.
    full_scale_speed_mps: float = 2.0    # MUST INPUT: the speed your teleop maps to a fully deflected stick
    full_scale_omega_radps: float = 3.0  # MUST INPUT: the turn rate your teleop maps to a fully deflected stick

    #: K12: the robot's teleop drives field-centric in OPERATOR perspective
    #: (WPILib/CTRE: forward on the stick is away from the driver, so on
    #: red it is field -X).  When True a blue-origin field command is
    #: rotated 180 deg on red, and with the alliance unknown NO translation
    #: is sent.
    operator_perspective: bool = False
    #: K12: the robot ignores translation requests below this speed (its
    #: teleop deadband).  Smaller requests are refused (published as zero)
    #: and logged, rather than sent and silently ignored.  0 disables.
    translation_deadband_mps: float = 0.0
    #: Axis magnitudes below this publish as exactly 0.0.
    deadband: float = 0.03
    #: Hard clamp on every axis after scaling.
    output_limit: float = 0.85
    #: Maximum axis change per second (jerk limiting). None disables.
    #: Applies to ORDINARY driving only: hard stops and inhibited
    #: translation bypass it (see virtual_controller.py).
    slew_rate_per_s: Optional[float] = 3.0
    #: A command computed from evidence older than this is refused and
    #: published as a hard stop (None disables the check).
    max_command_age_s: Optional[float] = 0.25

    #: NetworkTables table the gamepad is published to.
    table_name: str = "VirtualController"


# ===========================================================================
# NetworkTables / application
# ===========================================================================


@dataclass
class NetworkTablesConfig:
    #: MUST INPUT: your FRC team number. The NT4 client uses it to find the
    #: roboRIO (10.TE.AM.2). 0 means "not configured" and run.py --check
    #: fails on it.
    team_number: int = 0
    #: Set to an explicit host/IP (e.g. "10.12.34.2" or "127.0.0.1") to skip
    #: team-number discovery. Useful with a desktop NT server for testing.
    server_override: str = ""
    client_identity: str = "jetson-perception"
    perception_table: str = "Perception"
    fms_table: str = "FMSInfo"
    key_is_red_alliance: str = "IsRedAlliance"
    #: Alliance information older than this is treated as UNKNOWN.
    alliance_stale_timeout_s: float = 5.0
    #: Log a state change if the connection flaps; this bounds retry noise.
    reconnect_log_period_s: float = 10.0

    # -- The team's robot pose stream (K1) -----------------------------------
    #: Read the robot pose from the team's CTRE telemetry (Pose2d struct,
    #: blue-origin field frame).  Source: Telemetry.telemeterize in
    #: ronin7447/2026-rebuilt.  Every name is config: the team may rename.
    topic_pose: str = "DriveState/Pose"
    #: ChassisSpeeds struct, ROBOT-relative (K7).
    topic_speeds: str = "DriveState/Speeds"
    #: CTRE's clock (Utils.getCurrentTimeSeconds); reported as a diagnostic
    #: only, never used to stamp samples (K4).
    require_pose_publication: bool = False
    topic_drive_timestamp: str = "DriveState/Timestamp"
    #: The OLD four-topic reader (``Odometry/robot_x|robot_y|robot_theta|
    #: timestamp``), kept for the practice rover's receiver project and the
    #: original profiles.  Off for the team's robot.
    legacy_odometry_topics: bool = False
    #: K5: subscription options for the pose and speeds topics.  The
    #: robot publishes at 250 Hz (CTRE odometry thread); NT's default
    #: (0.1 s, latest value only) would deliver 10 Hz and drop the rest.
    #: 64 slots hold 0.25 s of 250 Hz samples between drains.
    subscribe_periodic_s: float = 0.01
    subscribe_send_all: bool = True
    subscribe_poll_storage: int = 64
    #: K7: a pose and the speeds published with it (same telemeterize call)
    #: are microseconds apart; pair them within this tolerance.
    speeds_pair_tolerance_s: float = 0.002
    #: While the speeds stream is live, hold a pose at most this long for
    #: its speeds.  Adds at most this much latency; 0 disables waiting.
    speeds_pair_window_s: float = 0.01
    #: No speeds value for this long == no speeds stream (poses not held).
    speeds_stream_timeout_s: float = 0.5

    # -- How perception reaches NetworkTables --------------------------------
    #: "auto": import ntcore directly when it is available (a laptop on
    #: Python 3.11+), otherwise use the bridge.  "direct": ntcore in this
    #: process only.  "bridge": always the localhost bridge (the Jetson:
    #: pyntcore has no Python 3.10 wheel).  See docs/IPC.md.
    backend: str = "auto"
    #: Localhost UDP ports: the bridge listens on ``bridge_port`` and sends
    #: to perception on ``bridge_perception_port``.
    bridge_host: str = "127.0.0.1"
    bridge_port: int = 5820
    bridge_perception_port: int = 5821
    #: No bridge heartbeat for this long == NetworkTables disconnected
    #: (pose invalid, no goal).  A software threshold, not a measured one.
    bridge_timeout_s: float = 0.5
    #: Perception -> bridge heartbeat period.
    bridge_heartbeat_period_s: float = 0.05
    #: Bridge loop period: how often it drains NT queues and forwards them.
    bridge_loop_period_s: float = 0.005
    #: Re-measure the ntcore <-> monotonic offset this often (bridge and
    #: direct path) and alarm when it drifts by more than this many us.
    clock_offset_period_s: float = 5.0
    clock_drift_alarm_us: float = 1000.0

    #: SIMULATION ONLY.  Read simulator ground truth (Sim/TruePose, Sim/Fuel,
    #: Sim/Robots) for the frame-free sim camera.  Off by default: a robot
    #: config never subscribes to simulator topics.  Turned on by the app
    #: when a camera has backend "sim", and by ``nt_bridge --sim-truth``.
    read_sim_truth: bool = False
    sim_true_pose_topic: str = "Sim/TruePose"
    sim_fuel_topic: str = "Sim/Fuel"
    sim_robots_topic: str = "Sim/Robots"
    #: How often the bridge forwards ground truth (the robot sim runs at 50 Hz).
    sim_truth_period_s: float = 0.02

@dataclass
class LoggingConfig:
    directory: str = "logs"
    filename: str = "perception.log"
    level: str = "INFO"
    console_level: str = "INFO"
    max_bytes: int = 5 * 1024 * 1024
    backup_count: int = 5
    #: Minimum seconds between repeats of an identical rate-limited message.
    rate_limit_s: float = 5.0
    #: Period of the one-line periodic status summary.
    status_period_s: float = 5.0
    # -- Decision log (replayable) ------------------------------------------
    #: Write one versioned decision snapshot per cycle to a JSONL file, on a
    #: background thread.  The control loop never blocks on it: when the
    #: bounded queue is full the snapshot is DROPPED and counted.
    decision_log_enabled: bool = True
    decision_log_dir: str = "logs/decisions"
    decision_queue_size: int = 256
    #: Bounded log: a new file is started after this many records, and at
    #: most ``decision_log_max_files`` files are kept.
    decision_log_max_records: int = 36000
    decision_log_max_files: int = 10
    #: Publish the decision snapshot / viz keys every Nth cycle (0 == off).
    viz_publish_every_n: int = 3
    #: Per-observation diagnostic records in each decision snapshot (box,
    #: exposure time, pose used for projection, residual to the prior
    #: track).  At most this many per cycle; 0 disables them.
    observation_records_max: int = 32


@dataclass
class FieldConfig:
    """Season / practice-field data.  Reusable code never hard-codes it."""

    #: Static obstacles, named poses and the provenance of both.  Separate
    #: from the AprilTag layout (localization.apriltag.field_layout_path).
    field_geometry_path: str = "data/fields/rebuilt_2026_competition.json"


@dataclass
class MechanismConfig:
    """Real mechanism actuation.  OFF until real sensors and bindings exist."""

    #: Master switch.  validate_config FAILS if this is True while either of
    #: the two below is missing.
    enabled: bool = False
    # MUST INPUT (to actuate): the NT key or sensor that reports possession.
    possession_sensor: Optional[str] = None
    # MUST INPUT (to actuate): intent -> gamepad button, e.g. {"intake": "right_bumper"}.
    button_bindings: Dict[str, str] = field(default_factory=dict)


@dataclass
class JetsonOutputConfig:
    """K10/K11: what the Jetson publishes for the team's robot code (Option A).

    The team's Autopilot (``commands/autopilot/Autopilot.java``) pathfinds
    to ``Jetson/Goal`` while a driver holds the Jetson-drive button.  The
    Jetson never drives; its goal is a suggestion the robot code may ignore.
    Topic names are config values (``Jetson/*``; never a root ``Vision``
    table, which the team does not use).
    """

    enabled: bool = True
    topic_goal: str = "Jetson/Goal"            # struct:Pose2d, blue-origin field frame
    topic_speed_limit: str = "Jetson/SpeedLimit"
    #: Phase 1 execution experiment: also publish the follower's bounded
    #: holonomic intent (field vx, vy, omega + reference pose + limits) on
    #: one double array stamped with the heartbeat.  Off by default; the
    #: simulation turns it on with FRC_SIM_EXECUTION=motion.  Java validates
    #: it locally and keeps final authority (see docs/RECEIVER_CONTRACT.md).
    motion_reference: bool = False
    topic_motion: str = "Jetson/MotionReference"
    #: How long Java may follow one reference without a newer one (s).
    #: Must be <= the robot code's 0.2 s heartbeat expiry.
    motion_horizon_s: float = 0.15
    #: An escape / reposition move made without a route is published as a
    #: goal this far ahead along the commanded direction: speed times
    #: ``reposition_lead_s``, at least ``reposition_min_lead_m`` (m).  The
    #: motion reference carries the actual velocity; Java's veto still checks it.
    reposition_lead_s: float = 0.4
    reposition_min_lead_m: float = 0.5
    topic_goal_valid: str = "Jetson/GoalValid"  # boolean
    topic_goal_reason: str = "Jetson/GoalReason"  # string
    topic_heartbeat: str = "Jetson/Heartbeat"  # integer, +1 every perception cycle
    topic_robots: str = "Jetson/Robots"        # double[] [x0, y0, r0, x1, y1, r1, ...]
    #: Phase 2E: versioned per-robot rows with id, velocity, age and
    #: prediction uncertainty (layout in goal_output.py and
    #: docs/COLLISION_INTERFACE.md), stamped with the heartbeat like every
    #: other output.  Jetson/Robots stays published unchanged for older readers.
    publish_robot_tracks: bool = True
    topic_robot_tracks: str = "Jetson/RobotTracks"
    #: K11: Autopilot switches to a precise short-range align within 0.75 m
    #: and stops within 5 cm, so a fuel goal is placed this far PAST the
    #: pocket along the approach: the intake keeps moving through the fuel.
    drive_through_m: float = 0.5
    #: K11: re-publish only when the goal moves more than this (or turns
    #: invalid), so PathPlanner is not re-planning every cycle.
    goal_update_threshold_m: float = 0.5
    goal_update_heading_deg: float = 10.0
    #: Step used to pull a goal back toward the pocket out of a blocked cell.
    blocked_pullback_step_m: float = 0.05
    #: FUEL inside a navgrid-blocked cell (against a HUB or wall) is still
    #: collectible if free floor lies within this distance of it: the front
    #: intake reaches past the robot centre.  Half the 0.86 m robot length
    #: (team settings.json); the intake's real reach is MUST INPUT.
    blocked_target_reach_m: float = 0.43
    #: Radius published per robot when the track has none of its own.
    default_robot_radius_m: float = 0.55
    #: Searching in place: Option A can only send a pose, so a stationary
    #: search is a goal AT the robot with the heading stepped this far, held
    #: until the robot is within search_turn_reached_deg of it.
    turn_anchor_m: float = 0.0
    search_turn_step_deg: float = 60.0
    search_turn_reached_deg: float = 10.0


@dataclass
class SimCameraConfig:
    """Error model of the frame-free simulated camera (camera.backend="sim").

    Every value here is a SIMULATION ASSUMPTION, not a measurement of the
    B0385 or of the detector; scripts/compare_sim_to_real.py exists to
    replace them with numbers measured on the robot.  Nothing here is used
    when no camera has backend "sim".
    """

    seed: int = 0
    fps: float = 30.0  # sim assumption: B0385 mode not chosen yet
    #: Capture -> delivery delay (exposure, USB, decode).  Frames are
    #: stamped with the capture time and released this much later.
    latency_mean_s: float = 0.035  # sim assumption
    latency_jitter_s: float = 0.005  # sim assumption (std dev)
    frame_drop_prob: float = 0.0
    #: Detection probability falls linearly from near to far range, and is
    #: zero beyond max_range_m.
    detect_prob_near: float = 0.95  # sim assumption
    detect_prob_far: float = 0.50  # sim assumption
    near_range_m: float = 1.0
    far_range_m: float = 6.0
    max_range_m: float = 8.0
    #: Gaussian noise on each box edge, pixels.
    box_noise_px: float = 2.0  # sim assumption
    #: Expected number of spurious fuel boxes per frame (Poisson).
    false_positives_per_frame: float = 0.02  # sim assumption
    min_box_px: float = 4.0
    #: A box is not detected when less than this fraction of it lies in the
    #: image, or when more than occlusion_hide_fraction of it is covered by
    #: nearer robots.
    min_visible_fraction: float = 0.3
    occlusion_hide_fraction: float = 0.5
    #: Other robots' geometry for drawing boxes (sim assumptions; the
    #: physics side uses 0.86 m square bumpers).
    robot_bumper_size_m: float = 0.86
    bumper_bottom_m: float = 0.04
    bumper_top_m: float = 0.17
    robot_body_height_m: float = 0.75
    fuel_radius_m: float = 0.075


@dataclass
class PredictionConfig:
    """Short-horizon motion prediction of other robots (frc_perception/prediction.py).

    Every default is a SIMULATION assumption until measured on real footage
    (scripts/sim/tracking_bench.py prints the calibration).
    """

    #: "cv" constant velocity, or "ctrv" constant speed and turn rate.
    model: str = "cv"
    #: 1-sigma centre error of a fresh robot track, metres.
    position_sigma_m: float = 0.12
    #: Floor on the 1-sigma velocity error, m/s (the tracker's own sigma is
    #: used when larger).
    velocity_sigma_floor_mps: float = 0.20
    #: Unmodelled acceleration covered by the radius, m/s^2: braking,
    #: speeding up and turning that the model does not predict.  Larger
    #: covers more maneuvers and blocks more space.
    accel_mps2: float = 1.0
    #: Radius = k * sqrt(sigma_p^2 + (sigma_v t)^2) + accel/2 t^2.
    sigma_k: float = 1.5
    #: Turn rates beyond this are clamped, rad/s.
    max_turn_rate_rps: float = 2.5
    #: Predictions are not extended past this horizon, seconds.
    max_horizon_s: float = 2.0


@dataclass
class VisibilityConfig:
    """Phase 2C: unseen space is not empty (frc_perception/visibility.py)."""

    enabled: bool = True
    #: 0.1 m: a 0.2 m grid cannot tell "beside us" from "in our path" and
    #: capped forward travel forever (tests/test_visibility.py).  Desktop cost
    #: ~2.4 ms per cap query, ~0.7 ms per update (unverified on the Jetson).
    cell_m: float = 0.1
    #: A cell counts as clear evidence for this long after it was observed.
    #: What this limit protects against is a STATIONARY robot in space we have
    #: never looked at (the Phase 1 parked-blocker contact): a cell we saw empty
    #: a few seconds ago cannot hold a robot that has not moved.  A robot that
    #: MOVES into a blind region after we looked is NOT covered here; it is the
    #: tracker's and the Java veto's job (documented limitation).  Short
    #: windows (0.6-2 s) made the cap self-sustaining: creeping at the minimum
    #: speed let the evidence beside us expire before it could be renewed.
    #: UNVERIFIED default.
    fresh_s: float = 10.0
    #: Height of the lowest part of a robot that the detector reliably sees
    #: (its body, not just the bumper), metres.  Sets each camera's nearest
    #: visible range for robots.  None == the floor (most conservative: the
    #: whole band in front of the lens the floor is not visible counts as
    #: unseen).  UNVERIFIED on the real detector: measure whether a robot
    #: filling the frame is still detected.
    obstacle_height_m: Optional[float] = None
    #: Braking deceleration used for the cap.  Matches the Java veto's 2 m/s^2
    #: until the drivetrain is calibrated (NEXT_PHASES_NOTES acceleration
    #: characterization; never raised on simulator evidence alone).
    brake_mps2: float = 2.0
    #: Perception-to-execution latency covered at constant speed, s.
    #: Unverified default: one 20 Hz detection frame + one 20 ms robot loop
    #: + capture/transport (measured ~20 ms publish->request in Phase 1).
    latency_s: float = 0.12
    #: Clearance kept beyond the stopping distance (localisation + footprint
    #: rounding), metres.
    margin_m: float = 0.15
    #: Look this far at most; beyond it every speed we can reach can stop.
    horizon_m: float = 4.0
    #: Never cap below this (creeping into the unknown still lets the
    #: cameras see it; 0 would deadlock a robot with no camera that way).
    min_cap_mps: float = 0.35
    #: Active perception (Phase 3 arm): while this cap is slowing a
    #: translation whose direction no enabled camera covers, turn the
    #: nearest camera toward the travel direction (holonomic: translate and
    #: rotate together), so the evidence that limits speed gets renewed.
    #: Not applied when a robot is within turning reach.  Off until
    #: paired and held-out evaluation.
    look_toward_travel: bool = False
    #: Proportional heading gain (1/s) and maximum rate for that turn.
    look_gain_per_s: float = 3.0
    look_omega_max_radps: float = 3.0
    #: Travel this far inside the camera's half field of view counts as covered.
    look_fov_margin_deg: float = 5.0
    #: Extra half-width added to our own half width for the swept corridor.
    #: 0: a robot that could only hide exactly beside us must not cap forward
    #: travel forever (the region beside us moves with us and is never seen).
    corridor_margin_m: float = 0.0


@dataclass
class AppConfig:
    """The whole configuration.  Build it with :func:`load_config`."""

    #: Coprocessor this configuration targets. Used by run.py --check to
    #: decide which platform preflight to run.
    #: Where a confirmed value came from, by dotted config field (K9).
    #: run.py --check reports every entry as PASS with its source.
    jetson_outputs: JetsonOutputConfig = field(default_factory=JetsonOutputConfig)
    value_sources: Dict[str, str] = field(default_factory=dict)
    platform: str = "jetson_orin_nano_super"

    #: Main loop target rate. The loop never runs faster than this.
    loop_hz: float = 30.0
    #: A frame older than this is refused before it reaches the GPU: a
    #: frozen camera must never feed the detector the same image forever.
    frame_freshness_s: float = 0.25
    #: End-to-end age (capture -> now) above which a finished inference
    #: result is DISCARDED instead of entering the world model. A correct
    #: answer about where objects were 400 ms ago is a wrong answer about
    #: where they are.
    max_detection_result_age_s: float = 0.40
    #: How many cameras the scheduler may run inference on per loop cycle.
    #: With one GPU and two cameras, 2 means "both, newest frame each";
    #: drop to 1 to halve GPU load at the cost of per-camera rate. The
    #: scheduler is round-robin, so 1 still alternates fairly.
    max_inferences_per_cycle: int = 2
    #: Consecutive failures of one pipeline stage before it is reported as
    #: a hard error rather than a rate-limited warning.
    stage_failure_alarm_count: int = 10

    cameras: List[CameraConfig] = field(default_factory=list)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    ranging: RangingConfig = field(default_factory=RangingConfig)
    localization: LocalizationConfig = field(default_factory=LocalizationConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    navigation: NavigationConfig = field(default_factory=NavigationConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    networktables: NetworkTablesConfig = field(default_factory=NetworkTablesConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    field_data: FieldConfig = field(default_factory=FieldConfig)
    mechanism: MechanismConfig = field(default_factory=MechanismConfig)
    sim_camera: SimCameraConfig = field(default_factory=SimCameraConfig)
    visibility: VisibilityConfig = field(default_factory=VisibilityConfig)
    prediction: PredictionConfig = field(default_factory=PredictionConfig)
    #: Which profile built this config (reported in logs and snapshots).
    profile: str = "custom"

    def camera(self, name: str) -> CameraConfig:
        for cam in self.cameras:
            if cam.name == name:
                return cam
        raise KeyError(f"no camera named {name!r}")

    @property
    def enabled_cameras(self) -> List[CameraConfig]:
        return [c for c in self.cameras if c.enabled]


# ---------------------------------------------------------------------------
# The actual configuration used at runtime
# ---------------------------------------------------------------------------


#: Profiles shipped with this repository.  The default is the original
#: two-colour-camera FRC configuration, unchanged, so existing deployments
#: keep working.  Select another with ``--profile`` (run.py and the
#: scripts) or the ``FRC_PROFILE`` environment variable.
PROFILES: Tuple[str, ...] = ("frc_7447", "frc_dual_color", "frc_single_color", "rover_mono")
#: Team 7447's robot (Round 2).  The original two-camera FRC configuration
#: stays available unchanged as ``frc_dual_color``.
DEFAULT_PROFILE = "frc_7447"


def split_sim_cameras(front: CameraConfig, angle_deg: float):
    """Synthetic layout study with overlapping forward views and unchanged optics."""
    from dataclasses import replace
    if not 0 < angle_deg < front.horizontal_fov_deg / 2:
        raise ValueError("split angle must preserve forward overlap")
    yaw = front.yaw_deg or 0.
    return [replace(front, yaw_deg=yaw + angle_deg, backend="sim"),
            replace(front, name=front.name + "_right", device_index=front.device_index + 1,
                    yaw_deg=yaw - angle_deg, backend="sim")]


def mirrored_rear_camera(front: CameraConfig, hfov_deg: Optional[float] = None,
                         name: str = "rear") -> CameraConfig:
    """PLACEHOLDER rear camera: ``front``'s mount mirrored through the robot
    centre and turned 180 deg.  For simulation and layout studies only; a real
    rear camera's mount is MUST INPUT like any other."""
    from dataclasses import replace

    return replace(front, name=name, device_index=front.device_index + 1,
                   mount_x_m=-front.mount_x_m, mount_y_m=-front.mount_y_m,
                   yaw_deg=((front.yaw_deg or 0.0) + 180.0),
                   horizontal_fov_deg=front.horizontal_fov_deg if hfov_deg is None else hfov_deg)


def load_config(profile: Optional[str] = None) -> AppConfig:
    """Assemble the running configuration.

    This is the ONE place camera lists and per-robot values are defined.
    Everything else receives config objects as arguments so it can be
    tested with a purpose-built configuration.
    """
    import os

    name = profile or os.environ.get("FRC_PROFILE") or DEFAULT_PROFILE
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; choose one of {PROFILES}")
    builder = {
        "frc_7447": _profile_frc_7447,
        "frc_dual_color": _profile_frc_dual_color,
        "frc_single_color": _profile_frc_single_color,
        "rover_mono": _profile_rover_mono,
    }[name]
    cfg = builder()
    cfg.profile = name
    return cfg


def _frc_camera(name: str, device_index: int) -> CameraConfig:
    return CameraConfig(
        name=name,
        # MUST INPUT: the persistent path for this camera. Find it with
        #   ls -l /dev/v4l/by-id/
        # and confirm with
        #   v4l2-ctl -d <path> --list-formats-ext
        # Leaving this empty falls back to device_index, which is not
        # safe across reboots.
        device_path="",
        device_index=device_index,
        # MUST INPUT: every mount value below must be measured on the real
        # robot. Distances are left at zero and angles at None ("not
        # measured") on purpose: an unmeasured camera produces obviously
        # wrong numbers during bring-up instead of plausible-but-wrong ones.
        mount_x_m=0.0,
        mount_y_m=0.0,
        mount_z_m=0.0,
        pitch_deg=None,
        yaw_deg=None,
        roll_deg=None,
    )


def _profile_frc_dual_color() -> AppConfig:
    """The original configuration: two colour OV9782s, holonomic drive."""
    return AppConfig(
        networktables=NetworkTablesConfig(
            team_number=0,  # MUST INPUT: your FRC team number
            # The original contract: the roboRIO publishes Odometry/*.
            legacy_odometry_topics=True,
        ),
        cameras=[
            _frc_camera("cam0", 0),
            # each USB camera often claims two /dev/video nodes, hence 2
            _frc_camera("cam1", 2),
        ],
    )


def _profile_frc_7447() -> AppConfig:
    """Team 7447's competition robot (ronin7447/2026-rebuilt).

    * Pose: the team's own fused pose (CTRE Kalman estimator with their
      PhotonVision cameras), read from DriveState/Pose -- external mode.
    * Cameras: the two Arducam B0332 mono cameras ARE the team's
      PhotonVision cameras APRILTAG_LEFT / APRILTAG_RIGHT.  PhotonVision
      owns them; this profile does not list them, so the Jetson never opens
      them.  The Jetson owns ONE new front-facing colour camera for objects.
    * Drivetrain: CTRE Phoenix 6 swerve (holonomic).
    """
    cfg = AppConfig(
        platform="jetson_orin_nano_super",
        networktables=NetworkTablesConfig(team_number=0),
        cameras=[
            CameraConfig(
                name="cam0",
                model="Arducam B0385 (OV9782 colour, global shutter)",
                device_path="",  # MUST INPUT: /dev/v4l/by-id/... of the colour camera
                color_mode="color",
                # MUST INPUT: confirm a mode the camera lists with
                #   v4l2-ctl -d <path> --list-formats-ext
                width=1280, height=800, fps=60, fourcc="MJPG",
                horizontal_fov_deg=70.0,  # MUST INPUT: lens not chosen yet (~70 deg)
                # MUST INPUT: PLACEHOLDER mount (Round 2 answer 2): the
                # B0385 is not bought yet. At the robot XY origin,
                # lens 0.50 m above the carpet, tilted 15 deg down.  Used
                # by the simulation; --check reports it until measured.
                mount_placeholder=True,
                mount_x_m=0.0, mount_y_m=0.0, mount_z_m=0.50,
                pitch_deg=15.0, yaw_deg=0.0, roll_deg=0.0,
                use_for_objects=True,
                use_for_apriltags=False,
            ),
        ],
    )
    cfg.localization.mode = "external"
    cfg.navigation.drive_profile = "holonomic"  # CTRE Phoenix 6 swerve (TunerConstants.java)

    # K9: values confirmed from the team's code (ronin7447/2026-rebuilt @ c2ba38a).
    team = "ronin7447/2026-rebuilt"
    cfg.networktables.require_pose_publication = True
    cfg.networktables.team_number = 7447
    cfg.localization.apriltag.field_variant = "welded"
    # Bumpered 0.84 m wide x 0.86 m long; the planner's footprint is a
    # circle of half the diagonal.
    cfg.navigation.own_robot_radius_m = 0.5 * math.hypot(0.84, 0.86)
    cfg.navigation.own_half_length_m, cfg.navigation.own_half_width_m = 0.43, 0.42
    cfg.navigation.robot_top_speed_mps = 4.94
    # Teleop full stick: MAX_SPEED = 1.0 * kSpeedAt12Volts, MAX_ANGULAR_RATE = 1 rot/s.
    cfg.controller.full_scale_speed_mps = 4.94
    cfg.controller.full_scale_omega_radps = 2.0 * math.pi
    # K12: the virtual controller stays DISABLED and is not compatible with
    # the team's teleop (it reads only the physical Xbox controller on port
    # 0); Option A (Jetson/Goal -> Autopilot) replaces it.  If ever enabled,
    # it must match the team's FieldCentric request:
    cfg.controller.field_oriented_drive = True
    cfg.controller.operator_perspective = True
    cfg.controller.translation_deadband_mps = 0.15 * 4.94
    # Autopilot's pathfinding constraints: the speeds PathPlanner will drive
    # the Jetson's goals at.
    cfg.navigation.max_speed_mps = 3.5
    cfg.navigation.max_accel_mps2 = 4.5
    cfg.value_sources.update({
        "networktables.team_number": f"{team} (team 7447; Round 2 task)",
        "localization.apriltag.field_variant":
            f"{team} constants/Constants.java: AprilTagFields.k2026RebuiltWelded",
        "navigation.own_robot_radius_m":
            f"{team} deploy/pathplanner/settings.json: robotWidth 0.84, robotLength 0.86 (half diagonal)",
        "navigation.robot_top_speed_mps": f"{team} constants/TunerConstants.java: kSpeedAt12Volts 4.94 m/s",
        "controller.full_scale_speed_mps":
            f"{team} constants/Constants.java: Drivebase.MAX_SPEED = 1.0 * kSpeedAt12Volts",
        "controller.operator_perspective":
            f"{team} subsystems/CommandSwerveDrivetrain.java: setOperatorPerspectiveForward (red = Rotation2d.k180deg)",
        "controller.translation_deadband_mps":
            f"{team} constants/Constants.java: Drivebase.DRIVE_DEADBAND = MAX_SPEED * 0.15 = 0.741 m/s",
        "controller.full_scale_omega_radps":
            f"{team} constants/Constants.java: Drivebase.MAX_ANGULAR_RATE = 1 rot/s",
        "navigation.max_speed_mps":
            f"{team} commands/autopilot/Autopilot.java: DEFAULT_CONSTRAINTS 3.5 m/s",
        "navigation.max_accel_mps2":
            f"{team} commands/autopilot/Autopilot.java: DEFAULT_CONSTRAINTS 4.5 m/s^2",
    })
    # K8: the team's navgrid; sync it with
    #   python scripts/sync_navgrid.py --team-repo ../2026-rebuilt
    cfg.navigation.navgrid_path = "data/fields/navgrid_7447.json"
    return cfg


def _profile_frc_single_color() -> AppConfig:
    """One colour camera.  The second camera is declared but DISABLED, so
    it is ignored by preflight and the runtime, and camera_1_* diagnostics
    keep their index."""
    cfg = _profile_frc_dual_color()
    cfg.cameras[1].enabled = False
    return cfg


def _profile_rover_mono() -> AppConfig:
    """Practice rover: ONE black-and-white camera, differential drive,
    synthetic practice map.  Nothing here is a measurement."""
    cfg = AppConfig(
        platform="jetson_orin_nano_super",
        networktables=NetworkTablesConfig(
            team_number=0,  # MUST INPUT: team number, or server_override for a bench NT server
            # The rover's receiver project publishes the original Odometry/* topics.
            legacy_odometry_topics=True,
        ),
        cameras=[
            CameraConfig(
                name="cam0",
                device_path="",  # MUST INPUT: /dev/v4l/by-id/... of the rover camera
                color_mode="mono",
                # MUST INPUT: the camera SKU is unconfirmed. Run
                #   v4l2-ctl -d <path> --list-formats-ext
                # and set width/height/fps/fourcc to a mode it lists; then
                # python scripts/camera_preview.py --profile rover_mono --camera cam0
                # prints the NEGOTIATED format and whether frames are mono.
                width=1280, height=800, fps=60, fourcc="MJPG",
                mount_x_m=0.0, mount_y_m=0.0, mount_z_m=0.0,
                pitch_deg=None, yaw_deg=None, roll_deg=None,
            ),
        ],
    )
    cfg.navigation.drive_profile = "differential"  # MUST INPUT: confirm the rover cannot strafe
    cfg.navigation.max_speed_mps = 0.8  # MUST INPUT: rover's safe assisted speed
    cfg.navigation.max_omega_radps = 1.5  # MUST INPUT: rover's safe assisted turn rate
    cfg.navigation.own_robot_radius_m = 0.35  # MUST INPUT: half the rover's diagonal, measured
    cfg.controller.field_oriented_drive = False  # a differential rover takes robot-relative sticks
    cfg.field_data.field_geometry_path = "data/fields/practice_synthetic.json"
    # One narrow camera on a robot that cannot strafe: following a route
    # around an obstacle means turning AWAY from the fuel for seconds at a
    # time.  Stationary fuel is remembered longer.  TUNE on the real rover.
    cfg.world_model.expire_timeout_game_piece_s = 6.0
    cfg.navigation.target_memory_s = 6.0
    # The same for ROBOTS: turning to drive around a robot takes it out of a
    # 70-degree view; forgetting it after 1.5 s made the rover turn back into
    # it.  A robot seen-empty in view is still cleared after 0.5 s
    # (world_model.clear_in_view_after_s).  TUNE on the real rover.
    cfg.world_model.expire_timeout_robot_s = 6.0
    return cfg


# ---------------------------------------------------------------------------
# Validation (used by run.py --check and at startup)
# ---------------------------------------------------------------------------


@dataclass
class ConfigIssue:
    severity: str  # "FAIL" | "WARNING" | "MUST INPUT"
    where: str
    message: str


def validate_config(cfg: AppConfig) -> List[ConfigIssue]:
    """Structural and completeness checks that need no hardware.

    Returns a list of issues; an empty list means the configuration is
    internally consistent AND has no unfilled MUST INPUT values.
    """
    issues: List[ConfigIssue] = []

    def fail(where: str, msg: str) -> None:
        issues.append(ConfigIssue("FAIL", where, msg))

    def warn(where: str, msg: str) -> None:
        issues.append(ConfigIssue("WARNING", where, msg))

    def must(where: str, msg: str) -> None:
        issues.append(ConfigIssue("MUST INPUT", where, msg))

    # -- NetworkTables ------------------------------------------------------
    nt = cfg.networktables
    if nt.team_number <= 0 and not nt.server_override:
        must("networktables.team_number", "set your FRC team number (or server_override for bench testing)")
    if nt.team_number < 0 or nt.team_number > 99999:
        fail("networktables.team_number", "team number out of range")

    # -- Cameras ------------------------------------------------------------
    if not cfg.enabled_cameras:
        fail("cameras", "no cameras enabled")
    names = [c.name for c in cfg.cameras]
    if len(set(names)) != len(names):
        fail("cameras", f"duplicate camera names: {names}")
    sources = [c.source for c in cfg.enabled_cameras]
    if len(set(map(str, sources))) != len(sources):
        fail("cameras", f"two enabled cameras share a device: {sources}")

    object_backends = {c.backend == "sim" for c in cfg.enabled_cameras if c.use_for_objects}
    if len(object_backends) > 1:
        fail("cameras", "object cameras mix 'sim' and real backends; one detector serves them all")
    any_tags = any(c.use_for_apriltags for c in cfg.enabled_cameras)
    any_objects = any(c.use_for_objects for c in cfg.enabled_cameras)
    for cam in cfg.enabled_cameras:
        where = f"cameras[{cam.name}]"
        if cam.color_mode not in ("color", "mono"):
            fail(where + ".color_mode", f"must be 'color' or 'mono', got {cam.color_mode!r}")
        if cam.backend not in ("device", "sim", "rendered"):
            fail(where + ".backend", f"must be 'device', 'sim' or 'rendered', got {cam.backend!r}")
        if cam.backend == "sim" and cam.use_for_apriltags:
            fail(where + ".use_for_apriltags",
                 "a 'sim' camera produces object boxes only; it has no image for AprilTags")
        if cam.backend == "rendered":
            fail(where + ".backend", "'rendered' is not built yet (docs/SIM_FUTURE.md)")
        if cam.backend != "device":
            warn(where + ".backend",
                 f"{cam.backend!r} is a SIMULATED camera: only for use against a simulation, "
                 "never on the robot")
        elif not cam.uses_persistent_path:
            must(
                where + ".device_path",
                "set a persistent path from `ls -l /dev/v4l/by-id/` (or by-path); "
                "/dev/videoN numbers change across reboots and the two cameras "
                "will eventually swap",
            )
        if cam.width <= 0 or cam.height <= 0 or cam.fps <= 0:
            fail(where, "width/height/fps must be positive")
        if not cam.has_calibrated_intrinsics:
            must(where + ".fx/fy/cx/cy", "run scripts/calibrate_intrinsics.py at the capture resolution; uncalibrated cameras cannot solve AprilTag poses")
        else:
            fx, fy, cx, cy = cam.effective_intrinsics()
            if not (0 < cx < cam.width) or not (0 < cy < cam.height):
                fail(where, f"principal point ({cx:.1f},{cy:.1f}) outside the image")
            if fx <= 0 or fy <= 0:
                fail(where, "focal lengths must be positive")
            if abs(fx - fy) / max(fx, fy) > 0.15:
                warn(where, f"fx and fy differ by >15% ({fx:.1f} vs {fy:.1f}); re-check the calibration")
        if cam.mount_placeholder:
            must(where + ".mount", "placeholder mount values (simulation only); measure x/y/z and "
                 "pitch/yaw/roll on the robot, then set mount_placeholder = False")
        if cam.mount_z_m <= 0.0:
            must(where + ".mount_z_m", "measure the lens height above the floor; ground ranging is impossible without it")
        missing = [n for n in ("pitch_deg", "yaw_deg", "roll_deg") if getattr(cam, n) is None]
        if missing:
            must(where + "." + "/".join(missing), "not measured yet; enter the measured value (an explicit 0.0 is accepted as a measurement)")
        elif cam.pitch_deg == 0.0 and cam.use_for_objects:
            warn(where + ".pitch_deg", "measured as exactly 0: a level camera only sees the ground far away; confirm this is intended")
        if cam.calibration_width is not None and cam.has_calibrated_intrinsics:
            if cam.calibration_size != (cam.width, cam.height):
                fail(where, f"calibrated at {cam.calibration_size} but configured to capture "
                            f"{cam.width}x{cam.height}; recalibrate at the capture resolution")
        if cam.exposure_latency_s is None:
            warn(where + ".exposure_latency_s", "not measured; frames are stamped with their receive time and carry one frame period + max_receive_latency_s of timing uncertainty")
        if tuple(cam.distance_poly) == (1.0, 0.0):
            warn(where + ".distance_poly", "no empirical distance correction fitted yet (run scripts/calibrate_distance.py)")
        if not (0.0 <= cam.usable_bottom_min_frac < cam.usable_bottom_max_frac <= 1.0):
            fail(where, "usable image fractions must satisfy 0 <= min < max <= 1")

    # -- Platform / scheduling ---------------------------------------------
    if cfg.platform not in KNOWN_PLATFORMS:
        warn("platform", f"unrecognized platform {cfg.platform!r}; expected one of {sorted(KNOWN_PLATFORMS)}")
    if cfg.max_inferences_per_cycle < 1:
        fail("max_inferences_per_cycle", "must be at least 1")
    if cfg.max_detection_result_age_s <= 0:
        fail("max_detection_result_age_s", "must be positive")
    if cfg.max_detection_result_age_s < cfg.frame_freshness_s:
        warn(
            "max_detection_result_age_s",
            "is below frame_freshness_s, so a frame that passed the freshness "
            "check can never survive inference; results will always be dropped",
        )
    if not cfg.detector.require_cuda:
        warn(
            "detector.require_cuda",
            "is False, so the detector will run on the CPU if CUDA is missing. "
            "Correct for laptop development, WRONG for competition: CPU YOLO "
            "starves capture, AprilTags and the main loop.",
        )

    # -- Detector -----------------------------------------------------------
    det = cfg.detector
    if det.model_schema not in MODEL_SCHEMAS:
        fail("detector.model_schema", f"unknown schema {det.model_schema!r}; one of {sorted(MODEL_SCHEMAS)}")
    elif tuple(det.class_names) != MODEL_SCHEMAS[det.model_schema]:
        fail("detector.class_names", f"schema {det.model_schema!r} requires exactly {MODEL_SCHEMAS[det.model_schema]}, got {tuple(det.class_names)}")
    if det.model_input_channels not in (1, 3):
        fail("detector.model_input_channels", "must be 1 or 3")
    if not (0.0 < det.conf_threshold < 1.0):
        fail("detector.conf_threshold", "must be in (0,1)")
    if not (0.0 < det.iou_threshold < 1.0):
        fail("detector.iou_threshold", "must be in (0,1)")
    if det.imgsz % 32 != 0:
        warn("detector.imgsz", "YOLO prefers a multiple of 32")
    known_classes = set(LEGACY_CLASS_NAMES) | set(FUEL_ROBOT_CLASS_NAMES)
    for name in det.per_class_conf:
        if name not in known_classes:
            fail("detector.per_class_conf", f"unknown class {name!r}")
    if any_objects:
        if det.fuel_diameter_m is None or not (det.fuel_diameter_m > 0):
            fail("detector.fuel_diameter_m",
                 "must be the FUEL diameter (0.150 m, 2026 manual 5.10): the width cross-check is "
                 "mandatory for fuel (airborne / in-robot fuel otherwise ranges as if on the floor)")
        if det.bumper_width_m is None:
            must("detector.bumper_width_m", "measured bumper face width of a real robot (width cross-check disabled until set)")
        robot_classes = [c for c in det.class_names if c in ROBOT_CLASSES]
        if any(cfg.ranging.class_contact_height_m.get(c) is None for c in robot_classes):
            must("ranging.class_contact_height_m", "measure the bumper-bottom height; robot boxes are ranged at the floor until then, which OVER-estimates their distance")
        if robot_classes and cfg.ranging.robot_center_model == "box_fit" and cfg.ranging.robot_bumper_top_m is None:
            must("ranging.robot_bumper_top_m", "measure the top edge of labelled bumper boxes; box_fit uses the footprint estimate until then")
    if cfg.ranging.robot_center_model not in ("footprint", "box_fit", "near_face"):
        fail("ranging.robot_center_model", f"must be footprint, box_fit or near_face; got {cfg.ranging.robot_center_model!r}")

    # -- Localization -------------------------------------------------------
    loc = cfg.localization
    if loc.mode not in LOCALIZATION_MODES:
        fail("localization.mode", f"must be one of {LOCALIZATION_MODES}; got {loc.mode!r}")
    if loc.mode == "external":
        tag_cams = [c.name for c in cfg.enabled_cameras if c.use_for_apriltags]
        if tag_cams:
            warn("localization.mode",
                 f"external mode ignores Jetson AprilTag fixes, but camera(s) {', '.join(tag_cams)} "
                 "have use_for_apriltags=True: wasted CPU. The team's PhotonVision owns the tag "
                 "cameras; set use_for_apriltags=False")
    if loc.external_pose_timeout_s <= 0:
        fail("localization.external_pose_timeout_s", "must be positive")
    if loc.apriltag.tag_size_m is None:
        if any_tags:
            must("localization.apriltag.tag_size_m", "AprilTag edge length for FRC 2026, from the official game manual")
    elif loc.apriltag.tag_size_m <= 0:
        fail("localization.apriltag.tag_size_m", "must be positive")
    if not (0.0 <= loc.correction_alpha_translation <= 1.0):
        fail("localization.correction_alpha_translation", "must be in [0,1]")
    if not (0.0 <= loc.correction_alpha_heading <= 1.0):
        fail("localization.correction_alpha_heading", "must be in [0,1]")
    if loc.disagreement_reject_m <= loc.disagreement_warn_m:
        fail("localization.disagreement_reject_m", "reject threshold must exceed the warn threshold")
    if loc.disagreement_reject_rad <= loc.disagreement_warn_rad:
        fail("localization.disagreement_reject_rad", "reject threshold must exceed the warn threshold")
    if loc.odometry_stale_timeout_s <= 0:
        fail("localization.odometry_stale_timeout_s", "must be positive")
    if not loc.require_tag_initialization:
        warn("localization.require_tag_initialization", "pose can become valid without ever seeing a tag; the field origin is then whatever the RIO assumed")

    # -- World model --------------------------------------------------------
    wm = cfg.world_model
    if wm.merge_distance_game_piece_m > wm.gate_game_piece_m:
        warn("world_model", "cross-camera merge distance exceeds the track gate; duplicates may create separate tracks")
    if wm.velocity_min_samples < 2:
        fail("world_model.velocity_min_samples", "need at least 2 samples to fit a velocity")
    if wm.expire_timeout_game_piece_s <= wm.fresh_timeout_game_piece_s:
        fail("world_model", "expire timeout must exceed the fresh timeout")

    # -- Navigation ---------------------------------------------------------
    nav = cfg.navigation
    if nav.collection.enabled:
        passes = nav.collection
        if passes.coverage and (not passes.trajectory or not 2 <= passes.sequence_s <= 5
                or not 0 <= passes.alignment_lag_s <= .5 or type(passes.beam_width) is not int
                or not 1 <= passes.beam_width <= 5):
            fail("navigation.collection", "coverage requires bounded trajectory settings")
        if passes.adaptive and (not math.isfinite(passes.search_memory_s) or passes.search_memory_s <= 0
                or not passes.search_regions or any(len(xy) != 2 or not all(math.isfinite(v) for v in xy)
                                                   for xy in passes.search_regions)):
            fail("navigation.collection", "adaptive search requires finite field points and positive memory")
        if nav.mode != "planner" or nav.drive_profile != "holonomic":
            fail("navigation.collection", "requires a holonomic planner")
        if any(not math.isfinite(value) or value <= 0 for value in (
                passes.width, passes.length, passes.opening, passes.piece_radius,
                passes.cruise, passes.dense_speed, passes.wall_speed, passes.throughput,
                passes.budget_ms, passes.max_span, passes.max_age_s, passes.memory_s,
                passes.wall_backoff, passes.revisit_s, passes.density_cell_m, passes.density_decay_s, passes.horizon_s)):
            fail("navigation.collection", "dimensions, speeds, budgets and horizons must be positive")
        if not 0 <= passes.edge_reserve < passes.opening/2 or not 0 < passes.wall_angle < math.pi/2:
            fail("navigation.collection", "invalid intake reserve or wall approach angle")
        if (not 0 <= passes.discount <= 1 or not 0 <= passes.lane_angle < math.pi/2
                or not 0 <= passes.coast_m <= nav.max_target_distance_m
                or not 0 <= passes.extension < math.inf or passes.opening > passes.width):
            fail("navigation.collection", "invalid lookahead, pass angle or intake geometry")
        if (type(passes.max_tracks) is not int or type(passes.max_rays) is not int
                or not 1 <= passes.max_tracks <= 256 or not 1 <= passes.max_rays <= 32):
            fail("navigation.collection", "search limits outside bounded range")
        if passes.extension < 0 or math.hypot(passes.front, passes.width/2) > nav.own_robot_radius_m+1e-8:
            fail("navigation.collection", "rotational envelope must include the extended intake")
    if nav.max_speed_mps <= 0 or nav.max_omega_radps <= 0:
        fail("navigation", "speed caps must be positive")
    if nav.mode not in ("planner", "reactive"):
        fail("navigation.mode", "must be 'planner' or 'reactive'")
    elif nav.mode == "reactive":
        warn("navigation.mode", "legacy reactive navigation drives straight at a target even when its path is blocked; use 'planner'")
    if nav.drive_profile not in ("holonomic", "differential"):
        fail("navigation.drive_profile", "must be 'holonomic' or 'differential'")
    if nav.rotate_while_searching is not None:
        warn("navigation.rotate_while_searching", "deprecated: it only ever controlled rotation WHILE MOVING; set search_rotate_while_moving / search_rotate_when_stationary instead")
    if nav.search_moving_mode not in ("spin", "scan"):
        fail("navigation.search_moving_mode", "must be 'spin' or 'scan'")
    elif nav.search_moving_mode == "scan" and not 0.0 < nav.search_scan_amplitude_deg < 90.0:
        fail("navigation.search_scan_amplitude_deg", "must be in (0, 90) degrees")
    if nav.max_accel_mps2 <= 0 or nav.max_decel_mps2 <= 0:
        fail("navigation", "acceleration limits must be positive")
    if nav.grid_resolution_m <= 0 or nav.grid_resolution_m > 0.5:
        fail("navigation.grid_resolution_m", "must be in (0, 0.5] m")
    if nav.drive_profile == "differential" and cfg.controller.field_oriented_drive:
        warn("controller.field_oriented_drive", "a differential drive cannot execute field-oriented strafe commands; set False")
    if nav.search_point_field is None:
        must("navigation.search_point_field", "a staging point in official FRC 2026 field coordinates (None => spin-search in place, which is safe but passive)")
    if nav.opponent_radius_m <= 0 or nav.own_robot_radius_m <= 0:
        fail("navigation", "robot radii must be positive")

    # -- Controller ---------------------------------------------------------
    ctl = cfg.controller
    if ctl.enabled:
        warn("controller.enabled", "VIRTUAL CONTROLLER IS ENABLED -- the Jetson will publish live stick commands")
    if not (0.0 < ctl.output_limit <= 1.0):
        fail("controller.output_limit", "must be in (0,1]")
    if not (0.0 <= ctl.deadband < 1.0):
        fail("controller.deadband", "must be in [0,1)")
    if ctl.full_scale_speed_mps <= 0 or ctl.full_scale_omega_radps <= 0:
        fail("controller", "full-scale speeds must be positive")
    if ctl.slew_rate_per_s is not None and ctl.slew_rate_per_s <= 0:
        fail("controller.slew_rate_per_s", "must be positive or None")

    # -- Mechanisms ---------------------------------------------------------
    mech = cfg.mechanism
    if mech.enabled and (not mech.possession_sensor or not mech.button_bindings):
        fail("mechanism.enabled", "real actuation needs BOTH a possession sensor and button bindings; leave disabled")

    # -- App ----------------------------------------------------------------
    if cfg.loop_hz <= 0:
        fail("loop_hz", "must be positive")
    if cfg.frame_freshness_s <= 0:
        fail("frame_freshness_s", "must be positive")

    return issues


def config_summary(cfg: AppConfig) -> str:
    """One-screen human summary, printed at startup and by --check."""
    lines = [
        f"platform={cfg.platform} device={cfg.detector.device} "
        f"require_cuda={cfg.detector.require_cuda}",
        f"team={cfg.networktables.team_number or '(unset)'} "
        f"server={cfg.networktables.server_override or 'auto'} loop={cfg.loop_hz:g}Hz",
        f"model={cfg.detector.model_path} classes={tuple(cfg.detector.class_names)}",
        f"layout={cfg.localization.apriltag.field_layout_path} "
        f"tag_size={cfg.localization.apriltag.tag_size_m}",
        f"virtual_controller_enabled={cfg.controller.enabled}",
        f"profile={cfg.profile} schema={cfg.detector.model_schema} "
        f"nav={cfg.navigation.mode}/{cfg.navigation.drive_profile} "
        f"field_geometry={cfg.field_data.field_geometry_path}",
    ]
    for cam in cfg.cameras:
        if not cam.enabled:
            lines.append(f"  camera {cam.name}: DISABLED (ignored)")
            continue
        fx, fy, cx, cy = cam.effective_intrinsics()

        def angle(v):
            return "unmeasured" if v is None else f"{v:g}"

        lines.append(
            f"  camera {cam.name}: src={cam.source} {cam.width}x{cam.height}@{cam.fps} "
            f"calibrated={cam.has_calibrated_intrinsics} "
            f"fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f} "
            f"mount=({cam.mount_x_m:.3f},{cam.mount_y_m:.3f},{cam.mount_z_m:.3f}) "
            f"rpy=({angle(cam.roll_deg)},{angle(cam.pitch_deg)},{angle(cam.yaw_deg)})deg "
            f"mode={cam.color_mode} enabled={cam.enabled}"
        )
    return "\n".join(lines)


__all__ = [
    "AppConfig",
    "CLASS_ALLIANCE_HINT",
    "CLASS_ROBOT",
    "DEFAULT_PROFILE",
    "FUEL_ROBOT_CLASS_NAMES",
    "FieldConfig",
    "LEGACY_CLASS_NAMES",
    "MODEL_SCHEMAS",
    "MechanismConfig",
    "PROFILES",
    "SimCameraConfig",
    "ROBOT_CLASSES",
    "AprilTagConfig",
    "CameraConfig",
    "CLASS_BUMPER_BLUE",
    "CLASS_BUMPER_RED",
    "CLASS_FUEL",
    "CLASS_TO_KIND",
    "ConfigIssue",
    "ControllerConfig",
    "DetectorConfig",
    "EXPECTED_CLASS_NAMES",
    "KNOWN_PLATFORMS",
    "LocalizationConfig",
    "LoggingConfig",
    "NavigationConfig",
    "NetworkTablesConfig",
    "RangingConfig",
    "WorldModelConfig",
    "config_summary",
    "load_config",
    "validate_config",
]
