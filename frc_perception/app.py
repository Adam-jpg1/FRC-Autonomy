"""The application: wires the layers together and runs the main loop.

Layer order, top to bottom.  Each layer only depends on the ones above
it, and a failure in a lower layer never corrupts a higher one:

    cameras -> detection -> robot-relative geometry -> localization
    -> field transform -> world model -> navigation -> virtual controller
    -> NetworkTables -> (roboRIO safety gate)

RESILIENCE
----------
Every stage runs inside :meth:`PerceptionApp._stage`, which contains the
exception, counts consecutive failures, rate-limits the log, and escalates
to an ERROR once a stage has failed repeatedly.  One dead camera, one
AprilTag hiccup, or one bad inference does not stop the others -- but a
stage that keeps failing is never silently ignored.

TWO RULES THAT MATTER MORE THAN THE REST
----------------------------------------
* Detections are only transformed into field coordinates while the pose
  is VALID.  With a bad pose those transforms are fiction, so the world
  model is cleared instead of being poisoned with phantom objects.
* Frames reach the GPU only through
  :class:`~frc_perception.inference_scheduler.InferenceScheduler`, which
  takes each camera's NEWEST frame, refuses stale ones, and discards a
  result that finished too late to describe the present.  A frozen camera
  yields nothing rather than feeding a stale image to YOLO.
* A detector failure produces NO detections -- never fabricated ones and
  never a frozen last result.  Tracks then age out on their own and
  navigation degrades safely.
"""

from __future__ import annotations

import logging
import json
import math
import os
import signal
import time
from collections import OrderedDict, deque
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .alliance import alliance_from_is_red, normalize_class, role_for_class, role_for_hint
from .apriltag_locator import AprilTagLocalizer, to_grayscale
from .camera import CameraManager, build_camera_manager
from .config import AppConfig, CLASS_FUEL
from .decision_trace import (
    SCHEMA as DECISION_SCHEMA, DecisionRecorder, LatestOnlyPublisher, make_header, new_run_id,
    viz_payload,
)
from .detector import YoloDetector
from .field_geometry import bounds_only, try_load_field_geometry
from .field_map import try_load_field_map
from .inference_scheduler import InferenceScheduler
from .geometry import robot_to_field
from .localization import PoseEstimator
from .logging_setup import RateLimiter, StateLogger
from .navigation import FieldBounds, Navigator, filter_usable_tracks
from .nt_io import (
    STATUS_TABLE, VIZ_TABLE, NTBackend, NetworkTablesIO, build_perception_payload, make_nt_backend,
)
from .planning_navigator import build_navigator
from .types import (
    Alliance,
    DesiredMotion,
    Detection,
    FieldObservation,
    InferenceResult,
    LoopStats,
    ObjectRole,
    Pose2d,
    RangeRejection,
    RobotObservation,
    TagObservation,
)
from .virtual_controller import VirtualController
from .world_model import WorldModel

logger = logging.getLogger(__name__)


class PerceptionApp:
    """Owns every subsystem and drives one perception cycle at a time."""

    def __init__(
        self,
        cfg: AppConfig,
        nt: Optional[NTBackend] = None,
        replay_paths: Optional[Dict[str, str]] = None,
    ) -> None:
        self.cfg = cfg
        self.stats = LoopStats()
        self._running = False
        self._stop_requested = False

        self._rate_limiter = RateLimiter(cfg.logging.rate_limit_s)
        self._states = StateLogger(logger)
        self._stage_failures: Dict[str, int] = {}

        # -- layers ---------------------------------------------------------
        # camera.backend == "sim": frames and boxes come from simulator ground
        # truth, which only sim_camera.py reads.  The feed is looked up lazily
        # because the NT backend is built further down.
        simulated = [c for c in cfg.enabled_cameras if c.backend == "sim"]
        if simulated:
            cfg.networktables.read_sim_truth = True
            logger.warning("SIMULATED camera(s) %s: detections are computed from simulator "
                           "ground truth, not images", [c.name for c in simulated])
        self.cameras: CameraManager = build_camera_manager(
            cfg.cameras, cfg.frame_freshness_s, replay_paths,
            sim_feed=lambda: self.nt.read_sim_truth(), sim_cfg=cfg.sim_camera,
        )
        if any(c.use_for_objects for c in simulated):
            from .sim_camera import SimDetector

            self.detector = SimDetector(cfg.detector.class_names, cfg.sim_camera)
        else:
            self.detector = YoloDetector(cfg.detector)
        self.scheduler = InferenceScheduler(self.cameras, self.detector, cfg)

        self.field_map, field_map_error = try_load_field_map(
            cfg.localization.apriltag.field_layout_path
        )
        if self.field_map is None:
            logger.error(
                "field layout unavailable (%s); AprilTag localization is DISABLED",
                field_map_error,
            )

        self.apriltags = AprilTagLocalizer(cfg.localization.apriltag, self.field_map)
        self.apriltags.consensus_m = cfg.localization.tag_consensus_m
        self.apriltags.consensus_rad = cfg.localization.tag_consensus_rad
        self.estimator = PoseEstimator(cfg.localization, self.field_map)
        self.world = WorldModel(cfg.world_model, self.field_map)

        # Static field geometry is DATA (data/fields/*.json), separate from
        # the AprilTag layout.  Without it the planner falls back to the
        # tag layout's field rectangle (walls only) and says so.
        self.geometry, geometry_error = try_load_field_geometry(cfg.field_data.field_geometry_path)
        if self.geometry is None:
            if self.field_map is not None:
                self.geometry = bounds_only(
                    self.field_map.length_m, self.field_map.width_m, "tag-layout-bounds-only")
                logger.error("field geometry unavailable (%s); planning with the tag layout's "
                             "field RECTANGLE ONLY -- no static structures are avoided", geometry_error)
            else:
                logger.error("field geometry unavailable (%s) and no tag layout; the planner "
                             "cannot run and navigation will STOP", geometry_error)
        else:
            logger.info("field geometry: %s", self.geometry.label)
        self._attach_navgrid(cfg.navigation.navgrid_path)
        self.navigator = build_navigator(
            cfg.navigation, self.geometry, FieldBounds.from_field_map(self.field_map))
        if hasattr(self.navigator, "set_cameras"):
            # The navigator's viewpoint search needs to know what the cameras
            # can see (mount, yaw, FOV) and how long a lost robot is kept.
            self.navigator.set_cameras(
                [(c.mount_x_m, c.mount_y_m, math.radians(c.yaw_deg), math.radians(c.horizontal_fov_deg))
                 for c in cfg.cameras if c.enabled and getattr(c, "use_for_objects", True)
                 and c.yaw_deg is not None],
                cfg.world_model.expire_timeout_robot_s, cfg.world_model.clear_in_view_after_s)
        self.visibility = None
        if self.geometry is not None and cfg.visibility.enabled:
            from .visibility import VisibilityMap
            self.visibility = VisibilityMap(self.geometry.length_m, self.geometry.width_m, cfg.visibility)
        #: Last visibility speed cap applied (for decision snapshots).
        self.last_visibility: Optional[Dict[str, Any]] = None
        self.controller = VirtualController(cfg.controller)
        self.nt: NTBackend = nt if nt is not None else make_nt_backend(cfg.networktables)
        self.detector.mono_cameras = {cam.name for cam in cfg.cameras if cam.is_mono}

        # -- decision trace (off the critical path) --------------------------
        self.run_id = new_run_id()
        self.header = make_header(self.run_id, cfg, self.geometry, self.field_map)
        self.recorder: Optional[DecisionRecorder] = None
        self.viz: Optional[LatestOnlyPublisher] = None
        self.last_snapshot: Dict[str, Any] = {}
        self.frame_corrections_applied = 0
        #: Per-observation diagnostics of the latest world update.
        self.observation_records: List[Dict[str, Any]] = []
        #: SIMULATION, EVALUATION ONLY: (camera, seq) -> true render pose.
        self._sim_render_poses: "OrderedDict[Tuple[str, int], Tuple[float, float, float]]" = OrderedDict()
        self.trail: deque = deque(maxlen=400)
        #: The last pose the estimator called VALID: (x, y, theta, t, source).
        #: An invalid cycle's record shows THIS (with its age), never a
        #: placeholder coordinate.
        self._last_trusted: Optional[Tuple[float, float, float, float, str]] = None
        self._pose_epoch = 0
        self.pose_resets: List[Dict[str, Any]] = []
        #: heartbeat -> published axes, so receiver feedback can be checked
        #: against what was actually sent for the heartbeat it echoes.
        self._published_by_heartbeat: "OrderedDict[int, Tuple[float, float, float]]" = OrderedDict()
        self._ack: Dict[str, Any] = {"status": "none"}
        #: Two most recent distinct odometry samples (for measured motion).
        self._odom_samples: deque = deque(maxlen=2)
        self._authorization: Dict[str, Any] = {}
        #: K10/K11: goal output for the team's Autopilot.
        self._goal_builder = None
        self._sent_goals = {}
        self.goal_output = None

        self.projection_drops: Dict[str, int] = {}
        #: Range rejections by reason (round-1 H7 adds inside_robot_box).
        self.range_rejections: Dict[str, int] = {}
        #: Robots bounded by the image's bottom row because their lower edge
        #: was below the frame (close-range fallback, partial extent).
        self.range_frame_bottom = 0
        self.repeated_tag_frames = 0
        self._last_tag_frame: Dict[str, Any] = {}
        self._last_frames: Dict[str, Any] = {}
        self._viewed_cameras: set = set()
        #: Robot tracks deleted because their position was in view but empty.
        self.cleared_seen_empty = 0
        self.last_feedback: Optional[Dict[str, Any]] = None
        self.last_motion: Optional[DesiredMotion] = None
        #: Optional, evaluation-only ground truth supplied by a simulator.
        #: Recorded under ``sim``; NOTHING in the decision path reads it.
        self.sim_ground_truth: Optional[Callable[[], Dict[str, Any]]] = None
        #: Set by simulations that inject observations without camera frames
        #: (offline demo). The record then says so instead of "no frame".
        self.synthetic_observations: Optional[str] = None

        self.alliance = Alliance.UNKNOWN
        self._loop_times: List[float] = []
        self._last_status_log = 0.0
        self._apriltag_cycle = 0
        self._camera_order = [cam.name for cam in cfg.cameras]
        self._camera_by_name = {cam.name: cam for cam in cfg.cameras}
        self._last_object_capture = -math.inf
        self._cameras_seen_healthy: set = set()

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        logger.info("starting perception app")
        self.cameras.start()
        if not self.detector.load():
            logger.error(
                "detector did not start: %s. The system will run WITHOUT object "
                "detection: no fuel or opponent tracks will be created, existing "
                "tracks age out, and navigation degrades safely.",
                self.detector.load_error,
            )
        self.apriltags.load()
        self.nt.connect()
        self.start_trace()
        self._running = True

    def start_trace(self, synchronous: bool = False) -> None:
        """Start the decision recorder and the display publisher.

        Both run on their own threads (``synchronous`` only for tests and the
        offline demo, where determinism matters more than latency).
        """
        log = self.cfg.logging
        if self.recorder is None and log.decision_log_enabled:
            try:
                directory = os.environ.get("FRC_DECISION_LOG_DIR") or log.decision_log_dir
                self.recorder = DecisionRecorder(
                    directory, self.header, log.decision_queue_size,
                    log.decision_log_max_records, log.decision_log_max_files, synchronous)
                logger.info("decision log: %s (run %s)", directory, self.run_id)
            except OSError as exc:
                logger.error("decision log disabled: %s", exc)
        if self.viz is None:
            self.viz = LatestOnlyPublisher(
                lambda snap: self.nt.publish_table(VIZ_TABLE, viz_payload(snap)), synchronous)
            # Run identity for live viewers (NT retains the last value).
            try:
                self.nt.publish_table(VIZ_TABLE, {"header_json": json.dumps(self.header, default=str)})
            except Exception as exc:  # noqa: BLE001 - display only
                logger.debug("viz header publish failed: %s", exc)

    def stop(self) -> None:
        logger.info("stopping perception app")
        self._running = False
        self.cameras.stop()
        for closer in (self.recorder, self.viz):
            if closer is not None:
                try:
                    closer.close()
                except Exception as exc:  # noqa: BLE001 - shutdown is best effort
                    logger.warning("trace close failed: %s", exc)
        try:
            self.detector.close()
        except Exception as exc:  # noqa: BLE001 - shutdown is best effort
            logger.warning("detector close failed: %s", exc)
        try:
            # Leave the gamepad in a known-neutral state on the way out.
            self.nt.publish_controller(self.controller.neutral())
        except Exception as exc:  # noqa: BLE001 - shutdown is best effort
            logger.warning("could not publish neutral controller state: %s", exc)
        self.nt.close()

    def request_stop(self, *_args: Any) -> None:
        self._stop_requested = True

    def install_signal_handlers(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, self.request_stop)
            except (ValueError, OSError):  # pragma: no cover - non-main thread
                pass

    # -- error containment -------------------------------------------------

    def _stage(self, name: str, function: Callable[[], Any], default: Any = None) -> Any:
        """Run one pipeline stage, containing and counting its failures."""
        try:
            result = function()
        except Exception as exc:  # noqa: BLE001 - that is the entire point
            failures = self._stage_failures.get(name, 0) + 1
            self._stage_failures[name] = failures
            level = (
                logging.ERROR
                if failures >= self.cfg.stage_failure_alarm_count
                else logging.WARNING
            )
            self._rate_limiter.log(
                logger, level, f"stage:{name}",
                "stage %s failed (%d consecutive): %s", name, failures, exc,
            )
            return default
        if self._stage_failures.get(name):
            logger.info("stage %s recovered after %d failures", name, self._stage_failures[name])
            self._stage_failures[name] = 0
        return result

    # -- the loop ----------------------------------------------------------

    def run(self) -> int:
        """Run until interrupted.  Returns a process exit code."""
        self.start()
        period = 1.0 / self.cfg.loop_hz
        try:
            while not self._stop_requested:
                started = time.monotonic()
                self.step(started)
                elapsed = time.monotonic() - started
                if elapsed < period:
                    time.sleep(period - elapsed)
        except KeyboardInterrupt:
            logger.info("interrupted")
        finally:
            self.stop()
        return 0

    def step(self, now: Optional[float] = None) -> None:
        """One full perception cycle.  Safe to call from a test."""
        moment = time.monotonic() if now is None else now
        self.stats.frame_counter += 1

        frames = self._stage("capture", lambda: self.cameras.fresh_frames(moment), {}) or {}
        if self.cfg.logging.observation_records_max > 0:
            from .sim_camera import eval_render_pose
            for name, frame in frames.items():
                render = eval_render_pose(frame)
                if render is not None:
                    # Evaluation-only bookkeeping for observation records.
                    self._sim_render_poses[(name, frame.seq)] = render
                    while len(self._sim_render_poses) > 64:
                        self._sim_render_poses.popitem(last=False)
        self._log_camera_health()

        self._stage("nt_poll", self._poll_connection)
        self._stage("alliance", lambda: self._update_alliance(moment))
        self._stage("odometry", lambda: self._update_odometry(moment))

        apriltag_started = time.monotonic()
        tag_observations = self._stage(
            "apriltags", lambda: self._detect_tags(frames, moment), []
        ) or []
        self.stats.apriltag_ms = (time.monotonic() - apriltag_started) * 1000.0
        self._stage("tag_fusion", lambda: self._fuse_tags(tag_observations, moment))

        pose_estimate = self.estimator.update(moment)
        self._stage("frame_correction", self._apply_frame_correction)
        self._stage("pose_epoch", lambda: self._on_pose_epoch(pose_estimate, moment))

        inference_started = time.monotonic()
        inference_results = self._stage(
            "detect", self.scheduler.run_cycle, []
        ) or []
        self.stats.inference_ms = (time.monotonic() - inference_started) * 1000.0
        robot_observations = self._stage(
            "ranging", lambda: self._range_results(inference_results, moment), []
        ) or []
        # Cameras that actually looked this cycle ("seen empty" clearing).
        self._viewed_cameras = {r.camera_id for r in inference_results if not r.error}
        self._view_times = {r.camera_id: r.capture_timestamp for r in inference_results if not r.error}
        self._update_detector_stats()
        for result in inference_results:
            if not result.error and self._camera_by_name[result.camera_id].use_for_objects:
                self._last_object_capture = max(self._last_object_capture, result.capture_timestamp)

        tracking_start = time.monotonic()
        self._stage(
            "world_model",
            lambda: self._update_world(robot_observations, pose_estimate, moment),
        )

        nav_start = time.monotonic()
        motion = self._stage(
            "navigation", lambda: self._navigate(pose_estimate, moment),
            DesiredMotion.stopped("navigation stage failed"),
        )
        self._cycle_cost = dict(tracking_ms=(nav_start-tracking_start)*1000,
                                navigation_ms=(time.monotonic()-nav_start)*1000,
                                inference_ms=self.stats.inference_ms)
        if motion is None:
            motion = DesiredMotion.stopped("navigation returned nothing")
        # The geometry gate sits on the FINAL command, whatever navigator
        # produced it (planner, legacy reactive, or none).
        planner_motion = motion
        if (self.cfg.jetson_outputs.enabled and not motion.hard_stop
                and (not self.detector.healthy() or
                     not 0 <= moment - self._last_object_capture <= self.cfg.max_detection_result_age_s)):
            planner_motion = DesiredMotion.stopped("object perception unavailable", "perception_unavailable")
        self._planner_trace = planner_motion
        motion = self._authorize(motion)
        # Shove recovery also sits on the FINAL command: while the estimator
        # is RECOVERING, every axis is zero (no search rotation either).
        motion = self._localization_gate(motion, pose_estimate)

        controller_state = self._stage(
            "controller",
            lambda: self.controller.update(
                motion, pose_estimate.pose.theta, moment, pose_estimate.valid,
                cycle=self.stats.frame_counter,
                is_red=(None if self.alliance is Alliance.UNKNOWN else self.alliance is Alliance.RED),
            ),
            self.controller.neutral(),
        )

        publish_started = time.monotonic()
        self._stage(
            "publish",
            lambda: self._publish(frames, pose_estimate, motion, controller_state, moment, planner_motion),
        )
        self.stats.publish_ms = (time.monotonic() - publish_started) * 1000.0
        self._last_frames = frames
        self.last_motion = motion

        # Everything below is for humans.  The command is already out.
        self._stage("trace", lambda: self._trace(frames, pose_estimate, motion, moment))

        self._update_loop_stats(moment)
        self._periodic_status(moment, pose_estimate, motion)

    # -- stages ------------------------------------------------------------

    def _poll_connection(self) -> None:
        poll = getattr(self.nt, "poll_connection", None)
        connected = poll() if callable(poll) else self.nt.connected
        self._states.log(
            "nt_connected", connected,
            "NetworkTables connected", "NetworkTables DISCONNECTED",
        )

    def _update_alliance(self, now: float) -> None:
        alliance = alliance_from_is_red(self.nt.read_is_red_alliance())
        if alliance is not self.alliance:
            logger.info("alliance: %s -> %s", self.alliance.value, alliance.value)
            self.alliance = alliance
            # Roles come from CONFIRMED colour votes and this; collision
            # avoidance never depends on it.
            self.world.set_alliance(alliance)
        if alliance is Alliance.UNKNOWN:
            self._rate_limiter.log(
                logger, logging.WARNING, "alliance_unknown",
                "alliance UNKNOWN (FMSInfo/IsRedAlliance not available); robots are "
                "tracked with unknown alliance (every robot is an obstacle regardless)",
                now=now,
            )

    def _update_odometry(self, now: float) -> None:
        if self.nt.delivers_pose_samples:
            # The team's pose stream: every sample since the last cycle,
            # already stamped in Jetson monotonic time.
            for sample in self.nt.read_pose_samples():
                self.estimator.add_pose_sample(sample, now)
                self._record_odom_sample(sample.pose, sample.t)
            return
        reading = self.nt.read_odometry()
        if reading is None:
            return
        x, y, theta, rio_timestamp = reading
        self.estimator.update_odometry(Pose2d(x, y, theta), rio_timestamp, now)
        self._record_odom_sample(Pose2d(x, y, theta), rio_timestamp)

    def _record_odom_sample(self, pose: Pose2d, stamp: float) -> None:
        x, y, theta, rio_timestamp = pose.x, pose.y, pose.theta, stamp
        last = self._odom_samples[-1][1] if self._odom_samples else None
        if last is None or rio_timestamp > last:
            self._odom_samples.append((Pose2d(x, y, theta), rio_timestamp))
        elif rio_timestamp < last:  # RIO clock reset: old samples are meaningless
            self._odom_samples.clear()
            self._odom_samples.append((Pose2d(x, y, theta), rio_timestamp))

    def _detect_tags(self, frames: Dict[str, Any], now: float) -> List[TagObservation]:
        if not self.apriltags.available:
            return []
        self._apriltag_cycle += 1
        every = max(1, self.cfg.localization.apriltag.detect_every_n_frames)
        if self._apriltag_cycle % every != 0:
            return []

        observations: List[TagObservation] = []
        for name, frame in frames.items():
            cam = self._camera_by_name.get(name)
            if cam is None or not cam.use_for_apriltags:
                continue
            identity = (getattr(frame, "epoch", 0), frame.seq)
            if self._last_tag_frame.get(name) == identity:
                # The same image again (camera slower than the loop): a
                # repeat is not a new measurement and must not be fused twice.
                self.repeated_tag_frames += 1
                continue
            self._last_tag_frame[name] = identity
            try:
                gray = to_grayscale(frame.image)
                found = self.apriltags.detect_frame(gray, cam, frame.timestamp)
                for obs in found:
                    obs.frame_key = (name,) + identity
                observations.extend(found)
            except Exception as exc:  # noqa: BLE001 - one camera must not stop the other
                self._rate_limiter.log(
                    logger, logging.WARNING, f"apriltag:{name}",
                    "apriltag detection failed on %s: %s", name, exc, now=now,
                )
        return observations

    def _fuse_tags(self, observations: Sequence[TagObservation], now: float) -> None:
        estimate = self.apriltags.estimate(observations, now)
        if estimate is not None:
            # Compared with odometry AT EXPOSURE TIME, not the latest sample.
            times = [o.timestamp for o in observations if getattr(o, "timestamp", None)]
            measured = (sum(times) / len(times)) if times else estimate.timestamp
            self.estimator.add_tag_estimate(estimate, now, measurement_time=measured)

    def _range_results(
        self, results: Sequence[InferenceResult], now: float
    ) -> List[RobotObservation]:
        """Turn this cycle's detections into robot-frame observations.

        The scheduler has already refused stale frames and dropped results
        that finished too late, so everything arriving here is young enough
        to act on.  Ranging is per-detection and per-camera, using that
        camera's own intrinsics and measured mount pose.
        """
        if not self.detector.healthy():
            self._rate_limiter.log(
                logger, logging.WARNING, "detector_unhealthy",
                "detector is UNHEALTHY: %s -- producing no detections",
                self.detector.load_error or "unknown reason", now=now,
            )
            return []

        observations: List[RobotObservation] = []
        for result in results:
            cam = self._camera_by_name.get(result.camera_id)
            if cam is None or not cam.use_for_objects:
                continue
            observations.extend(self._range_detections(result.detections, cam))
        return observations

    def _range_detections(
        self, detections: Sequence[Detection], cam
    ) -> List[RobotObservation]:
        results: List[RobotObservation] = []
        robot_boxes = [d for d in detections
                       if normalize_class(d.class_name, cam.is_mono)[0] != CLASS_FUEL]
        margin = self.cfg.ranging.fuel_in_robot_margin_px
        for detection in detections:
            # v2: EVERY robot is kept -- teammates and unknowns included.
            # Colour is only a hint (none at all from a mono camera) and is
            # resolved into a role by the world model's confirmed votes.
            class_name, hint = normalize_class(detection.class_name, cam.is_mono)
            if class_name == CLASS_FUEL:
                role = role_for_class(class_name, self.alliance)
            else:
                role = role_for_hint(hint, self.alliance)

            if class_name == CLASS_FUEL and fuel_in_robot_box(detection, robot_boxes, margin):
                self._count_rejection(RangeRejection.INSIDE_ROBOT_BOX)
                continue
            known_width = (
                self.cfg.detector.fuel_diameter_m
                if class_name == CLASS_FUEL
                else self.cfg.detector.bumper_width_m
            )
            contact = self.cfg.ranging.class_contact_height_m.get(detection.class_name)
            if contact is None:
                contact = self.cfg.ranging.class_contact_height_m.get(class_name)
            margin_px = max(1.0, float(self.cfg.ranging.robot_clip_margin_px))
            if (class_name != CLASS_FUEL and contact is not None
                    and detection.y2 >= cam.height - margin_px):
                # A robot right against our bumper: its lower edge is at or
                # below the frame (within the same margin as the side edges,
                # so box jitter cannot turn the image edge into a "ground
                # contact").  Bound its near face by the image's bottom row
                # and report it partial (wide occupancy) instead of dropping
                # it or ranging the frame edge as if it were the robot.
                from .geometry import estimate_from_frame_bottom
                estimate = estimate_from_frame_bottom(detection.bbox, cam, self.cfg.ranging, contact)
                if estimate.valid:
                    self.range_frame_bottom += 1
            else:
                estimate = _range_one(detection, cam, self.cfg.ranging, known_width, contact)
            if estimate is None or not estimate.valid:
                if estimate is not None:
                    self._count_rejection(estimate.rejection)
                continue
            footprint = None
            if class_name != CLASS_FUEL and self.cfg.ranging.robot_center_model in FOOTPRINT_MODELS:
                footprint = robot_footprint_from_range(detection, estimate, cam,
                                                       other_robot_half_side(self.cfg),
                                                       self.cfg.ranging, contact,
                                                       own_front_m=own_front_extent(self.cfg))
            fields = dict(
                camera_id=detection.camera_id,
                timestamp=detection.capture_timestamp,
                class_name=class_name,
                role=role,
                confidence=detection.confidence,
                x_robot_m=estimate.x_robot_m,
                y_robot_m=estimate.y_robot_m,
                range_m=estimate.range_m,
                bearing_rad=estimate.bearing_rad,
                quality=estimate.quality,
                frame_sequence=detection.frame_sequence,
                alliance_hint=hint,
                box=tuple(float(v) for v in detection.bbox),
            )
            fields.update(footprint_fields(footprint))
            results.append(RobotObservation(**fields))
        return results

    def _count_rejection(self, reason) -> None:
        key = getattr(reason, "value", str(reason))
        self.range_rejections[key] = self.range_rejections.get(key, 0) + 1

    def _update_detector_stats(self) -> None:
        """Copy the scheduler's and detector's counters into LoopStats."""
        self.stats.detector_latency_ms = self.detector.last_latency_ms
        self.stats.preprocess_ms = self.detector.last_preprocess_ms
        self.stats.postprocess_ms = self.detector.last_postprocess_ms
        self.stats.frames_skipped = self.scheduler.total_skipped
        self.stats.stale_frames_dropped = self.scheduler.total_stale_frames
        self.stats.stale_results_dropped = self.scheduler.total_stale_results
        health = self.detector.health()
        self._states.log(
            "detector_healthy", health.healthy,
            f"detector healthy ({health.device_report})",
            f"DETECTOR UNHEALTHY: {health.last_error} "
            "-- no new detections; tracks will age out",
        )

    def _observation_record(self, observation, pose, why, field_xy, now):
        """Diagnostic record of one observation (decision snapshot ``observations``)."""
        def r(v):
            return None if v is None else round(float(v), 4)
        rec = {
            "camera": observation.camera_id, "seq": observation.frame_sequence,
            "timestamp": observation.timestamp, "age_s": r(now - observation.timestamp),
            "class": observation.class_name, "confidence": r(observation.confidence),
            "box": None if getattr(observation, "box", None) is None
            else [r(v) for v in observation.box],
            "partial": bool(getattr(observation, "partial", False)),
            "range_m": r(observation.range_m),
            "robot_xy": [r(observation.x_robot_m), r(observation.y_robot_m)],
            "visible_robot_xy": None if getattr(observation, "visible_x_robot_m", None) is None
            else [r(observation.visible_x_robot_m), r(observation.visible_y_robot_m)],
            "projection_pose": None if pose is None else [pose.x, pose.y, pose.theta],
            "drop_reason": why,
            "field_xy": None if field_xy is None else [r(field_xy[0]), r(field_xy[1])],
            "prior_track": None,
        }
        if field_xy is not None:
            robot = observation.class_name != CLASS_FUEL
            best = None
            for track in self.world.all_tracks:
                if (track.kind == "robot") != robot:
                    continue
                px, py = track.predict(observation.timestamp, self.cfg.world_model.max_prediction_horizon_s)
                d = math.hypot(px - field_xy[0], py - field_xy[1])
                if best is None or d < best[0]:
                    best = (d, track, px, py)
            if best is not None:
                d, track, px, py = best
                rec["prior_track"] = {"id": track.track_id, "residual_m": r(d),
                                      "predicted_xy": [r(px), r(py)]}
        render = self._sim_render_poses.get((observation.camera_id, observation.frame_sequence))
        if render is not None:
            # SIMULATION, EVALUATION ONLY: the true pose the synthetic image
            # was rendered from.  Logged for analysis; never read back.
            rec["sim_eval_render_pose"] = list(render)
        return rec

    def _update_world(self, observations, pose_estimate, now: float) -> None:
        self.observation_records = []
        if getattr(pose_estimate, "recovery_state", "tracking") == "recovering":
            # The pose is in question, not lost: keep the tracks (they age and
            # expire as usual) but add nothing projected with a doubtful pose.
            # On reset they are moved into the corrected frame.
            return
        if not pose_estimate.valid:
            # Field-space tracks recorded against an unknown pose are worse
            # than no tracks: they look authoritative and are wrong.
            self.world.clear()
            if self.visibility is not None:
                self.visibility.clear()
            return
        field_observations = []
        record_max = max(0, int(getattr(self.cfg.logging, "observation_records_max", 0)))
        for observation in observations:
            # Project with the pose AT EXPOSURE, not this cycle's pose: a
            # stationary object seen while turning stays stationary.
            pose, why = self.estimator.pose_at(observation.timestamp)
            if len(self.observation_records) < record_max:
                fxy = None if pose is None else robot_to_field(
                    observation.x_robot_m, observation.y_robot_m, pose.x, pose.y, pose.theta)
                self.observation_records.append(
                    self._observation_record(observation, pose, why, fxy, now))
            if pose is None:
                self.projection_drops[why] = self.projection_drops.get(why, 0) + 1
                self._rate_limiter.log(
                    logger, logging.WARNING, f"projection:{why}",
                    "observation from %s dropped: no pose at its exposure time (%s)",
                    observation.camera_id, why, now=now,
                )
                continue
            field_x, field_y = robot_to_field(
                observation.x_robot_m, observation.y_robot_m, pose.x, pose.y, pose.theta)
            field_observations.append(FieldObservation(
                camera_id=observation.camera_id,
                timestamp=observation.timestamp,
                class_name=observation.class_name,
                role=observation.role,
                confidence=observation.confidence,
                x_field_m=field_x,
                y_field_m=field_y,
                range_m=observation.range_m,
                quality=observation.quality,
                frame_sequence=observation.frame_sequence,
                alliance_hint=observation.alliance_hint,
                projected_with_pose=(pose.x, pose.y, pose.theta),
                **visible_field_fields(observation, pose),
            ))
        self.world.update(field_observations, now)
        from .visibility import camera_cones
        cones = []
        occluded = getattr(self.navigator, "line_of_sight_blocked", None)
        for cam in self.cfg.cameras:
            if not cam.enabled or not getattr(cam, "use_for_objects", True):
                continue
            if cam.name not in getattr(self, "_viewed_cameras", set()) and not self.synthetic_observations:
                continue
            if cam.yaw_deg is None:
                continue  # unmeasured mount: we do not know where it looks
            # Negative evidence belongs to the same exposure as detections.
            stamp = getattr(self, "_view_times", {}).get(cam.name)
            if self.synthetic_observations:
                stamp, pose = now, pose_estimate.pose
            elif stamp is None or not math.isfinite(stamp) or stamp > now:
                continue
            else:
                pose, _ = self.estimator.pose_at(stamp)
                if pose is None:
                    continue
            if self.visibility is not None:
                for cone in camera_cones([cam], pose, self.cfg.world_model.view_clear_range_m,
                                         None, self.cfg.visibility.obstacle_height_m):
                    cone.capture_time = stamp
                    cones.append(cone)
            if self.cfg.navigation.collection.refine and hasattr(self.navigator, "search_seen"):
                from .swerve import observe_regions
                observe_regions(self.navigator, cam, pose, stamp)
            yaw = math.radians(cam.yaw_deg)
            cx = pose.x + cam.mount_x_m * math.cos(pose.theta) - cam.mount_y_m * math.sin(pose.theta)
            cy = pose.y + cam.mount_x_m * math.sin(pose.theta) + cam.mount_y_m * math.cos(pose.theta)
            view = (cx, cy, pose.theta + yaw, math.radians(cam.horizontal_fov_deg))
            # Project the other robot at this exposure too. A delayed empty
            # frame cannot disprove a track established by a newer observation.
            self.cleared_seen_empty += len(self.world.clear_seen_empty([view], stamp, occluded))
        if self.visibility is not None:
            occluders = [(t.x, t.y, t.radius_m or robot_obstacle_radius(self.cfg))
                         for t in self.world.collision_robots(now)]
            self.visibility.observe(cones, now, occluders)

    def _attach_navgrid(self, path: str) -> None:
        """K8: use the team's PathPlanner navgrid as the static map so the
        Jetson and PathPlanner agree on what is blocked.  Missing or
        malformed: plan with the field geometry alone, and say so."""
        if not path or self.geometry is None:
            return
        from .navgrid import NavGridError, load_navgrid

        try:
            nav = load_navgrid(path)
        except (OSError, NavGridError) as exc:
            logger.error("navgrid %s unavailable (%s); planning with field geometry %s only -- "
                         "PathPlanner's blocked cells are NOT known to the Jetson planner",
                         path, exc, self.geometry.label)
            return
        if (abs(nav.length_m - self.geometry.length_m) > 0.05
                or abs(nav.width_m - self.geometry.width_m) > 0.05):
            logger.error("refusing navgrid: field %.2f x %.2f m differs from geometry %.2f x %.2f m",
                           nav.length_m, nav.width_m, self.geometry.length_m, self.geometry.width_m)
            return
        self.geometry.navgrid = nav
        logger.info("navgrid: %s (%d x %d cells of %.2f m, %d blocked)",
                    path, nav.cols, nav.rows, nav.node_m, nav.blocked_count)

    def goal_authorization(self) -> Dict[str, Any]:
        """May ``Jetson/Goal`` be marked valid?  (K10, Option A.)

        The team's PathPlanner routes to the goal using the team's navgrid,
        so a loaded navgrid (K8) is the map that matters for the goal; it
        authorizes the goal even when the Jetson's own geometry file is
        unverified.  Without a navgrid the usual geometry rule applies.
        This never authorizes the Jetson's own drive command
        (:meth:`motion_authorization`).
        """
        if self.geometry is not None and getattr(self.geometry, "navgrid", None) is not None:
            nav = self.geometry.navgrid
            return {"authorized": True, "stop_reason": "",
                    "why": f"team navgrid {nav.path or ''} ({nav.blocked_count} blocked cells)"}
        return self.motion_authorization()

    #: Planner moves made without an active route (see ``_publish_goal``).
    ROUTELESS_MOVES = ("making_room", "repositioning")

    def _publish_goal(self, pose_estimate, motion: DesiredMotion, now: float) -> None:
        """K10/K11: publish the goal the team's Autopilot may drive to."""
        cfg = self.cfg.jetson_outputs
        if not cfg.enabled:
            return
        if self._goal_builder is None:
            from .goal_output import GoalOutputBuilder

            size = None
            if self.geometry is not None:
                size = (self.geometry.length_m, self.geometry.width_m)
            self._goal_builder = GoalOutputBuilder(
                cfg, field_size=size, robot_radius_m=self.cfg.navigation.own_robot_radius_m,
                navgrid=getattr(self.geometry, "navgrid", None))
        from .goal_output import GoalRequest

        active = getattr(self.navigator, "active", None)
        target = approach = None
        kind, heading, direction = "fuel_pocket", None, 0
        rotating = (motion.omega_radps != 0 and not motion.hard_stop
                    and not (motion.vx_mps or motion.vy_mps))
        moving = bool(motion.vx_mps or motion.vy_mps) and not (motion.hard_stop or motion.translation_inhibited)
        if rotating:
            kind, direction = "search_turn", (1 if motion.omega_radps > 0 else -1)
        elif moving and motion.stop_reason in self.ROUTELESS_MOVES:
            # An escape or reposition move made without a route: publish a
            # short goal along the commanded direction.  Without it the goal
            # was invalid ('no target'), the motion reference was zeroed and
            # Java stayed idle while the planner asked it to move.
            pose = pose_estimate.pose
            fvx, fvy = motion.vx_mps, motion.vy_mps
            if not motion.field_relative:
                c_, s_ = math.cos(pose.theta), math.sin(pose.theta)
                fvx, fvy = c_ * fvx - s_ * fvy, s_ * fvx + c_ * fvy
            speed = math.hypot(fvx, fvy)
            lead = max(cfg.reposition_min_lead_m, speed * cfg.reposition_lead_s)
            # Shorten the lead if it would end in a navgrid-blocked cell.
            def _refused(d):
                x_, y_ = pose.x + fvx / speed * d, pose.y + fvy / speed * d
                gb = self._goal_builder
                req_ = GoalRequest(True, pose, (x_, y_), kind="reposition")
                return gb._blocked(x_, y_) and not gb._slide_ok(req_, x_, y_)

            while lead > 0.2 and _refused(lead):
                lead -= 0.1
            target = (pose.x + fvx / speed * lead, pose.y + fvy / speed * lead)
            kind = "reposition"
            heading = pose.theta + motion.omega_radps * cfg.reposition_lead_s
        elif active is not None:
            target = (active.target.x, active.target.y)
            kind = "sweep" if getattr(active.target, "sweep", None) else active.target.kind
            heading = getattr(active.target, "final_heading", None)
            path = list(active.path or [])
            approach = tuple(path[-2]) if len(path) >= 2 else None
        blocked = ""
        if getattr(pose_estimate, "recovery_state", "tracking") == "recovering":
            blocked = "localization recovering: goal withheld"
        elif motion.hard_stop or (not rotating and (motion.translation_inhibited or
                                                    not (motion.vx_mps or motion.vy_mps))):
            blocked = motion.reason or "planner stopped"
        else:
            auth = self.goal_authorization()
            if not auth["authorized"]:
                blocked = f"not authorized: {auth['why']}"
        radius = max(self.cfg.jetson_outputs.default_robot_radius_m, robot_obstacle_radius(self.cfg))
        colliders = self.world.collision_robots(now)
        robots = [(t.x, t.y, getattr(t, "radius_m", None) or radius) for t in colliders]
        tracks = robot_track_rows(colliders, now, self.cfg, radius) if cfg.publish_robot_tracks else ()
        req = GoalRequest(
            pose_valid=bool(pose_estimate.valid), robot=pose_estimate.pose, target=target,
            approach_from=approach, kind=kind, final_heading=heading,
            reason=motion.reason,
            robots=robots, tracks=tracks, blocked_reason=blocked, search_direction=direction,
            target_key=getattr(active.target, "key", "") if active and not rotating else "")
        out = self._goal_builder.update(req, now)
        self.goal_output = out
        payload = out.as_payload()
        payload["speed_limit_mps"] = math.hypot(motion.vx_mps, motion.vy_mps) if out.valid else 0.0
        if cfg.motion_reference:
            from .goal_output import motion_reference_packet

            nav = self.cfg.navigation
            payload["motion"] = motion_reference_packet(
                motion, pose_estimate.pose, out.heartbeat, out.valid, cfg,
                max_speed=self._reference_speed_cap(nav.max_speed_mps), max_accel=nav.max_accel_mps2)
            # The envelope, not |intent|: Java's bounded latency correction
            # must not be clipped back to the feedforward speed.
            payload["speed_limit_mps"] = self._reference_speed_cap(nav.max_speed_mps) if out.valid else 0.0
        if os.environ.get("FRC_SIM_TRACE") == "1" and os.environ.get("FRC_SIM_SESSION"):
            payload["trace"] = [motion.vx_mps, motion.vy_mps, motion.omega_radps,
                                float(motion.field_relative), now, time.monotonic()]
        self._last_goal_payload = payload
        self.nt.publish_jetson_outputs(payload, cfg)
        if self.cfg.navigation.collection.coverage:
            if out.changed or not out.valid:
                self._sent_goals.clear()
            if out.valid:
                self._sent_goals[out.heartbeat] = now, out.goal, req.target_key
                if len(self._sent_goals) > 16:
                    self._sent_goals.pop(next(iter(self._sent_goals)))

    def motion_authorization(self) -> Dict[str, Any]:
        """May the navigator's output move the robot?  Decided by map data.

        Autonomous motion needs field geometry that is loaded AND marked
        verified (measured, or entered from official drawings).  Missing
        geometry never authorizes motion -- not even through the legacy
        reactive navigator, which ignores geometry entirely.  Unverified
        geometry (the perimeter-only competition file, the tag layout's
        rectangle, the synthetic practice map) authorizes motion only with
        ``navigation.allow_unverified_geometry`` (simulation).
        """
        geometry = self.geometry
        if geometry is None:
            return {"authorized": False, "stop_reason": "no_field_geometry",
                    "why": "no field geometry loaded"}
        if geometry.verified:
            return {"authorized": True, "stop_reason": "", "why": f"{geometry.label}"}
        if self.cfg.navigation.allow_unverified_geometry:
            return {"authorized": True, "stop_reason": "",
                    "why": f"{geometry.label}: unverified, allowed by navigation.allow_unverified_geometry"}
        return {"authorized": False, "stop_reason": "geometry_unverified",
                "why": f"field geometry {geometry.label} is not verified"}

    def _localization_gate(self, motion: DesiredMotion, pose_estimate) -> DesiredMotion:
        state = getattr(pose_estimate, "recovery_state", "tracking")
        if state != "recovering":
            return motion
        held = DesiredMotion.stopped(
            f"localization recovery: {pose_estimate.recovery_reason or 'checking tag evidence'}; "
            "autonomous drive inhibited", "localization_recovery")
        held.stamp = motion.stamp
        held.drive_profile = motion.drive_profile
        return held

    def _apply_frame_correction(self) -> None:
        """Move tracks by the team estimator's correction (see
        localization.compensate_pose_corrections); a no-op when off."""
        pop = getattr(self.estimator, "pop_frame_correction", None)
        correction = pop() if pop is not None else None
        if correction is None:
            return
        self.world.apply_frame_correction((correction.x, correction.y, correction.theta))
        self.frame_corrections_applied += 1

    def _on_pose_epoch(self, pose_estimate, now: float) -> None:
        """The pose frame was reset: shove recovery replaced the
        odometry-to-field correction, or (K6, external mode) the team reset
        their pose.  Everything placed in the old frame is moved or dropped,
        and the route is re-planned from scratch."""
        epoch = getattr(pose_estimate, "pose_epoch", 0)
        if epoch == self._pose_epoch:
            return
        self._pose_epoch = epoch
        reset = dict(self.estimator.recovery.last_reset or {})
        delta = reset.get("delta")
        if (not isinstance(delta, (list, tuple)) or len(delta) != 3
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in delta)):
            # The old-to-new transform is unknown: positions placed in the
            # old frame cannot be carried over.
            self.world.clear()
            result = {"cleared": True}
        else:
            # K6 (and shove recovery): move every track by the old-to-new
            # pose delta.  For a team reset that is all tracks (since=None);
            # shove recovery limits it to tracks placed after the pose was
            # last confirmed.
            since = None if reset.get("cause") == "team_pose_discontinuity" else reset.get("suspect_since")
            result = self.world.reproject(tuple(delta), since)
        if self.visibility is not None:
            # "Observed clear" was recorded in the old frame: forget it.
            self.visibility.clear()
        if self.navigator is not None and hasattr(self.navigator, "invalidate_route"):
            self.navigator.invalidate_route("localization_reset")
        reset.update(result, cycle=self.stats.frame_counter)
        self.pose_resets.append(reset)
        while len(self.pose_resets) > 16:
            self.pose_resets.pop(0)

    def _authorize(self, motion: DesiredMotion) -> DesiredMotion:
        auth = self.motion_authorization()
        self._authorization = dict(auth, would_have=None)
        if auth["authorized"] or motion.hard_stop:
            return motion
        if not (motion.vx_mps or motion.vy_mps or motion.omega_radps):
            return motion
        self._authorization["would_have"] = {
            "vx": motion.vx_mps, "vy": motion.vy_mps, "omega": motion.omega_radps,
            "reason": motion.reason, "stop_reason": motion.stop_reason}
        held = DesiredMotion.stopped(
            f"{auth['why']}: autonomous motion not authorized (would have: {motion.reason})",
            auth["stop_reason"])
        held.target, held.plan_id, held.stamp = motion.target, motion.plan_id, motion.stamp
        held.drive_profile = motion.drive_profile
        return held

    def _navigate(self, pose_estimate, now: float) -> DesiredMotion:
        if self.cfg.navigation.collection.adaptive and (
                not self.detector.healthy() or
                not 0 <= now - self._last_object_capture <= self.cfg.max_detection_result_age_s):
            return DesiredMotion.stopped("no fresh camera evidence for exploration", "perception_unavailable")
        fuel = filter_usable_tracks(
            self.world.game_pieces(now), self.world.freshness, now
        )
        # Collision avoidance uses EVERY robot (teammates and unknowns too),
        # including ones whose reporting confidence decayed while they were
        # out of view: only an EXPIRED track stops being an obstacle.
        robots = self.world.collision_robots(now)
        if self.navigator is None:
            return DesiredMotion.stopped("no field geometry: planner cannot run", "no_field")
        report = None
        if self.cfg.navigation.collection.coverage:
            from .coverage_planner import acknowledge
            report = acknowledge(self.nt.read_execution(), self._sent_goals, now)
            if report:
                self.navigator.execution_update(report, now)
        self.navigator.direction_speed_cap = self._direction_speed_cap(pose_estimate, now)
        # Velocity-reference execution may slide along a navgrid keep-out
        # buffer we start inside (never deeper); endpoint/PathPlanner may not.
        self.navigator.navgrid_slide = bool(self.cfg.jetson_outputs.motion_reference)
        motion = self.navigator.plan(pose_estimate, fuel, robots, now)
        if report:
            self.navigator.last_decision["execution"] = report
        return self._limit_by_visibility(motion, pose_estimate, now)

    def _reference_speed_cap(self, max_speed: float) -> float:
        """The motion reference's local speed cap: never above the visibility cap,
        so Java's bounded position correction cannot exceed it either."""
        v = self.last_visibility
        if v and v.get("ceiling_mps") is not None:
            return min(max_speed, v["ceiling_mps"])
        return min(max_speed, v["cap_mps"]) if v and v.get("limited") else max_speed

    def _direction_speed_cap(self, pose_estimate, now: float):
        """Observed-space speed cap per travel direction, for planners that
        compare directions (the tactical keep-moving layer).  The same cap
        _limit_by_visibility applies afterwards, so choosing with it means the
        chosen motion is not throttled after the fact."""
        vis = self.visibility
        if vis is None or not pose_estimate.valid:
            return None
        pose = pose_estimate.pose
        nav = self.cfg.navigation
        half = nav.own_robot_radius_m / math.sqrt(2.0)
        hl, hw = nav.own_half_length_m or half, nav.own_half_width_m or half
        side = other_robot_half_side(self.cfg)
        vmax = nav.max_speed_mps

        def cap(direction: float) -> float:
            return vis.speed_cap(pose.x, pose.y, vmax * math.cos(direction), vmax * math.sin(direction),
                                 hl, hw, pose.theta, now, side).cap_mps

        return cap

    def _limit_by_visibility(self, motion: DesiredMotion, pose_estimate, now: float) -> DesiredMotion:
        """Phase 2C: never translate faster than observed space allows stopping.

        Applied to the final planner command, so the endpoint speed limit and
        the motion reference both carry it.  Only ever lowers a speed.
        """
        self.last_visibility = None
        vis = self.visibility
        if (vis is None or not pose_estimate.valid or motion.hard_stop
                or motion.translation_inhibited or not (motion.vx_mps or motion.vy_mps)):
            return motion
        pose = pose_estimate.pose
        vx, vy = motion.vx_mps, motion.vy_mps
        if not motion.field_relative:
            c, s = math.cos(pose.theta), math.sin(pose.theta)
            vx, vy = c * vx - s * vy, s * vx + c * vy
        nav = self.cfg.navigation
        half = nav.own_robot_radius_m / math.sqrt(2.0)
        cap = vis.speed_cap(pose.x, pose.y, vx, vy, nav.own_half_length_m or half,
                            nav.own_half_width_m or half, pose.theta, now,
                            other_robot_half_side(self.cfg))
        self.last_visibility = dict(cap_mps=cap.cap_mps, ceiling_mps=cap.ceiling_mps,
                                    observed_m=cap.observed_m,
                                    direction_rad=cap.direction_rad, limited=cap.limited,
                                    reason=cap.reason)
        if not cap.limited:
            return motion
        k = cap.cap_mps / math.hypot(vx, vy)
        from dataclasses import replace
        limited = replace(motion, vx_mps=motion.vx_mps * k, vy_mps=motion.vy_mps * k,
                          reason=f"{motion.reason}; {cap.reason}")
        from .visibility import look_toward_travel_omega
        look = look_toward_travel_omega(self.cfg.cameras, pose.theta, math.atan2(vy, vx), self.cfg.visibility)
        reach = getattr(self.navigator, "_robot_in_turning_reach", None)
        close = reach(pose) if (look is not None and reach is not None) else None
        if look is not None and close is None:
            # Active perception: renew the evidence that is limiting speed.
            limited = replace(limited, omega_radps=look,
                              reason=f"{limited.reason}; turning to look along travel")
            self.last_visibility["look_omega_radps"] = look
        decision = getattr(self.navigator, "last_decision", None)
        if isinstance(decision, dict):
            decision["visibility"] = self.last_visibility
        return limited

    def _publish(self, frames, pose_estimate, motion, controller_state, now: float,
                 planner_motion: DesiredMotion) -> None:
        fuel = self.world.game_pieces(now)
        # v1 meaning of opponents_field_* is kept (non-friendly robots) so
        # existing roboRIO/dashboard clients see the same list.  The new
        # all-robots list and separate counts are additive keys below.
        opponents = self.world.non_friendly_robots(now)
        robots = self.world.robots(now)
        health = self.cameras.health()
        detector_health = self.detector.health()
        camera_health = []
        for name in self._camera_order:
            camera = health.get(name)
            inference = self.scheduler.stats.get(name)
            camera_health.append(
                (
                    camera.healthy if camera else False,
                    camera.fps if camera else 0.0,
                    inference.fps(now) if inference else 0.0,
                    inference.skipped_frames if inference else 0,
                )
            )

        latency_ms = 0.0
        wall_now = time.monotonic()
        if frames:
            oldest = min(frame.timestamp for frame in frames.values())
            latency_ms = max(0.0, (wall_now - oldest) * 1000.0)
        self.stats.perception_latency_ms = latency_ms
        detection_latency_ms, apriltag_latency_ms = frame_latencies_ms(
            frames or {}, self.cfg.cameras, wall_now)

        target = motion.target or (math.nan, math.nan)
        payload = build_perception_payload(
            balls_field_x=[t.x for t in fuel],
            balls_field_y=[t.y for t in fuel],
            balls_field_vx=[t.vx for t in fuel],
            balls_field_vy=[t.vy for t in fuel],
            opponents_field_x=[t.x for t in opponents],
            opponents_field_y=[t.y for t in opponents],
            opponents_field_vx=[t.vx for t in opponents],
            opponents_field_vy=[t.vy for t in opponents],
            robot_x=pose_estimate.pose.x,
            robot_y=pose_estimate.pose.y,
            robot_theta=pose_estimate.pose.theta,
            pose_valid=pose_estimate.valid,
            pose_invalid_reason=pose_estimate.invalid_reason,
            frame_counter=self.stats.frame_counter,
            camera_health=camera_health,
            model_loaded=detector_health.loaded,
            detector_healthy=detector_health.healthy,
            detector_classes_ok=detector_health.classes_ok,
            detector_error=detector_health.last_error,
            detector_latency_ms=self.stats.detector_latency_ms,
            detector_recovery_attempts=getattr(detector_health, "recovery_attempts", 0),
            detection_frame_latency_ms=detection_latency_ms,
            apriltag_frame_latency_ms=apriltag_latency_ms,
            preprocess_ms=self.stats.preprocess_ms,
            postprocess_ms=self.stats.postprocess_ms,
            frames_skipped=self.stats.frames_skipped,
            stale_frames_dropped=self.stats.stale_frames_dropped,
            stale_results_dropped=self.stats.stale_results_dropped,
            odometry_fresh=pose_estimate.odometry_fresh,
            tag_pose_available=pose_estimate.tag_pose_available,
            tag_count=pose_estimate.tag_count,
            localization_source=pose_estimate.source.value,
            localization_quality=pose_estimate.quality,
            translation_disagreement_m=pose_estimate.translation_disagreement_m,
            heading_disagreement_deg=math.degrees(pose_estimate.heading_disagreement_rad),
            loop_fps=self.stats.loop_fps,
            perception_latency_ms=latency_ms,
            inference_ms=self.stats.inference_ms,
            apriltag_ms=self.stats.apriltag_ms,
            nav_reason=motion.reason,
            nav_vx=motion.vx_mps,
            nav_vy=motion.vy_mps,
            nav_omega=motion.omega_radps,
            nav_target_x=float(target[0]),
            nav_target_y=float(target[1]),
            nav_has_target=motion.target is not None,
            virtual_controller_enabled=self.cfg.controller.enabled,
        )
        payload.update({
            "robots_field_x": [t.x for t in robots],
            "robots_field_y": [t.y for t in robots],
            "robot_obstacle_count": len(robots),
            "confirmed_opponent_count": len(self.world.opponents(now)),
            "teammate_count": len(self.world.teammates(now)),
            "unknown_robot_count": sum(1 for t in robots if t.role is ObjectRole.UNKNOWN),
            "nav_hard_stop": motion.hard_stop,
            "nav_translation_inhibited": motion.translation_inhibited,
            "nav_stop_reason": motion.stop_reason,
            "nav_plan_id": motion.plan_id,
            "drive_profile": motion.drive_profile or self.cfg.navigation.drive_profile,
            "decision_cycle": self.stats.frame_counter,
        })
        self.nt.publish_perception(payload)
        self.nt.publish_controller(controller_state)
        self.nt.publish_table(STATUS_TABLE, self._command_status())
        self._publish_goal(pose_estimate, planner_motion, now)
        flush = getattr(self.nt, "flush", None)
        if callable(flush):
            flush()

    # -- command status and decision trace ---------------------------------

    def _command_status(self) -> Dict[str, Any]:
        """Requested (navigation) vs published (this process) vs APPLIED.

        "Applied" comes ONLY from the roboRIO receiver's feedback table, and
        only while it echoes a recent heartbeat of ours.  Without that the
        applied fields are absent and ``applied_known`` is False -- a
        published command is never presented as proof the robot moved.
        Freshness is judged by heartbeat echo, never by subtracting a RIO
        timestamp from a Jetson one.
        """
        status = self.controller.last_status
        feedback = self.nt.read_receiver_feedback()
        self.last_feedback = feedback
        allowed_lag = max(1, int(math.ceil(
            (self.cfg.controller.max_command_age_s or 0.25) * self.cfg.loop_hz)))
        if feedback is not None:
            try:
                echoed = int(feedback.get("applied_heartbeat", -1))
            except (TypeError, ValueError):
                echoed = -1
            fresh = 0 <= self.controller.heartbeat - echoed <= allowed_lag
            status.applied_known = fresh
            status.receiver_gate = str(feedback.get("gate", "")) + ("" if fresh else " (STALE feedback)")
            if fresh:
                status.applied_left_x = float(feedback.get("applied_left_x", 0.0))
                status.applied_left_y = float(feedback.get("applied_left_y", 0.0))
                status.applied_right_x = float(feedback.get("applied_right_x", 0.0))
                status.applied_heartbeat = echoed
        else:
            status.applied_known = False
            status.receiver_gate = "no receiver feedback"
        self._ack = self._acknowledgement(status, feedback, allowed_lag)
        payload = {
            "cycle": status.cycle, "semantic": status.semantic, "reason": status.reason,
            "requested_vx": status.requested_vx, "requested_vy": status.requested_vy,
            "requested_omega": status.requested_omega,
            "requested_field_relative": status.requested_field_relative,
            "published_enabled": status.published_enabled,
            "published_left_x": status.published_left_x,
            "published_left_y": status.published_left_y,
            "published_right_x": status.published_right_x,
            "heartbeat": status.heartbeat,
            "cleared_axes": ",".join(status.cleared_axes),
            "command_age_s": status.command_age_s if status.command_age_s is not None else -1.0,
            "applied_known": status.applied_known,
            "receiver_gate": status.receiver_gate,
        }
        if status.applied_known:
            payload.update({
                "applied_left_x": status.applied_left_x,
                "applied_left_y": status.applied_left_y,
                "applied_right_x": status.applied_right_x,
                "applied_heartbeat": status.applied_heartbeat,
            })
        return payload

    def snapshot(self, frames, pose_estimate, motion, now: float) -> Dict[str, Any]:
        """The versioned decision record for this cycle (see decision_trace)."""
        pose = pose_estimate.pose
        unknowns: List[str] = []
        frame_records = []
        for name in self._camera_order:
            frame = frames.get(name)
            cam = self._camera_by_name[name]
            if not cam.enabled:
                continue
            if frame is None:
                if self.synthetic_observations:
                    frame_records.append({"camera": name, "synthetic": True,
                                          "source": self.synthetic_observations})
                    unknowns.append(f"camera {name}: SYNTHETIC observations, no real frame")
                else:
                    unknowns.append(f"camera {name}: no fresh frame this cycle")
                continue
            frame_records.append({
                "camera": name, "seq": frame.seq, "epoch": getattr(frame, "epoch", 0),
                "timestamp": frame.timestamp,
                "timestamp_source": getattr(frame, "timestamp_source", ""),
                "uncertainty_s": getattr(frame, "timestamp_uncertainty_s", None),
                "age_s": now - frame.timestamp,
            })
        tracks = []
        from .prediction import predict as _predict

        expire_robot = self.cfg.world_model.expire_timeout_robot_s
        for track in self.world.all_tracks:
            px, py = track.predict(now, self.cfg.world_model.max_prediction_horizon_s)
            extra = {}
            if track.kind == "robot":
                # The numbers published in Jetson/RobotTracks (prediction.py), so
                # the inspector draws what the roboRIO's veto receives.
                extra = {
                    "radius_m": getattr(track, "radius_m", None),
                    "held": track.staleness(now) > expire_robot,
                    "uncertainty": [
                        [h, *(lambda q: (q.x, q.y, q.radius_m))(_predict(track, now + h, self.cfg.prediction))]
                        for h in (0.0, 0.5, 1.0)],
                }
            tracks.append({
                **extra,
                "id": track.track_id, "kind": track.kind, "class": track.class_name,
                "role": track.role.value, "alliance": track.alliance,
                "x": track.x, "y": track.y,
                "observed_x": track.observed_x, "observed_y": track.observed_y,
                "predicted_x": px, "predicted_y": py,
                "vx": track.vx, "vy": track.vy, "velocity_valid": track.velocity_valid,
                "age_s": track.staleness(now), "last_seen": track.last_seen,
                "hits": track.hit_count, "confidence": track.confidence,
                "freshness": self.world.freshness(track, now).value,
                "confirmed": track.hit_count >= self.cfg.world_model.min_hits_to_confirm,
                "last_frame": list(track.last_frame),
            })
        if not pose_estimate.valid:
            unknowns.append(f"pose invalid: {pose_estimate.invalid_reason}")
        if self.alliance is Alliance.UNKNOWN:
            unknowns.append("alliance unknown: robot roles are unknown (all are obstacles)")
        if any(c.enabled and c.is_mono for c in self.cfg.cameras):
            unknowns.append("mono camera: robot alliance cannot be observed")
        if self.synthetic_observations:
            unknowns.append("detector bypassed: SYNTHETIC observations injected by the simulation")
        elif not self.detector.healthy():
            unknowns.append("detector unavailable: no new object evidence")
        if self.geometry is None:
            unknowns.append("no field geometry")
        elif not self.geometry.verified:
            unknowns.append(f"field geometry UNVERIFIED: {self.geometry.label}")

        navigation = dict(getattr(self.navigator, "last_decision", {}) or {})
        if not navigation:
            navigation = {
                "mode": "reactive",
                "candidates": [
                    {"key": f"pocket{i}", "kind": "fuel_pocket", "x": p.x, "y": p.y,
                     "count": p.count, "track_ids": p.track_ids, "desirability": p.score,
                     "score": p.score, "blocked": p.blocked, "selected": i == 0,
                     "rejected": "" if i == 0 else "lower_score"}
                    for i, p in enumerate(getattr(self.navigator, "last_pockets", []))
                ],
                "plan": None,
            }
            unknowns.append("reactive navigator: no planned path (straight-line approach)")
        if self.cfg.jetson_outputs.enabled and getattr(self, "_planner_trace", None):
            proposal = self._planner_trace
            navigation["proposal"] = dict(vx=proposal.vx_mps, vy=proposal.vy_mps,
                omega=proposal.omega_radps, reason=proposal.reason, hard_stop=proposal.hard_stop,
                stop_reason=proposal.stop_reason, field_relative=proposal.field_relative)
        navigation["authorization"] = dict(self._authorization)
        navigation["motion"] = {
            "vx": motion.vx_mps, "vy": motion.vy_mps, "omega": motion.omega_radps,
            "field_relative": motion.field_relative, "hard_stop": motion.hard_stop,
            "translation_inhibited": motion.translation_inhibited,
            "stop_reason": motion.stop_reason, "reason": motion.reason, "plan_id": motion.plan_id,
        }

        visibility = []
        for cam in self.cfg.cameras:
            if not cam.enabled:
                continue
            yaw = math.radians(cam.yaw_deg or 0.0)
            cx = pose.x + cam.mount_x_m * math.cos(pose.theta) - cam.mount_y_m * math.sin(pose.theta)
            cy = pose.y + cam.mount_x_m * math.sin(pose.theta) + cam.mount_y_m * math.cos(pose.theta)
            valid = pose_estimate.valid
            visibility.append({
                "camera": cam.name,
                # Robot frame (always known: the camera is bolted on).
                "mount_x": cam.mount_x_m, "mount_y": cam.mount_y_m, "yaw": yaw,
                "yaw_rad_measured": cam.yaw_deg is not None,
                # Field frame only when the pose is trusted.
                "x": cx if valid else None, "y": cy if valid else None,
                "heading": (pose.theta + yaw) if valid else None,
                "hfov_rad": math.radians(cam.horizontal_fov_deg),
                "range_m": self.cfg.ranging.max_range_m if hasattr(self.cfg.ranging, "max_range_m") else 6.0,
                "had_frame": cam.name in frames or bool(self.synthetic_observations),
                "synthetic": bool(self.synthetic_observations) and cam.name not in frames,
                "yaw_measured": cam.yaw_deg is not None,
            })
        status = self._command_status_cached(now)
        snap: Dict[str, Any] = {
            "schema": DECISION_SCHEMA, "run_id": self.run_id, "cycle": self.stats.frame_counter,
            "t": now,
            "frames": frame_records,
            "observations": list(self.observation_records),
            "pose": self._pose_record(pose_estimate, now),
            "tracks": tracks,
            "navigation": navigation,
            "command": status,
            "visibility": visibility,
            "drive_profile": self.cfg.navigation.drive_profile,
            "alliance": self.alliance.value,
            "counts": {
                "robots": len(self.world.robots(now)),
                "confirmed_opponents": len(self.world.opponents(now)),
                "teammates": len(self.world.teammates(now)),
                "fuel": len(self.world.game_pieces(now)),
            },
            "timing": {
                **getattr(self, "_cycle_cost", {}),
                "projection_drops": dict(self.projection_drops),
                "late_observations": self.world.late_observations,
                "repeated_tag_frames": self.repeated_tag_frames,
                "tag_rejections": dict(self.estimator.tag_rejections),
                "clock_resets": self.estimator.clock_resets,
                "clock_offset_s": self.estimator.clock.offset,
            "frame_corrections": self.frame_corrections_applied,
            },
            "unknowns": unknowns,
        }
        if self.sim_ground_truth is not None:
            snap["sim"] = {"evaluation_only": True, **self.sim_ground_truth()}
        return snap

    def _pose_record(self, pose_estimate, now: float) -> Dict[str, Any]:
        """The pose as the decision saw it.

        INVALID => x/y/theta are null: the estimator's placeholder numbers
        are never published as a location.  ``last_trusted`` is the most
        recent VALID pose and how old it is, so every viewer (replay, live,
        a late-joining live viewer) shows the same thing without needing
        history.  Ages are explicit: ``odometry_age_s`` is time since the
        RIO odometry timestamp last ADVANCED (Jetson clock), ``tag_age_s``
        time since the last accepted AprilTag fix.  ``estimate_time`` is when
        this estimate was computed (== the cycle time; not an age).
        """
        pose = pose_estimate.pose
        valid = bool(pose_estimate.valid)
        odom_age = self.estimator.odometry.age_s(now)
        tag_time = getattr(self.estimator, "_last_accepted_tag_time", None)
        if valid:
            # Stamp with the time of the newest EVIDENCE behind the pose, not
            # the cycle: a pose that stays valid inside the stale window is
            # built from an older odometry sample (or tag fix).
            evidence = []
            if math.isfinite(odom_age):
                evidence.append(now - odom_age)
            if tag_time is not None:
                evidence.append(tag_time)
            evidence_time = max(evidence) if evidence else now
            self._last_trusted = (pose.x, pose.y, pose.theta, evidence_time, pose_estimate.source.value, now)
        last = self._last_trusted
        return {
            "valid": valid,
            "x": pose.x if valid else None, "y": pose.y if valid else None,
            "theta": pose.theta if valid else None,
            "source": pose_estimate.source.value, "invalid_reason": pose_estimate.invalid_reason,
            "quality": pose_estimate.quality, "estimate_time": pose_estimate.timestamp,
            "odometry_age_s": odom_age if math.isfinite(odom_age) else None,
            "tag_age_s": None if tag_time is None else now - tag_time,
            # age_s = now - time of the evidence behind that pose;
            # valid_until = the last cycle the estimator called it valid.
            "recovery": dict(self.estimator.recovery.as_dict(),
                             odometry_only=self._odometry_only_pose()),
            "pose_epoch": getattr(pose_estimate, "pose_epoch", 0),
            "last_trusted": None if last is None else {
                "x": last[0], "y": last[1], "theta": last[2], "t": last[3],
                "age_s": now - last[3], "source": last[4], "valid_until": last[5]},
        }

    def _odometry_only_pose(self) -> Optional[List[float]]:
        """Where the robot would be WITHOUT any recovery reset: the latest
        odometry through the correction as it stood before the first reset.
        Shown next to the corrected pose so a shove is visible."""
        odom = self.estimator.odometry.reading
        if odom is None:
            return None
        from .localization import se2_apply, SE2, se2_compose, se2_inverse
        corr = self.estimator.correction
        for reset in reversed(self.pose_resets):
            d = reset.get("delta") or [0.0, 0.0, 0.0]
            corr = se2_compose(se2_inverse(SE2(*d)), corr)
        p = se2_apply(corr, odom.pose)
        return [round(p.x, 4), round(p.y, 4), round(p.theta, 4)]

    def _acknowledgement(self, status, feedback, allowed_lag: int) -> Dict[str, Any]:
        """What the receiver has acknowledged, relative to what we just sent.

        The receiver answers a heartbeat AFTER it arrives, so on the cycle a
        command is published the newest feedback normally echoes the
        PREVIOUS heartbeat.  That is labelled ``previous`` (this cycle's
        command is awaiting acknowledgement), not presented as the response
        to this cycle.  ``matches_published`` compares the echoed values
        with what this process published for that same heartbeat.
        """
        hb = int(status.heartbeat)
        self._published_by_heartbeat[hb] = (
            status.published_left_x, status.published_left_y, status.published_right_x)
        while len(self._published_by_heartbeat) > 64:
            self._published_by_heartbeat.popitem(last=False)
        if feedback is None:
            return {"status": "none", "published_heartbeat": hb,
                    "text": "no receiver feedback"}
        try:
            echoed = int(feedback.get("applied_heartbeat", -1))
        except (TypeError, ValueError):
            echoed = -1
        lag = hb - echoed
        sent = self._published_by_heartbeat.get(echoed)
        matches = None
        if sent is not None and status.applied_known:
            got = (status.applied_left_x, status.applied_left_y, status.applied_right_x)
            matches = all(abs(a - b) <= 1e-3 for a, b in zip(sent, got))
        if not status.applied_known:
            state, text = "stale", f"stale feedback (echoes heartbeat {echoed}, {lag} behind)"
        elif lag == 0:
            state, text = "acknowledged", f"acknowledged heartbeat {hb}"
        else:
            state, text = "previous", (f"awaiting acknowledgement of {hb}; "
                                       f"latest feedback is for {echoed} ({lag} cycle(s) earlier)")
        return {"status": state, "published_heartbeat": hb, "echoed_heartbeat": echoed,
                "lag_cycles": lag, "allowed_lag_cycles": allowed_lag,
                "matches_published": matches, "gate": str(feedback.get("gate", "")),
                "published_for_echoed": None if sent is None else list(sent), "text": text}

    def _measured_motion(self, now: float) -> Optional[Dict[str, Any]]:
        """Robot-frame velocity from two distinct RIO odometry samples.

        This is what the robot's own odometry reports (encoders / gyro),
        differenced on the RIO's clock.  It is not ground truth, and it is
        absent when odometry is not advancing.
        """
        est = self.estimator.last_estimate
        if est.speeds_robot is not None:
            vx, vy, omega = est.speeds_robot
            return {"vx": vx, "vy": vy, "omega": omega,
                    "source": "DriveState/Speeds, robot-relative (team odometry, not ground truth)",
                    "sample_dt_s": None, "sample_age_s": self.estimator.odometry.age_s(now)}
        if len(self._odom_samples) < 2 or not self.estimator.odometry.is_fresh(now):
            # Not advancing: there is no current measurement (never repeat
            # the last velocity as if it were still being measured).
            return None
        (p0, t0), (p1, t1) = self._odom_samples
        dt = t1 - t0
        if not (0.0 < dt < 0.5):
            return None
        dx, dy = (p1.x - p0.x) / dt, (p1.y - p0.y) / dt
        c, s_ = math.cos(p1.theta), math.sin(p1.theta)
        return {"vx": c * dx + s_ * dy, "vy": -s_ * dx + c * dy,
                "omega": math.atan2(math.sin(p1.theta - p0.theta), math.cos(p1.theta - p0.theta)) / dt,
                "source": "roboRIO odometry (not ground truth)", "sample_dt_s": dt,
                "sample_age_s": self.estimator.odometry.age_s(now)}

    def _command_status_cached(self, now: float) -> Dict[str, Any]:
        status = self.controller.last_status
        return {
            "semantic": status.semantic, "reason": status.reason,
            "requested": {"vx": status.requested_vx, "vy": status.requested_vy,
                          "omega": status.requested_omega,
                          "field_relative": status.requested_field_relative},
            "published": {"enabled": status.published_enabled, "left_x": status.published_left_x,
                          "left_y": status.published_left_y, "right_x": status.published_right_x,
                          "heartbeat": status.heartbeat},
            "cleared_axes": list(status.cleared_axes),
            "command_age_s": status.command_age_s,
            "applied": ({"left_x": status.applied_left_x, "left_y": status.applied_left_y,
                         "right_x": status.applied_right_x, "heartbeat": status.applied_heartbeat}
                        if status.applied_known else None),
            "receiver_gate": status.receiver_gate,
            # applied above is ONLY ever the newest acknowledged heartbeat;
            # ack says whether that is this cycle's command or an earlier one.
            "ack": dict(self._ack),
            "measured": self._measured_motion(now),
        }

    def _trace(self, frames, pose_estimate, motion, now: float) -> None:
        if pose_estimate.valid:
            pose = pose_estimate.pose
            self.trail.append((pose.x, pose.y, pose.theta, now))
        snap = self.snapshot(frames, pose_estimate, motion, now)
        self.last_snapshot = snap
        if self.recorder is not None:
            # The log carries each cycle's pose once; the trail is rebuilt
            # from them on replay rather than repeated in every record.
            self.recorder.submit(snap)
        every = max(1, self.cfg.logging.viz_publish_every_n)
        if self.viz is not None and self.stats.frame_counter % every == 0:
            # The live display gets the recent trail (AdvantageScope cannot
            # rebuild it).  A shallow copy: the logged record is unchanged.
            self.viz.offer(dict(snap, trail=[list(p[:3]) for p in self.trail]))

    # -- diagnostics -------------------------------------------------------

    def _log_camera_health(self) -> None:
        for name, health in self.cameras.health().items():
            # "recovered" only reads correctly the second time a camera comes
            # up; the first time it is simply starting.
            first_time = name not in self._cameras_seen_healthy
            if health.healthy:
                self._cameras_seen_healthy.add(name)
            self._states.log(
                f"camera:{name}", health.healthy,
                f"camera {name} {'streaming' if first_time else 'RECOVERED'} "
                f"({health.frames_captured} frames)",
                f"camera {name} UNHEALTHY (opened={health.opened} "
                f"age={health.last_frame_age_s:.2f}s {health.last_error})",
            )

    def _update_loop_stats(self, now: float) -> None:
        self._loop_times.append(now)
        cutoff = now - 2.0
        while self._loop_times and self._loop_times[0] < cutoff:
            self._loop_times.pop(0)
        if len(self._loop_times) >= 2:
            span = self._loop_times[-1] - self._loop_times[0]
            self.stats.loop_fps = (len(self._loop_times) - 1) / span if span > 0 else 0.0

    def _periodic_status(self, now: float, pose_estimate, motion) -> None:
        if now - self._last_status_log < self.cfg.logging.status_period_s:
            return
        self._last_status_log = now
        health = self.cameras.health()
        cameras = " ".join(
            f"{name}={'ok' if h.healthy else 'BAD'}@{h.fps:.0f}"
            f"/{self.scheduler.stats_for(name).fps(now):.0f}"
            for name, h in health.items()
        )
        detector = self.detector.health()
        logger.info(
            "status loop=%.1ffps cam(capture/infer)=%s det=%s@%.0fms alliance=%s "
            "pose=%s(%s) fuel=%d opp=%d skipped=%d stale=%d latency=%.0fms nav=%s",
            self.stats.loop_fps, cameras,
            "ok" if detector.healthy else "DOWN", self.stats.detector_latency_ms,
            self.alliance.value,
            "VALID" if pose_estimate.valid else "INVALID", pose_estimate.source.value,
            len(self.world.game_pieces(now)), len(self.world.opponents(now)),
            self.stats.frames_skipped, self.stats.stale_results_dropped,
            self.stats.perception_latency_ms, motion.reason,
        )


def frame_latencies_ms(frames, cameras, wall_now: float):
    """Age of the oldest frame used this cycle, split by what it fed (L3).

    Returns ``(detection_ms, apriltag_ms)``; each is None when no frame of
    that kind was used.  A camera that does both counts for both.
    """
    roles = {c.name: c for c in cameras}
    det, tag = [], []
    for name, frame in frames.items():
        cam = roles.get(name)
        if cam is None:
            continue
        age = max(0.0, (wall_now - frame.timestamp) * 1000.0)
        if getattr(cam, "use_for_objects", True):
            det.append(age)
        if getattr(cam, "use_for_apriltags", False):
            tag.append(age)
    return (max(det) if det else None, max(tag) if tag else None)


def fuel_in_robot_box(fuel: Detection, robots: Sequence[Detection], margin_px: float) -> bool:
    """Round-1 H7: is this fuel box inside or above a robot box?

    Fuel on the carpet in front of a robot appears BELOW the robot's bumper
    bottom in the image.  Fuel whose box centre is over the robot box and
    whose bottom edge is above the robot's bottom edge is in its hopper or
    in the air over it: its ground-plane range would be wrong.
    """
    cx = 0.5 * (fuel.x1 + fuel.x2)
    for r in robots:
        if r.x1 - margin_px <= cx <= r.x2 + margin_px and fuel.y2 < r.y2 - margin_px:
            return True
    return False


#: Robot-centre models that place the centre behind the visible surface and
#: size the obstacle for every orientation.
FOOTPRINT_MODELS = ("footprint", "box_fit")


def other_robot_half_side(cfg) -> float:
    """The ASSUMED half side of other robots (one source of truth)."""
    half = cfg.ranging.other_robot_half_side_m
    if half is None:
        half = cfg.navigation.opponent_radius_m / math.sqrt(2.0)
    return float(half)


def robot_track_rows(tracks, now: float, cfg, default_radius: float):
    """Jetson/RobotTracks rows: last observed centre, velocity, age at ``now``
    and the prediction uncertainty at that age (prediction.py)."""
    from .goal_output import RobotTrackRow
    from .prediction import prediction_radius

    rows = []
    for t in tracks:
        age = max(0.0, now - t.last_seen)
        sigma = getattr(t, "velocity_sigma", math.inf) if t.velocity_valid else math.inf
        rows.append(RobotTrackRow(
            track_id=int(t.track_id), x=t.x, y=t.y, vx=t.vx, vy=t.vy,
            radius_m=getattr(t, "radius_m", None) or default_radius, age_s=age,
            sigma_m=prediction_radius(age, sigma, cfg.prediction),
            velocity_valid=bool(t.velocity_valid), partial=bool(getattr(t, "partial", False))))
    return rows


def own_front_extent(cfg) -> float:
    """Distance from our robot centre to our front bumper (robot frame +x)."""
    nav = cfg.navigation
    if nav.own_half_length_m is not None:
        return float(nav.own_half_length_m)
    return float(nav.own_robot_radius_m) / math.sqrt(2.0)


def robot_obstacle_radius(cfg) -> float:
    """Occupancy radius of a robot track whose extent is unknown."""
    from .robot_footprint import enclosing_radius

    if cfg.ranging.robot_center_model in FOOTPRINT_MODELS:
        return max(cfg.navigation.opponent_radius_m, enclosing_radius(other_robot_half_side(cfg)))
    return cfg.navigation.opponent_radius_m


def robot_footprint_from_range(detection: Detection, hit, cam, half_side: float,
                               ranging=None, contact_height=None, own_front_m=None):
    """Centre + occupancy of a robot from its ranged VISIBLE point (audit M8).

    A box cut by the image edge is anchored on its unclipped side, which is a
    true edge of the robot (needs ``ranging`` for the ray; without it the
    visible point is kept with the wide partial extent).
    """
    from .robot_footprint import estimate_center, estimate_center_from_edge

    margin = 1.0 if ranging is None else max(1.0, float(ranging.robot_clip_margin_px))
    left_cut = detection.x1 <= margin
    right_cut = detection.x2 >= cam.width - margin
    if left_cut != right_cut and ranging is not None and getattr(hit, "edge", "bottom") == "bottom":
        from .geometry import ground_intersection
        plane = ranging.ground_plane_z_m if contact_height is None else contact_height
        edge_px = detection.x2 if left_cut else detection.x1
        edge = ground_intersection(edge_px, detection.y2, cam, plane, ranging.min_ray_descent)
        if edge is not None:
            return estimate_center_from_edge(float(edge[0]), float(edge[1]), cam.mount_x_m,
                                             cam.mount_y_m, half_side, toward_left=left_cut)
    bounded = getattr(hit, "edge", "bottom") == "frame_bottom"
    if bounded and own_front_m is not None:
        from .robot_footprint import bounded_center
        return bounded_center(hit.x_robot_m, hit.y_robot_m, cam.mount_x_m, cam.mount_y_m,
                              half_side, own_front_m)
    estimate = estimate_center(hit.x_robot_m, hit.y_robot_m, cam.mount_x_m, cam.mount_y_m,
                               half_side, partial=left_cut or right_cut or bounded)
    if (ranging is not None and ranging.robot_center_model == "box_fit" and not estimate.partial
            and getattr(hit, "edge", "bottom") == "bottom"):
        from dataclasses import replace as _replace
        from .robot_box_fit import fit_robot_center

        bottom = ranging.ground_plane_z_m if contact_height is None else contact_height
        fit = fit_robot_center((detection.x1, detection.y1, detection.x2, detection.y2), cam,
                               half_side, bottom, ranging.robot_bumper_top_m,
                               (estimate.center_x_m, estimate.center_y_m),
                               max_rms_px=ranging.robot_box_fit_max_rms_px,
                               max_shift_m=ranging.robot_box_fit_max_shift_m)
        if fit is not None:
            # Centre only: the occupancy radius still covers every orientation.
            estimate = _replace(estimate, center_x_m=fit[0], center_y_m=fit[1])
    return estimate


def footprint_fields(fp) -> dict:
    """RobotObservation keyword overrides for a footprint estimate."""
    if fp is None:
        return {}
    return dict(x_robot_m=fp.center_x_m, y_robot_m=fp.center_y_m,
                range_m=math.hypot(fp.center_x_m, fp.center_y_m),
                bearing_rad=math.atan2(fp.center_y_m, fp.center_x_m),
                visible_x_robot_m=fp.visible_x_m, visible_y_robot_m=fp.visible_y_m,
                extent_radius_m=fp.extent_radius_m, partial=fp.partial)


def visible_field_fields(observation, pose) -> dict:
    """FieldObservation keyword additions: visible point and extent."""
    vx, vy = getattr(observation, "visible_x_robot_m", None), getattr(observation, "visible_y_robot_m", None)
    out = {"extent_radius_m": getattr(observation, "extent_radius_m", None),
           "partial": bool(getattr(observation, "partial", False))}
    if vx is not None and vy is not None:
        out["visible_x_field_m"], out["visible_y_field_m"] = robot_to_field(vx, vy, pose.x, pose.y, pose.theta)
    return out


def _range_one(detection: Detection, cam, ranging, known_width, contact_height=None):
    """Range one detection.  Module level so the call site stays readable."""
    from .geometry import estimate_ground_object

    hit = estimate_ground_object(detection.bbox, cam, ranging, known_width, contact_height)
    # Legacy near-face model only.  The footprint model (default) applies its
    # own along-ray offset afterwards in _range_detections.
    offset = ranging.robot_face_to_center_m if ranging.robot_center_model == "near_face" else None
    if (hit.valid and detection.class_name != CLASS_FUEL and offset
            and contact_height is not None and detection.x1 > 1 and detection.x2 < cam.width-1):
        dx, dy = hit.x_robot_m-cam.mount_x_m, hit.y_robot_m-cam.mount_y_m
        k = offset / max(math.hypot(dx, dy), 1e-6)
        hit.x_robot_m += dx*k
        hit.y_robot_m += dy*k
        hit.range_m = math.hypot(hit.x_robot_m, hit.y_robot_m)
        hit.bearing_rad = math.atan2(hit.y_robot_m, hit.x_robot_m)
    return hit


__all__ = ["PerceptionApp"]
