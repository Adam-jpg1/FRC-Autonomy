"""NetworkTables 4 client: subscriptions, publications, and a simulator.

Everything that talks to the roboRIO goes through this module, so the
rest of the system can be tested without a robot on the bench.

SUBSCRIBED (published by the roboRIO)::

    FMSInfo/IsRedAlliance     boolean
    Odometry/robot_x          double, meters, blue-origin field frame
    Odometry/robot_y          double, meters, blue-origin field frame
    Odometry/robot_theta      double, radians, CCW from field +X
    Odometry/timestamp        double, the RIO's own clock

PUBLISHED (consumed by the roboRIO / dashboard) -- see
:meth:`NetworkTablesIO.publish_perception` for the full contract.

FRESHNESS
---------
This module reports what the table currently holds; it does NOT decide
whether that is fresh.  Odometry freshness is decided in
``localization.py`` by watching ``Odometry/timestamp`` advance, because
NT will happily serve the last value forever after the publisher dies.
Alliance data is the one exception handled here: the FMS value genuinely
does stop changing, so it is aged from the time it was last SEEN TO
CHANGE plus a generous timeout.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import ipc
from .config import NetworkTablesConfig
from .nt_time import ClockOffsetTracker, measure_offset_us
from .types import ControllerState, Pose2d, PoseSample

logger = logging.getLogger(__name__)


# ===========================================================================
# NetworkTables availability  (ntcore is OPTIONAL)
# ===========================================================================
#
# WHY THIS IS OPTIONAL
#   On JetPack 6.2 / Python 3.10, robotpy currently ships no cp310 wheel for
#   `pyntcore`, and building from source fails on robotpy-wpiutil. Blocking
#   the whole perception pipeline on that would be wrong: cameras,
#   detection, ranging, AprilTags, localization, the world model and
#   navigation have nothing to do with NetworkTables.
#
#   So when ntcore is missing, NT degrades to a NO-OP. Everything upstream
#   still runs and still logs; nothing is transmitted and nothing is read.
#   The consequence to be aware of: with no NT there is no roboRIO
#   odometry, so the pose cannot become valid and navigation correctly
#   suppresses translation. Use `run.py --sim-nt` to exercise the full
#   chain with simulated odometry.
#
# TO RE-ENABLE LATER
#   Once robotpy has a wheel for your Python version:
#       pip install pyntcore
#       python3 -c "import ntcore; print(ntcore.__file__)"
#   Nothing in this file needs editing. NT_AVAILABLE flips to True by
#   itself and every guard below becomes a pass-through.
#
# The import is wrapped rather than deferred so the flag is a single,
# inspectable fact instead of a side effect of a failed call.
try:
    import ntcore  # type: ignore[import-not-found]

    NT_AVAILABLE = True
    NT_IMPORT_ERROR = ""
except Exception as _nt_import_exc:  # noqa: BLE001 - a half-built native wheel
    # can raise ImportError, OSError, or something from the .so loader.
    ntcore = None  # type: ignore[assignment]
    NT_AVAILABLE = False
    NT_IMPORT_ERROR = f"{type(_nt_import_exc).__name__}: {_nt_import_exc}"

#: Set once the "NT is disabled" warning has been emitted, so a process
#: that builds several backends still logs it exactly once.
_WARNED_UNAVAILABLE = False


def nt_status() -> str:
    """One-line description of NetworkTables availability, for diagnostics."""
    if NT_AVAILABLE:
        return "ntcore available"
    return f"ntcore UNAVAILABLE ({NT_IMPORT_ERROR}); NetworkTables disabled"


def warn_nt_unavailable() -> None:
    """Log the single clear warning explaining the degraded mode."""
    global _WARNED_UNAVAILABLE
    if _WARNED_UNAVAILABLE:
        return
    _WARNED_UNAVAILABLE = True
    logger.warning(
        "NETWORKTABLES DISABLED: %s. The perception pipeline continues to run "
        "(cameras, detection, ranging, AprilTags, localization, world model, "
        "navigation) but NOTHING is published to or read from the roboRIO. "
        "With no odometry the pose stays INVALID and navigation suppresses "
        "translation, which is the safe behavior. Re-enable with "
        "`pip install pyntcore` once robotpy has a wheel for this Python; no "
        "code change is needed. For a full-chain test without a roboRIO use "
        "`python run.py --sim-nt`.",
        NT_IMPORT_ERROR or "ntcore not importable",
    )


class NTBackend:
    """Interface implemented by the real client and by the simulator."""

    @property
    def connected(self) -> bool:
        raise NotImplementedError

    def connect(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def read_is_red_alliance(self) -> Optional[bool]:
        """Raw ``FMSInfo/IsRedAlliance``; ``None`` when unknown or stale."""
        raise NotImplementedError

    def read_odometry(self) -> Optional[Tuple[float, float, float, float]]:
        """``(x, y, theta, rio_timestamp)`` or ``None`` if not published.

        LEGACY four-topic ``Odometry/*`` read (``legacy_odometry_topics``).
        New backends deliver :meth:`read_pose_samples` instead."""
        raise NotImplementedError

    def read_pose_samples(self) -> List[PoseSample]:
        """Every robot pose sample received since the last call, oldest
        first, each stamped in Jetson ``time.monotonic()`` seconds.
        Default: none (backends that only speak the legacy topics)."""
        return []

    def read_execution(self):
        return None

    def read_sim_truth(self) -> Any:
        """SIMULATION ONLY: the newest simulator ground truth (a
        ``sim_camera.SimTruth``) for the sim camera, or None.  None unless
        ``read_sim_truth`` is enabled.  Must not call into the network
        stack: the sim camera thread calls it concurrently with the loop."""
        return None

    @property
    def delivers_pose_samples(self) -> bool:
        """True when this backend reads the team pose stream
        (:meth:`read_pose_samples`) instead of legacy ``Odometry/*``."""
        return False

    def publish_perception(self, payload: Dict[str, Any]) -> None:
        raise NotImplementedError

    def publish_controller(self, state: ControllerState) -> None:
        raise NotImplementedError

    # -- additive tables (new in v2; existing tables/keys are unchanged) ---

    def publish_table(self, table: str, payload: Dict[str, Any]) -> None:
        """Publish to an auxiliary table (``VirtualControllerStatus``,
        ``Perception/viz``...).  Default: no-op, so third-party backends
        written against v1 keep working."""
        return None

    def read_receiver_feedback(self) -> Optional[Dict[str, Any]]:
        """The roboRIO receiver's ``VirtualControllerFeedback`` table, or
        ``None`` when no receiver publishes it.  Only this may be shown as
        an APPLIED command."""
        return None

    def publish_jetson_outputs(self, payload: Dict[str, Any], cfg: Any) -> None:
        """K10: ``Jetson/*`` goal topics for the team's robot code.
        ``payload`` is :meth:`GoalOutput.as_payload`; ``cfg`` the
        :class:`JetsonOutputConfig` naming the topics.  Default: no-op."""
        return None


#: WPILib struct schemas (wpimath), registered so AdvantageScope and
#: ``StructSubscriber<Pose2d>`` can decode ``Jetson/Goal``.
POSE2D_SCHEMAS = (
    ("struct:Translation2d", "double x;double y"),
    ("struct:Rotation2d", "double value"),
    ("struct:Pose2d", "Translation2d translation;Rotation2d rotation"),
)


def jetson_output_topics(cfg: Any) -> Dict[str, str]:
    return {
        "goal": nt_topic_name(cfg.topic_goal),
        "goal_valid": nt_topic_name(cfg.topic_goal_valid),
        "speed_limit": nt_topic_name(cfg.topic_speed_limit),
        "goal_reason": nt_topic_name(cfg.topic_goal_reason),
        "heartbeat": nt_topic_name(cfg.topic_heartbeat),
        "robots": nt_topic_name(cfg.topic_robots),
        **({"robot_tracks": nt_topic_name(cfg.topic_robot_tracks)}
           if getattr(cfg, "publish_robot_tracks", False) else {}),
        **({"motion": nt_topic_name(cfg.topic_motion)} if getattr(cfg, "motion_reference", False) else {}),
    }


def jetson_outputs_message(payload: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """The JSON-safe form sent to the bridge (the struct is re-encoded there)."""
    goal = payload.get("goal") or [math.nan, math.nan, math.nan]
    return {
        "topics": jetson_output_topics(cfg),
        "created_at": time.monotonic(),
        **({"trace": payload["trace"]} if "trace" in payload else {}),
        "goal": [None if not math.isfinite(float(v)) else float(v) for v in goal],
        "speed_limit_mps": float(payload.get("speed_limit_mps", 0.0)),
        "goal_valid": bool(payload.get("goal_valid", False)),
        "goal_reason": str(payload.get("goal_reason", "")),
        "heartbeat": int(payload.get("heartbeat", 0)),
        "robots": [float(v) for v in payload.get("robots", [])],
        **({"robot_tracks": [float(v) for v in payload["robot_tracks"]]}
           if getattr(cfg, "publish_robot_tracks", False) and "robot_tracks" in payload else {}),
        **({"motion": [float(v) for v in payload["motion"]]}
           if getattr(cfg, "motion_reference", False) and "motion" in payload else {}),
    }


def nt_topic_name(name: str) -> str:
    """The absolute NT4 topic name for a configured name.

    Robot code publishes through ``inst.getTable("DriveState")``, which
    names topics "/DriveState/Pose".  NT4 names are literal strings, so
    "DriveState/Pose" without the slash is a different topic that nobody
    publishes.  Config may be written either way.
    """
    return "/" + name.lstrip("/")


#: Auxiliary tables published by v2 (all additive).
STATUS_TABLE = "VirtualControllerStatus"
FEEDBACK_TABLE = "VirtualControllerFeedback"
VIZ_TABLE = "Perception/viz"


def build_perception_payload(
    *,
    balls_field_x: Sequence[float],
    balls_field_y: Sequence[float],
    balls_field_vx: Sequence[float],
    balls_field_vy: Sequence[float],
    opponents_field_x: Sequence[float],
    opponents_field_y: Sequence[float],
    opponents_field_vx: Sequence[float],
    opponents_field_vy: Sequence[float],
    robot_x: float,
    robot_y: float,
    robot_theta: float,
    pose_valid: bool,
    pose_invalid_reason: str,
    frame_counter: int,
    camera_health: Sequence[Tuple[bool, float, float, int]],
    model_loaded: bool,
    detector_healthy: bool,
    detector_classes_ok: bool,
    detector_error: str,
    detector_latency_ms: float,
    preprocess_ms: float,
    detector_recovery_attempts: int = 0,
    detection_frame_latency_ms: Optional[float] = None,
    apriltag_frame_latency_ms: Optional[float] = None,
    postprocess_ms: float,
    frames_skipped: int,
    stale_frames_dropped: int,
    stale_results_dropped: int,
    odometry_fresh: bool,
    tag_pose_available: bool,
    tag_count: int,
    localization_source: str,
    localization_quality: float,
    translation_disagreement_m: float,
    heading_disagreement_deg: float,
    loop_fps: float,
    perception_latency_ms: float,
    inference_ms: float,
    apriltag_ms: float,
    nav_reason: str,
    nav_vx: float,
    nav_vy: float,
    nav_omega: float,
    nav_target_x: float,
    nav_target_y: float,
    nav_has_target: bool,
    virtual_controller_enabled: bool,
) -> Dict[str, Any]:
    """Assemble the ``Perception`` table payload.

    Kept as a pure function so the exact contract is visible in one place
    and testable without a NetworkTables server.  The required keys from
    the system contract are listed first; the rest are diagnostics.
    ``camera_health`` is indexed by position in ``config.cameras``, which
    is what ``camera_0_*`` / ``camera_1_*`` refer to.  Each entry is
    ``(healthy, capture_fps, inference_fps, frames_skipped)``: capture rate
    and inference rate are separate numbers because with one GPU and two
    cameras they are expected to differ, and conflating them hides whether
    capture or inference is the bottleneck.
    """
    payload: Dict[str, Any] = {
        # -- required contract keys ----------------------------------------
        "balls_field_x": list(balls_field_x),
        "balls_field_y": list(balls_field_y),
        "opponents_field_x": list(opponents_field_x),
        "opponents_field_y": list(opponents_field_y),
        "robot_x": float(robot_x),
        "robot_y": float(robot_y),
        "robot_theta": float(robot_theta),
        "pose_valid": bool(pose_valid),
        "frame_counter": int(frame_counter),
        "ball_count": len(balls_field_x),
        "opponent_count": len(opponents_field_x),
        # -- diagnostics ---------------------------------------------------
        "balls_field_vx": list(balls_field_vx),
        "balls_field_vy": list(balls_field_vy),
        "opponents_field_vx": list(opponents_field_vx),
        "opponents_field_vy": list(opponents_field_vy),
        "pose_invalid_reason": pose_invalid_reason,
        "model_loaded": bool(model_loaded),
        "odometry_fresh": bool(odometry_fresh),
        "tag_pose_available": bool(tag_pose_available),
        "tag_count": int(tag_count),
        "localization_source": localization_source,
        "localization_quality": float(localization_quality),
        "translation_disagreement_m": float(translation_disagreement_m),
        "heading_disagreement_deg": float(heading_disagreement_deg),
        "loop_fps": float(loop_fps),
        "perception_latency_ms": float(perception_latency_ms),
        # Round-1 L3 (additive): the same age split by frame kind.  -1 when
        # no frame of that kind was used this cycle (e.g. no Jetson tag
        # cameras because the team's PhotonVision owns them).
        "detection_frame_latency_ms": -1.0 if detection_frame_latency_ms is None else float(detection_frame_latency_ms),
        "apriltag_frame_latency_ms": -1.0 if apriltag_frame_latency_ms is None else float(apriltag_frame_latency_ms),
        "inference_ms": float(inference_ms),
        "apriltag_ms": float(apriltag_ms),
        "detector_healthy": bool(detector_healthy),
        "detector_classes_ok": bool(detector_classes_ok),
        "detector_error": detector_error,
        "detector_latency_ms": float(detector_latency_ms),
        # Round-1 C8 (additive): probes let through while the detector was unhealthy.
        "detector_recovery_attempts": int(detector_recovery_attempts),
        "preprocess_ms": float(preprocess_ms),
        "postprocess_ms": float(postprocess_ms),
        "frames_skipped": int(frames_skipped),
        "stale_frames_dropped": int(stale_frames_dropped),
        "stale_results_dropped": int(stale_results_dropped),
        "nav_reason": nav_reason,
        "nav_vx_mps": float(nav_vx),
        "nav_vy_mps": float(nav_vy),
        "nav_omega_radps": float(nav_omega),
        "nav_target_x": float(nav_target_x),
        "nav_target_y": float(nav_target_y),
        "nav_has_target": bool(nav_has_target),
        "virtual_controller_enabled": bool(virtual_controller_enabled),
    }
    for index, entry in enumerate(camera_health):
        healthy, capture_fps, inference_fps, skipped = entry
        payload[f"camera_{index}_healthy"] = bool(healthy)
        payload[f"camera_{index}_fps"] = float(capture_fps)
        payload[f"camera_{index}_inference_fps"] = float(inference_fps)
        payload[f"camera_{index}_frames_skipped"] = int(skipped)
    return payload


#: The keys the roboRIO contract guarantees.  ``run.py --check`` and the
#: unit tests assert that every one of these is present in every payload.
REQUIRED_PERCEPTION_KEYS: Tuple[str, ...] = (
    "balls_field_x",
    "balls_field_y",
    "opponents_field_x",
    "opponents_field_y",
    "robot_x",
    "robot_y",
    "robot_theta",
    "pose_valid",
    "frame_counter",
    "ball_count",
    "opponent_count",
)


class NetworkTablesIO(NTBackend):
    """Real NT4 client, built on ``ntcore`` (robotpy)."""

    def __init__(self, cfg: NetworkTablesConfig) -> None:
        self.cfg = cfg
        self._instance: Any = None
        self._perception_table: Any = None
        self._controller_table: Any = None
        self._publishers: Dict[str, Any] = {}
        self._subscribers: Dict[str, Any] = {}
        self.load_error: str = ""
        self._last_connected: Optional[bool] = None
        self._alliance_value: Optional[bool] = None
        self._alliance_changed_at: float = 0.0
        self._aux_tables: Dict[str, Any] = {}
        #: ntcore time base (us) -> Jetson monotonic.  Never assume a shared epoch.
        self.clock_offset = ClockOffsetTracker(cfg.clock_drift_alarm_us)
        self._offset_logged_alarm = False
        self._team_reader: Any = None

    # -- lifecycle ---------------------------------------------------------

    @property
    def _live(self) -> bool:
        """True only when ntcore imported AND the client actually started.

        Every read and write below is guarded on this, so "NT missing"
        produces no-ops by INTENT rather than as a side effect of some
        other attribute happening to be None.
        """
        return NT_AVAILABLE and self._instance is not None

    @property
    def available(self) -> bool:
        """Whether NetworkTables support is compiled in at all."""
        return NT_AVAILABLE

    @property
    def connected(self) -> bool:
        if not self._live:
            return False
        try:
            return bool(self._instance.isConnected())
        except Exception:  # noqa: BLE001 - never let a status check throw
            return False

    def connect(self) -> None:
        """Start the NT4 client.  Never raises; sets ``load_error`` instead.

        ``ntcore`` reconnects on its own, so there is no retry loop here;
        the application simply keeps publishing and the values land once
        the link comes back.
        """
        if not NT_AVAILABLE:
            # No ntcore: stay un-started. Every method below is guarded on
            # self._live, so the whole backend becomes a no-op.
            self.load_error = nt_status()
            warn_nt_unavailable()
            return

        try:
            instance = ntcore.NetworkTableInstance.getDefault()
            instance.startClient4(self.cfg.client_identity)
            if self.cfg.server_override:
                instance.setServer(self.cfg.server_override)
                logger.info("networktables: connecting to %s", self.cfg.server_override)
            else:
                instance.setServerTeam(self.cfg.team_number)
                logger.info(
                    "networktables: connecting to team %d roboRIO", self.cfg.team_number
                )
            self._instance = instance
            self._perception_table = instance.getTable(self.cfg.perception_table)
            self._controller_table = instance.getTable("VirtualController")

            fms = instance.getTable(self.cfg.fms_table)
            self._subscribers["is_red"] = fms.getBooleanTopic(
                self.cfg.key_is_red_alliance
            ).subscribe(False)
            if self.cfg.legacy_odometry_topics:
                logger.warning("networktables: reading LEGACY Odometry/* topics "
                               "(networktables.legacy_odometry_topics=True)")
                odometry = instance.getTable("Odometry")
                for key in ("robot_x", "robot_y", "robot_theta", "timestamp"):
                    self._subscribers[key] = odometry.getDoubleTopic(key).subscribe(math.nan)
            else:
                from .team_topics import TeamPoseReader

                self.measure_clock_offset(force=True)
                self._team_reader = TeamPoseReader(ntcore, instance, self.cfg, self.clock_offset)
                logger.info("networktables: reading the team pose from %s (%s)",
                            self.cfg.topic_pose, "struct:Pose2d")
            feedback = instance.getTable(FEEDBACK_TABLE)
            self._execution = instance.getDoubleArrayTopic("/SmartDashboard/JetsonDrive/Execution").subscribe(
                [], ntcore.PubSubOptions(periodic=0.02))
            self._feedback_subs = {
                "gate": feedback.getStringTopic("gate").subscribe(""),
                "source": feedback.getStringTopic("source").subscribe(""),
                "applied_left_x": feedback.getDoubleTopic("applied_left_x").subscribe(math.nan),
                "applied_left_y": feedback.getDoubleTopic("applied_left_y").subscribe(math.nan),
                "applied_right_x": feedback.getDoubleTopic("applied_right_x").subscribe(math.nan),
                "applied_heartbeat": feedback.getIntegerTopic("applied_heartbeat").subscribe(-1),
                "rio_time": feedback.getDoubleTopic("rio_time").subscribe(math.nan),
            }
        except Exception as exc:  # noqa: BLE001 - NT startup must not kill the app
            self.load_error = f"NetworkTables startup failed: {exc}"
            logger.exception("networktables: %s", self.load_error)
            self._instance = None

    def close(self) -> None:
        if not self._live:  # NT disabled: nothing was ever opened
            return
        try:
            if getattr(self,"_execution",None) is not None:
                self._execution.close()
                self._execution = None
            if self._team_reader is not None:
                self._team_reader.close()
                self._team_reader = None
            for publisher in self._publishers.values():
                publisher.close()
            for subscriber in self._subscribers.values():
                subscriber.close()
            self._instance.stopClient()
        except Exception as exc:  # noqa: BLE001 - shutdown is best effort
            logger.warning("networktables: unclean shutdown: %s", exc)
        finally:
            self._publishers.clear()
            self._subscribers.clear()
            self._instance = None

    def measure_clock_offset(self, force: bool = False) -> None:
        """Re-measure ``ntcore._now() - monotonic`` every
        ``clock_offset_period_s`` (best of 10 back-to-back reads)."""
        if not NT_AVAILABLE:
            return
        now = time.monotonic()
        last = self.clock_offset.measured_at
        if not force and last is not None and now - last < self.cfg.clock_offset_period_s:
            return
        offset, gap = measure_offset_us(ntcore._now, time.monotonic, samples=10)
        self.clock_offset.update(offset, gap, now)
        if self.clock_offset.measurements == 1:
            logger.info("networktables: clock offset ntcore-monotonic = %.0f us (read gap %.1f us)",
                        offset, gap)
        if self.clock_offset.drift_alarm and not self._offset_logged_alarm:
            self._offset_logged_alarm = True
            logger.error("networktables: ntcore/monotonic offset DRIFTED %.0f us (> %.0f us); "
                         "pose timestamps may be off by that much",
                         self.clock_offset.max_drift_us, self.cfg.clock_drift_alarm_us)

    def time_status(self) -> Dict[str, Any]:
        out = {"clock_" + k: v for k, v in self.clock_offset.as_dict().items()}
        reader = self._team_reader
        if reader is not None:
            out.update(pose_rate_hz=reader.rate_hz(), pose_samples_read=reader.samples_read,
                       pose_decode_errors=reader.decode_errors,
                       pose_unaligned_dropped=reader.unaligned_dropped,
                       ctre_timestamp_s=reader.ctre_timestamp())
        return out

    def poll_connection(self) -> bool:
        """Log connect/disconnect transitions.  Returns the current state."""
        if not NT_AVAILABLE:
            return False  # NT disabled: no link to report transitions for
        if self._live:
            self.measure_clock_offset()
        state = self.connected
        if state != self._last_connected:
            if self._team_reader is not None:
                self._team_reader.discard_samples()
            if state:
                logger.info("networktables: CONNECTED")
            elif self._last_connected is not None:
                logger.warning("networktables: DISCONNECTED (will auto-reconnect)")
            self._last_connected = state
        return state

    # -- reads -------------------------------------------------------------

    def read_is_red_alliance(self) -> Optional[bool]:
        if not self._live:
            return None  # NT disabled: alliance is UNKNOWN, handled upstream
        subscriber = self._subscribers.get("is_red")
        if subscriber is None:
            return None
        try:
            if not subscriber.getTopic().exists():
                return None
            value = bool(subscriber.get())
        except Exception as exc:  # noqa: BLE001 - a read must never kill the loop
            logger.debug("networktables: alliance read failed: %s", exc)
            return None

        now = time.monotonic()
        if self._alliance_value is None or value != self._alliance_value:
            self._alliance_value = value
            self._alliance_changed_at = now
        if (now - self._alliance_changed_at) > self.cfg.alliance_stale_timeout_s:
            # The value is old but the FMS genuinely does not republish it,
            # so only treat it as unknown if the link itself is down.
            if not self.connected:
                return None
        return value

    @property
    def delivers_pose_samples(self) -> bool:
        return not self.cfg.legacy_odometry_topics

    def read_execution(self):
        if self.connected and getattr(self, "_execution", None) is not None:
            sample = self._execution.getAtomic()
            if 0 <= ntcore._now() - sample.time < 200000:
                return list(sample.value)
        return None

    def read_sim_truth(self) -> Any:
        if not (self.cfg.read_sim_truth and self._live):
            return None
        subs = self._subscribers
        if "sim_camera_sample" not in subs:
            subs["sim_camera_sample"] = self._instance.getDoubleArrayTopic("/Sim/CameraSample").subscribe(
                [], ntcore.PubSubOptions(periodic=0.02))
        sample = subs["sim_camera_sample"].getAtomic()
        stamp = self.clock_offset.nt_us_to_mono(sample.time)
        if not self.connected or not sample.time or stamp is None:
            return None
        from .sim_camera import truth_from_sample
        return truth_from_sample(sample.value, stamp)

    def read_pose_samples(self) -> List[PoseSample]:
        if not self._live or self._team_reader is None or not self.connected:
            return []  # NT disabled: no samples, so the pose stays invalid
        try:
            return self._team_reader.drain(time.monotonic())
        except Exception as exc:  # noqa: BLE001 - a read must never kill the loop
            logger.debug("networktables: pose read failed: %s", exc)
            return []

    def read_odometry(self) -> Optional[Tuple[float, float, float, float]]:
        if not self._live or not self.cfg.legacy_odometry_topics:
            return None  # NT disabled: no odometry, so the pose stays invalid
        try:
            values = [
                float(self._subscribers[key].get())
                for key in ("robot_x", "robot_y", "robot_theta", "timestamp")
            ]
        except KeyError:
            return None
        except Exception as exc:  # noqa: BLE001
            logger.debug("networktables: odometry read failed: %s", exc)
            return None
        if any(not math.isfinite(value) for value in values):
            return None
        return (values[0], values[1], values[2], values[3])

    # -- writes ------------------------------------------------------------

    def _publisher(self, table: Any, key: str, value: Any) -> Any:
        cache_key = f"{id(table)}::{key}"
        publisher = self._publishers.get(cache_key)
        if publisher is not None:
            return publisher
        if isinstance(value, bool):
            publisher = table.getBooleanTopic(key).publish()
        elif isinstance(value, int):
            publisher = table.getIntegerTopic(key).publish()
        elif isinstance(value, float):
            publisher = table.getDoubleTopic(key).publish()
        elif isinstance(value, str):
            publisher = table.getStringTopic(key).publish()
        elif isinstance(value, (list, tuple)):
            publisher = table.getDoubleArrayTopic(key).publish()
        else:
            raise TypeError(f"cannot publish {key!r} of type {type(value).__name__}")
        self._publishers[cache_key] = publisher
        return publisher

    def _publish_dict(self, table: Any, payload: Dict[str, Any]) -> None:
        if not self._live or table is None:
            return  # NT disabled: publishing is a no-op
        for key, value in payload.items():
            try:
                publisher = self._publisher(table, key, value)
                if isinstance(value, (list, tuple)):
                    publisher.set([float(v) for v in value])
                else:
                    publisher.set(value)
            except Exception as exc:  # noqa: BLE001 - one bad key must not stop the rest
                logger.debug("networktables: publish of %r failed: %s", key, exc)

    def publish_perception(self, payload: Dict[str, Any]) -> None:
        if not self._live:
            return  # NT disabled: no-op
        self._publish_dict(self._perception_table, payload)

    def publish_controller(self, state: ControllerState) -> None:
        if not self._live:
            return  # NT disabled: no-op
        self._publish_dict(self._controller_table, state.as_dict())

    def flush(self) -> None:
        if self._live:
            try:
                self._instance.flush()
            except Exception:  # noqa: BLE001
                pass

    def publish_jetson_outputs(self, payload: Dict[str, Any], cfg: Any) -> None:
        if not self._live:
            return
        msg = payload if "topics" in payload else jetson_outputs_message(payload, cfg)
        topics = msg["topics"]
        try:
            if not getattr(self, "_schemas_added", False):
                for name, schema in POSE2D_SCHEMAS:
                    self._instance.addSchema(name, "structschema", schema)
                self._schemas_added = True
            goal = [math.nan if v is None else float(v) for v in msg["goal"]]
            from .nt_structs import encode_pose2d

            values = (
                ("goal", "raw", encode_pose2d(*goal)),
                ("speed_limit", "double", msg["speed_limit_mps"]),
                ("goal_valid", "boolean", bool(msg["goal_valid"])),
                ("goal_reason", "string", str(msg["goal_reason"])),
                ("robots", "double[]", [float(v) for v in msg["robots"]]),
                *((("robot_tracks", "double[]", [float(v) for v in msg["robot_tracks"]]),)
                  if "robot_tracks" in msg and "robot_tracks" in topics else ()),
                *((("motion", "double[]", [float(v) for v in msg["motion"]]),)
                  if "motion" in msg and "motion" in topics else ()),
                # Heartbeat last: a reader that sees it advance sees this goal.
                ("heartbeat", "int", int(msg["heartbeat"])),
            )
            age = time.monotonic() - msg["created_at"]
            if not 0 <= age < 0.2:
                return
            stamp = ntcore._now() - round(age * 1e6)
            options = ntcore.PubSubOptions(keepDuplicates=True, periodic=0.02)
            for key, kind, value in values:
                name = topics[key]
                pub = self._publishers.get("jetson::" + name)
                if pub is None:
                    if kind == "raw":
                        pub = self._instance.getRawTopic(name).publish("struct:Pose2d", options)
                    elif kind == "double":
                        pub = self._instance.getDoubleTopic(name).publish(options)
                    elif kind == "boolean":
                        pub = self._instance.getBooleanTopic(name).publish(options)
                    elif kind == "string":
                        pub = self._instance.getStringTopic(name).publish(options)
                    elif kind == "double[]":
                        pub = self._instance.getDoubleArrayTopic(name).publish(options)
                    else:
                        pub = self._instance.getIntegerTopic(name).publish(options)
                    self._publishers["jetson::" + name] = pub
                pub.set(value, stamp)
            if "trace" in msg:
                diag = self._publishers.get("sim/stages")
                if diag is None:
                    diag = self._instance.getDoubleArrayTopic("/Sim/DecisionStages").publish(options)
                    self._publishers["sim/stages"] = diag
                diag.set([msg["heartbeat"], msg["created_at"], msg.get("bridge_rx",0.),
                          time.monotonic(), *msg["trace"]], stamp)
        except Exception as exc:  # noqa: BLE001 - publishing must not kill the loop
            logger.debug("networktables: Jetson/* publish failed: %s", exc)

    def publish_table(self, table: str, payload: Dict[str, Any]) -> None:
        if not self._live:
            return
        try:
            nt_table = self._aux_tables.get(table)
            if nt_table is None:
                nt_table = self._instance.getTable(table)
                self._aux_tables[table] = nt_table
        except Exception as exc:  # noqa: BLE001
            logger.debug("networktables: table %s unavailable: %s", table, exc)
            return
        self._publish_dict(nt_table, payload)

    def read_receiver_feedback(self) -> Optional[Dict[str, Any]]:
        subs = getattr(self, "_feedback_subs", None)
        if not self._live or not subs:
            return None
        try:
            if not subs["gate"].getTopic().exists():
                return None
            return {key: sub.get() for key, sub in subs.items()}
        except Exception as exc:  # noqa: BLE001
            logger.debug("networktables: feedback read failed: %s", exc)
            return None


class SimulatedNT(NTBackend):
    """In-memory NetworkTables for hardware-free development.

    Odometry advances on its own so the freshness logic downstream is
    genuinely exercised; set ``freeze_odometry`` to reproduce a dead RIO
    publisher and watch the pose go invalid.
    """

    def __init__(
        self,
        is_red: Optional[bool] = None,
        start_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        pose_stream: bool = False,
    ) -> None:
        self.is_red = is_red
        #: True: behave like the team's DriveState/Pose stream (samples
        #: stamped in monotonic time).  False: the legacy Odometry/* topics.
        self.pose_stream = pose_stream
        self.freeze_odometry = False
        self._pose = list(start_pose)
        self._velocity = velocity
        self._rio_time = 0.0
        self._last_wall = time.monotonic()
        self.published_perception: Dict[str, Any] = {}
        self.published_controller: Dict[str, Any] = {}
        self.published_tables: Dict[str, Dict[str, Any]] = {}
        #: Set by a simulated receiver (``receiver_sim.py``); None == no receiver.
        self.receiver_feedback: Optional[Dict[str, Any]] = None
        self.publish_count = 0
        #: K10: last Jetson/* values by absolute topic name.
        self.jetson_outputs: Dict[str, Any] = {}

    @property
    def connected(self) -> bool:
        return True

    def connect(self) -> None:
        logger.info("networktables: SIMULATED backend (no roboRIO)")

    def close(self) -> None:
        return

    def poll_connection(self) -> bool:
        return True

    def read_is_red_alliance(self) -> Optional[bool]:
        return self.is_red

    def read_odometry(self) -> Optional[Tuple[float, float, float, float]]:
        now = time.monotonic()
        dt = now - self._last_wall
        self._last_wall = now
        if not self.freeze_odometry:
            self._rio_time += dt
            self._pose[0] += self._velocity[0] * dt
            self._pose[1] += self._velocity[1] * dt
            self._pose[2] += self._velocity[2] * dt
        return (self._pose[0], self._pose[1], self._pose[2], self._rio_time)

    @property
    def delivers_pose_samples(self) -> bool:
        return self.pose_stream

    def read_pose_samples(self) -> List[PoseSample]:
        if not self.pose_stream:
            return []
        before = self._rio_time
        x, y, theta, _ = self.read_odometry()
        if self.freeze_odometry or self._rio_time == before:
            return []  # a dead publisher sends nothing new
        return [PoseSample(time.monotonic(), Pose2d(x, y, theta))]

    def publish_perception(self, payload: Dict[str, Any]) -> None:
        self.published_perception = dict(payload)
        self.publish_count += 1

    def publish_controller(self, state: ControllerState) -> None:
        self.published_controller = state.as_dict()

    def publish_table(self, table: str, payload: Dict[str, Any]) -> None:
        self.published_tables[table] = dict(payload)

    def read_receiver_feedback(self) -> Optional[Dict[str, Any]]:
        return None if self.receiver_feedback is None else dict(self.receiver_feedback)

    def publish_jetson_outputs(self, payload: Dict[str, Any], cfg: Any) -> None:
        from .nt_structs import encode_pose2d

        msg = payload if "topics" in payload else jetson_outputs_message(payload, cfg)
        t = msg["topics"]
        goal = [math.nan if v is None else float(v) for v in msg["goal"]]
        self.jetson_outputs = {
            t["goal"]: encode_pose2d(*goal), t["goal_valid"]: bool(msg["goal_valid"]),
            t["goal_reason"]: msg["goal_reason"], t["heartbeat"]: int(msg["heartbeat"]),
            t["robots"]: list(msg["robots"]),
            t["speed_limit"]: float(msg["speed_limit_mps"]),
        }
        if "motion" in msg and "motion" in t:
            self.jetson_outputs[t["motion"]] = list(msg["motion"])
        if "robot_tracks" in msg and "robot_tracks" in t:
            self.jetson_outputs[t["robot_tracks"]] = list(msg["robot_tracks"])

    def flush(self) -> None:
        return


class BridgeNT(NTBackend):
    """NetworkTables through the localhost bridge (``nt_bridge/``).

    The perception process never imports ntcore on this path.  The bridge
    forwards robot pose samples (already converted to Jetson monotonic
    time), the alliance and its own heartbeat; perception sends its
    diagnostics tables and its heartbeat back.

    CONNECTED means: a bridge heartbeat arrived within
    ``bridge_timeout_s`` AND that heartbeat says the bridge's own NT client
    is connected.  Anything else is disconnected, so the pose goes invalid
    and no goal is published -- the bridge being unreachable is never
    mistaken for a quiet robot.
    """

    def __init__(self, cfg: NetworkTablesConfig, clock=time.monotonic) -> None:
        self.cfg = cfg
        self.clock = clock
        self.endpoint: Optional[ipc.Endpoint] = None
        self.load_error = ""
        self._last_heartbeat: Optional[float] = None
        self._bridge_nt_connected = False
        self._bridge_info: Dict[str, Any] = {}
        self._alliance: Optional[bool] = None
        self._alliance_at: Optional[float] = None
        self._samples: List[PoseSample] = []
        self._sim_truth: Any = None
        self._sent_heartbeat_at: Optional[float] = None
        self._seq = 0
        self.samples_received = 0
        self._last_connected: Optional[bool] = None

    # -- lifecycle ---------------------------------------------------------

    def connect(self) -> None:
        try:
            self.endpoint = ipc.Endpoint(
                self.cfg.bridge_host, self.cfg.bridge_perception_port,
                self.cfg.bridge_host, self.cfg.bridge_port)
            logger.info("networktables: via BRIDGE udp %s:%d (listening on %d)",
                        self.cfg.bridge_host, self.cfg.bridge_port,
                        self.cfg.bridge_perception_port)
        except OSError as exc:
            self.load_error = f"bridge socket failed: {exc}"
            logger.error("networktables: %s", self.load_error)
            self.endpoint = None

    def close(self) -> None:
        if self.endpoint is not None:
            self.endpoint.close()
            self.endpoint = None

    @property
    def available(self) -> bool:
        return self.endpoint is not None

    @property
    def bridge_alive(self) -> bool:
        return (self._last_heartbeat is not None
                and (self.clock() - self._last_heartbeat) <= self.cfg.bridge_timeout_s)

    @property
    def connected(self) -> bool:
        self.poll()
        return self.bridge_alive and self._bridge_nt_connected

    def poll_connection(self) -> bool:
        state = self.connected
        if state != self._last_connected:
            if state:
                logger.info("networktables: CONNECTED via bridge")
            elif self._last_connected is not None:
                logger.warning("networktables: DISCONNECTED (%s)",
                               "bridge NT client not connected" if self.bridge_alive
                               else "no bridge heartbeat")
            self._last_connected = state
        return state

    def status(self) -> Dict[str, Any]:
        """Diagnostics: what the bridge last reported about itself."""
        info = dict(self._bridge_info)
        info.update(bridge_alive=self.bridge_alive, samples_received=self.samples_received,
                    decode_errors=0 if self.endpoint is None else self.endpoint.decode_errors)
        return info

    # -- receive -------------------------------------------------------------

    def poll(self) -> None:
        if self.endpoint is None:
            return
        now = self.clock()
        if self._last_heartbeat is not None and not self.bridge_alive:
            self._samples.clear()
            self._sim_truth = self._alliance = None
        if (self._sent_heartbeat_at is None
                or now - self._sent_heartbeat_at >= self.cfg.bridge_heartbeat_period_s):
            self._seq += 1
            self.endpoint.send("heartbeat", {"seq": self._seq})
            self._sent_heartbeat_at = now
        for msg in self.endpoint.receive_all():
            kind = msg["type"]
            if kind == "heartbeat":
                self._last_heartbeat = now
                self._bridge_nt_connected = bool(msg.get("nt_connected", False))
                if not self._bridge_nt_connected:
                    self._samples.clear()
                    self._sim_truth = self._alliance = None
                self._bridge_info = {k: v for k, v in msg.items() if k not in ("v", "type")}
            elif kind == "alliance":
                value = msg.get("is_red")
                self._alliance = None if value is None else bool(value)
                self._alliance_at = now
            elif kind == "sim_truth":
                if self.cfg.read_sim_truth:
                    from .sim_camera import truth_from_row  # simulation only

                    sample = truth_from_row(msg, now)
                    if sample and (self._sim_truth is None or sample.time > self._sim_truth.time):
                        self._sim_truth = sample
            elif kind == "pose_samples":
                for row in msg.get("samples", []):
                    sample = PoseSample.from_row(row, received_at=now)
                    if sample is not None:
                        self._samples.append(sample)
                        self.samples_received += 1
        # Bounded: a stalled consumer must not grow this without limit.
        if len(self._samples) > 4096:
            del self._samples[:-4096]

    def read_is_red_alliance(self) -> Optional[bool]:
        if not self.connected:
            return None
        return self._alliance

    def read_odometry(self) -> Optional[Tuple[float, float, float, float]]:
        return None  # the bridge delivers pose samples, never the legacy topics

    def read_execution(self):
        return self._bridge_info.get("execution") if self.connected else None

    def read_sim_truth(self) -> Any:
        # No poll() here: the sim camera thread calls this, and the main loop
        # already polls the socket every cycle.  Reference reads are atomic.
        return self._sim_truth if self.cfg.read_sim_truth else None

    @property
    def delivers_pose_samples(self) -> bool:
        return True

    def read_pose_samples(self) -> List[PoseSample]:
        self.poll()
        if not self.bridge_alive or not self._bridge_nt_connected:
            self._sim_truth = self._alliance = None
            self._samples.clear()
            return []
        out, self._samples = self._samples, []
        return out

    # -- send ----------------------------------------------------------------

    def publish_perception(self, payload: Dict[str, Any]) -> None:
        if self.endpoint is not None:
            self.endpoint.send("perception_status", {"payload": _jsonable(payload)})

    def publish_controller(self, state: ControllerState) -> None:
        self.publish_table("VirtualController", state.as_dict())

    def publish_jetson_outputs(self, payload: Dict[str, Any], cfg: Any) -> None:
        if self.endpoint is not None:
            self.endpoint.send("jetson_outputs", {"outputs": jetson_outputs_message(payload, cfg)})

    def publish_table(self, table: str, payload: Dict[str, Any]) -> None:
        if self.endpoint is not None:
            self.endpoint.send("table", {"table": table, "payload": _jsonable(payload)})

    def flush(self) -> None:
        return


def _jsonable(payload: Dict[str, Any]) -> Dict[str, Any]:
    """NaN/inf become None: JSON cannot carry them and the bridge skips None."""
    def clean(value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        return value
    return {str(k): clean(v) for k, v in payload.items()}


def resolve_backend(cfg: NetworkTablesConfig) -> str:
    """Which NT path ``cfg.backend`` means on THIS interpreter."""
    choice = (cfg.backend or "auto").strip().lower()
    if choice not in ("auto", "direct", "bridge"):
        raise ValueError(f"networktables.backend must be auto, direct or bridge; got {cfg.backend!r}")
    if choice == "auto":
        return "direct" if NT_AVAILABLE else "bridge"
    return choice


def make_nt_backend(cfg: NetworkTablesConfig) -> NTBackend:
    """The real NT backend for this process (tests pass ``SimulatedNT``)."""
    if resolve_backend(cfg) == "direct":
        return NetworkTablesIO(cfg)
    return BridgeNT(cfg)


def probe_bridge(cfg: NetworkTablesConfig, timeout_s: float = 1.0) -> Dict[str, Any]:
    """Listen for a bridge heartbeat for up to ``timeout_s`` (run.py --check)."""
    nt = BridgeNT(cfg)
    nt.connect()
    try:
        if nt.endpoint is None:
            return {"reachable": False, "why": nt.load_error}
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            nt.poll()
            if nt.bridge_alive:
                return {"reachable": True, "nt_connected": nt.connected, **nt.status()}
            time.sleep(0.01)
        return {"reachable": False,
                "why": f"no bridge heartbeat on udp {cfg.bridge_perception_port} within {timeout_s:.1f} s"}
    finally:
        nt.close()


def missing_required_keys(payload: Dict[str, Any]) -> List[str]:
    """Contract check used by the tests and by ``run.py --check``."""
    return [key for key in REQUIRED_PERCEPTION_KEYS if key not in payload]


__all__ = [
    "BridgeNT",
    "NTBackend",
    "NT_AVAILABLE",
    "NT_IMPORT_ERROR",
    "NetworkTablesIO",
    "REQUIRED_PERCEPTION_KEYS",
    "SimulatedNT",
    "STATUS_TABLE",
    "FEEDBACK_TABLE",
    "VIZ_TABLE",
    "build_perception_payload",
    "make_nt_backend",
    "probe_bridge",
    "resolve_backend",
    "missing_required_keys",
    "nt_status",
    "warn_nt_unavailable",
]
