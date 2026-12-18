#!/usr/bin/env python3
"""Entry point: run the perception system, or check it out first.

    python run.py --check          # verify everything possible without driving
    python run.py                  # run against real cameras and a roboRIO
    python run.py --sim-nt         # run with simulated NetworkTables
    python run.py --replay cam0=data/clips/practice.mp4 --sim-nt
    python run.py --profile rover_mono --check   # one mono camera, practice rover
    python run.py --check                        # default profile: team 7447 robot (frc_7447)

Profiles (frc_perception/config.py PROFILES): frc_7447 (default: team
7447's robot), frc_dual_color (the original two-camera configuration,
unchanged), frc_single_color, rover_mono.  FRC_PROFILE=... works too.

``--check`` is the command to run before every bring-up session: it
reports PASS / WARNING / FAIL / MUST INPUT for everything that can be
verified without moving the robot, and its exit code is non-zero if
anything is FAIL.
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import sys
from typing import Dict, List, Optional, Tuple

# Make the package importable when run from a checkout without installing.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from frc_perception.camera import list_video_devices  # noqa: E402
from frc_perception.config import (  # noqa: E402
    AppConfig,
    config_summary,
    load_config,
    validate_config,
)

PASS = "PASS"
WARN = "WARNING"
FAIL = "FAIL"
MUST = "MUST INPUT"

_ORDER = {PASS: 0, WARN: 1, MUST: 2, FAIL: 3}


class CheckReport:
    """Collects check results and prints them grouped by severity."""

    def __init__(self) -> None:
        self.results: List[Tuple[str, str, str]] = []

    def add(self, status: str, name: str, detail: str = "") -> None:
        self.results.append((status, name, detail))

    def count(self, status: str) -> int:
        return sum(1 for s, _n, _d in self.results if s == status)

    def print(self) -> None:
        width = max((len(name) for _s, name, _d in self.results), default=10)
        for status in (FAIL, MUST, WARN, PASS):
            rows = [r for r in self.results if r[0] == status]
            if not rows:
                continue
            print(f"\n--- {status} ({len(rows)}) ---")
            for _status, name, detail in rows:
                print(f"  {name.ljust(width)}  {detail}")

    @property
    def exit_code(self) -> int:
        return 1 if self.count(FAIL) else 0


#: (module, why we need it, fatal if missing)
_REQUIRED_IMPORTS = (
    ("numpy", "all geometry and fusion math", True),
    ("cv2", "camera capture, calibration, image handling", True),
    ("ultralytics", "YOLO object detection", False),
    ("torch", "YOLO backend; on the Jetson this must be NVIDIA's CUDA build", False),
    ("pupil_apriltags", "AprilTag detection for absolute localization", False),
    # OPTIONAL. Missing ntcore disables NetworkTables only; the rest of the
    # pipeline runs. See frc_perception/nt_io.py for the degraded-mode notes.
    ("ntcore", "NetworkTables 4 client (pip package: pyntcore) -- OPTIONAL", False),
)


def check_python(report: CheckReport) -> None:
    version = sys.version_info
    text = f"{version.major}.{version.minor}.{version.micro}"
    if version < (3, 8):
        report.add(FAIL, "python.version", f"{text}; this project needs 3.8+")
    else:
        report.add(PASS, "python.version", text)


def check_imports(report: CheckReport) -> Dict[str, bool]:
    available: Dict[str, bool] = {}
    for module, why, fatal in _REQUIRED_IMPORTS:
        try:
            imported = importlib.import_module(module)
            available[module] = True
            version = getattr(imported, "__version__", "?")
            report.add(PASS, f"import.{module}", f"{version} ({why})")
        except Exception as exc:  # noqa: BLE001 - a broken install can raise anything
            available[module] = False
            report.add(
                FAIL if fatal else WARN,
                f"import.{module}",
                f"unavailable: {exc} -- needed for {why}",
            )
    return available


def read_model_name() -> str:
    """Jetson boards publish their name in the device tree."""
    for path in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        try:
            with open(path, "rb") as handle:
                return handle.read().decode("utf-8", "replace").strip("\x00\n ")
        except OSError:
            continue
    return ""


def check_platform(cfg: AppConfig, report: CheckReport) -> bool:
    """Identify the machine.  Returns True if it looks like the target Jetson."""
    machine = platform.machine()
    bits = platform.architecture()[0]
    model = read_model_name()

    report.add(PASS, "platform.configured", cfg.platform)
    report.add(PASS, "platform.arch", f"{machine} {bits} ({platform.system()})")
    if model:
        report.add(PASS, "platform.model", model)

    is_jetson = "jetson" in model.lower() or "orin" in model.lower()
    if cfg.platform == "jetson_orin_nano_super" and not is_jetson:
        report.add(
            WARN, "platform.model",
            f"config targets the Jetson Orin Nano Super but this machine reports "
            f"{model or 'no device-tree model'}. Fine on a development computer; "
            "the CUDA checks below will warn instead of failing.",
        )
    if is_jetson and machine not in ("aarch64", "arm64"):
        report.add(FAIL, "platform.arch", f"Jetson running a {machine} userland")
    if bits != "64bit":
        report.add(FAIL, "platform.arch", f"{bits} Python; 64-bit is required")
    return is_jetson


def check_cuda(cfg: AppConfig, report: CheckReport, have_torch: bool, on_jetson: bool) -> None:
    """CUDA availability, and whether this configuration tolerates its absence."""
    if not have_torch:
        report.add(
            FAIL if on_jetson else WARN, "cuda.torch",
            "torch not importable. On the Jetson, install NVIDIA's CUDA torch "
            "wheel for your JetPack version BEFORE ultralytics (see "
            "requirements.txt).",
        )
        return
    try:
        import torch

        if torch.cuda.is_available():
            report.add(
                PASS, "cuda.device",
                f"{torch.cuda.get_device_name(0)} (torch {torch.__version__})",
            )
            return
    except Exception as exc:  # noqa: BLE001
        report.add(WARN, "cuda.device", f"probe failed: {exc}")
        return

    # torch imported but reports no CUDA.
    if cfg.detector.require_cuda:
        report.add(
            FAIL if on_jetson else WARN, "cuda.device",
            "torch reports no CUDA device and detector.require_cuda is set, so "
            "the detector will REFUSE to start. On the Jetson this means the "
            "PyPI CPU wheel replaced NVIDIA's CUDA build -- reinstall it. For "
            "laptop development set detector.require_cuda = False.",
        )
    else:
        report.add(
            WARN, "cuda.device",
            "no CUDA device; the detector will run on the CPU because "
            "require_cuda is False. Development only -- CPU YOLO starves "
            "capture, AprilTags and the main loop.",
        )


def check_tensorrt(cfg: AppConfig, report: CheckReport) -> None:
    """A TensorRT engine is tied to the machine that built it."""
    path = cfg.detector.model_path
    if not path.endswith(".engine"):
        report.add(
            PASS, "tensorrt.engine",
            f"not in use (model is {os.path.basename(path)}); .pt is the right "
            "place to start",
        )
        return
    report.add(
        WARN, "tensorrt.engine",
        f"{path} is a TensorRT engine. It is valid ONLY on the GPU, JetPack and "
        "TensorRT version that built it -- rebuild it on this Jetson after any "
        "JetPack upgrade, and re-measure with scripts/benchmark_detector.py.",
    )


def check_config(cfg: AppConfig, report: CheckReport) -> None:
    issues = validate_config(cfg)
    if not issues:
        report.add(PASS, "config", "valid, no unfilled MUST INPUT values")
        return
    for issue in issues:
        status = {"FAIL": FAIL, "WARNING": WARN, "MUST INPUT": MUST}[issue.severity]
        report.add(status, f"config.{issue.where}", issue.message)


def check_model(cfg: AppConfig, report: CheckReport, have_ultralytics: bool) -> None:
    path = cfg.detector.model_path
    if not os.path.exists(path):
        report.add(
            MUST,
            "model.file",
            f"{path} not found -- train one with training/ and copy best.pt here",
        )
        return
    size_mb = os.path.getsize(path) / 1e6
    report.add(PASS, "model.file", f"{path} ({size_mb:.1f} MB)")
    if not have_ultralytics:
        report.add(WARN, "model.classes", "cannot inspect classes: ultralytics missing")
        return
    try:
        from ultralytics import YOLO

        from frc_perception.detector import compare_class_names

        model = YOLO(path)
        names = {int(k): str(v) for k, v in dict(getattr(model, "names", {})).items()}
        ok, message = compare_class_names(names, cfg.detector.class_names)
        report.add(PASS if ok else FAIL, "model.classes", message)
    except Exception as exc:  # noqa: BLE001
        report.add(FAIL, "model.classes", f"could not load weights: {exc}")


def check_field_layout(cfg: AppConfig, report: CheckReport) -> None:
    from frc_perception.field_map import try_load_field_map

    path = cfg.localization.apriltag.field_layout_path
    field_map, error = try_load_field_map(path)
    if field_map is None:
        report.add(
            MUST,
            "apriltag.layout",
            f"{error} -- AprilTag localization stays disabled until this exists",
        )
        return
    variant = getattr(field_map, "variant", None) or "UNRECOGNIZED (not a pinned WPILib file)"
    report.add(
        PASS if getattr(field_map, "variant", None) else WARN,
        "apriltag.layout",
        f"{path}: {len(field_map.tags)} tags, field "
        f"{field_map.length_m:.3f} x {field_map.width_m:.3f} m, variant {variant}",
    )


def check_field_geometry(cfg: AppConfig, report: CheckReport) -> None:
    from frc_perception.field_geometry import try_load_field_geometry

    path = cfg.field_data.field_geometry_path
    if not path:
        report.add(WARN, "field.geometry", "no static field geometry configured; "
                   "planner falls back to the tag layout's bounds (no structures)")
        return
    geometry, error = try_load_field_geometry(path)
    if geometry is None:
        report.add(MUST, "field.geometry", f"{error}")
        return
    status = PASS if geometry.verified else WARN
    report.add(
        status, "field.geometry",
        f"{path}: {geometry.label}, {geometry.length_m:.3f} x {geometry.width_m:.3f} m, "
        f"{len(geometry.obstacles)} static obstacle(s), poses: {', '.join(geometry.poses) or 'none'}",
    )


def check_calibration(cfg: AppConfig, report: CheckReport) -> None:
    for cam in cfg.enabled_cameras:
        if cam.has_calibrated_intrinsics:
            fx, fy, cx, cy = cam.effective_intrinsics()
            rms = (
                f", rms={cam.calibration_rms_px:.3f} px"
                if cam.calibration_rms_px is not None
                else ""
            )
            report.add(
                PASS,
                f"calibration.{cam.name}",
                f"fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}{rms}",
            )
        else:
            report.add(
                MUST,
                f"calibration.{cam.name}",
                "not calibrated -- run scripts/calibrate_intrinsics.py "
                f"--camera {cam.name}",
            )


def check_camera_paths(cfg: AppConfig, report: CheckReport) -> None:
    """Report the persistent device paths available on this machine."""
    devices = list_video_devices()
    by_id = [d for d in devices if d["kind"] == "by-id"]
    if devices:
        report.add(
            PASS, "camera.devices",
            f"{len(by_id)} by-id path(s): "
            + ", ".join(f"{os.path.basename(d['path'])} -> {d['node']}" for d in by_id[:4]),
        )
    else:
        report.add(
            WARN, "camera.devices",
            "no /dev/v4l/by-id entries (normal on a development computer; on the "
            "Jetson it means no USB camera is attached)",
        )

    for cam in cfg.enabled_cameras:
        if cam.uses_persistent_path:
            exists = os.path.exists(cam.device_path)
            report.add(
                PASS if exists else FAIL,
                f"camera.{cam.name}.path",
                f"{cam.device_path}" + ("" if exists else " does not exist"),
            )
        else:
            report.add(
                MUST, f"camera.{cam.name}.path",
                f"using /dev/video{cam.device_index} with no persistent path; "
                "set device_path from `ls -l /dev/v4l/by-id/`",
            )


def check_cameras(cfg: AppConfig, report: CheckReport, have_cv2: bool) -> None:
    if not have_cv2:
        report.add(WARN, "camera.probe", "skipped: OpenCV unavailable")
        return
    import cv2

    for cam in cfg.enabled_cameras:
        source = cam.source
        if isinstance(source, str) and not os.path.exists(source):
            report.add(FAIL, f"camera.{cam.name}", f"{source} does not exist")
            continue
        if isinstance(source, int) and not os.path.exists(f"/dev/video{source}"):
            report.add(
                FAIL,
                f"camera.{cam.name}",
                f"/dev/video{source} does not exist (check `ls /dev/video*`)",
            )
            continue
        capture = None
        try:
            capture = cv2.VideoCapture(source)
            if not capture.isOpened():
                report.add(FAIL, f"camera.{cam.name}", f"{source} will not open")
                continue
            ok, frame = capture.read()
            if not ok or frame is None:
                report.add(FAIL, f"camera.{cam.name}", f"{source} opened but read failed")
                continue
            from frc_perception.camera import decode_fourcc
            from frc_perception.image_format import check_frame_size, inspect_frame

            fmt = inspect_frame(frame)
            fourcc = decode_fourcc(capture.get(cv2.CAP_PROP_FOURCC))
            detail = (f"{source} delivered {fmt.width}x{fmt.height} {fmt.dtype} "
                      f"{fmt.layout} (content {'MONO' if fmt.is_mono else 'COLOUR'}), "
                      f"negotiated fourcc {fourcc!r} (requested {cam.fourcc!r})")
            status = PASS
            if cam.is_mono != fmt.is_mono:
                status = WARN
                detail += f"; config says color_mode={cam.color_mode!r}"
            if cam.has_calibrated_intrinsics:
                mismatch = check_frame_size(fmt, *cam.calibration_size)
                if mismatch:
                    status = FAIL
                    detail += f"; {mismatch}"
            report.add(status, f"camera.{cam.name}", detail)
        except Exception as exc:  # noqa: BLE001
            report.add(FAIL, f"camera.{cam.name}", f"probe raised: {exc}")
        finally:
            if capture is not None:
                capture.release()


def check_networktables(cfg: AppConfig, report: CheckReport, probe_bridge_s: float = 1.0) -> None:
    from frc_perception.nt_io import NT_AVAILABLE, nt_status, probe_bridge, resolve_backend

    try:
        path = resolve_backend(cfg.networktables)
    except ValueError as exc:
        report.add(FAIL, "networktables.backend", str(exc))
        return
    if path == "bridge":
        nt = cfg.networktables
        result = probe_bridge(nt, probe_bridge_s) if probe_bridge_s > 0 else {
            "reachable": False, "why": "probe skipped"}
        if result.get("reachable"):
            report.add(PASS if result.get("nt_connected") else WARN, "networktables.bridge",
                       f"bridge on udp {nt.bridge_port} is alive; its NT client is "
                       + ("CONNECTED" if result.get("nt_connected") else "NOT connected to the robot"))
        else:
            # On the Jetson there is no other way to reach NetworkTables
            # (pyntcore has no Python 3.10 wheel): no bridge == no pose, ever.
            status = FAIL if cfg.platform == "jetson_orin_nano_super" else WARN
            report.add(status, "networktables.bridge",
                       f"backend={nt.backend} resolves to the bridge, which is NOT reachable "
                       f"({result.get('why')}). Start it: see docs/IPC.md. Until then the pose "
                       "stays INVALID and no goal is published.")
        return
    if NT_AVAILABLE:
        report.add(PASS, "networktables.available", nt_status() + " (direct path)")
    else:
        report.add(
            WARN,
            "networktables.available",
            nt_status()
            + ". The perception pipeline still runs; nothing is published or "
            "read. No odometry means the pose stays INVALID and translation "
            "is suppressed (safe). Use `run.py --sim-nt` for a full-chain "
            "test, or `pip install pyntcore` once robotpy has a wheel for "
            "this Python version.",
        )

    nt = cfg.networktables
    if nt.server_override:
        report.add(PASS, "networktables.server", f"explicit server {nt.server_override}")
    elif nt.team_number > 0:
        report.add(PASS, "networktables.server", f"team {nt.team_number} discovery")
    else:
        report.add(MUST, "networktables.server", "set team_number or server_override")
    report.add(PASS, "networktables.identity", nt.client_identity)


def check_team_values(cfg: AppConfig, report: CheckReport) -> None:
    """K9: values confirmed from the team's code, each with its source."""
    for name, source in sorted(cfg.value_sources.items()):
        obj = cfg
        try:
            for part in name.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            report.add(FAIL, name, f"listed in value_sources but not a config field ({source})")
            continue
        value = f"{obj:.4g}" if isinstance(obj, float) else str(obj)
        report.add(PASS, name, f"{value}  <- {source}")


def check_controller_safety(cfg: AppConfig, report: CheckReport) -> None:
    if cfg.controller.enabled:
        report.add(
            WARN,
            "controller.enabled",
            "VIRTUAL CONTROLLER IS ENABLED. The Jetson will publish live stick "
            "commands; confirm the roboRIO deadman gate before powering the drivetrain.",
        )
    else:
        report.add(PASS, "controller.enabled", "disabled (safe default)")


def scan_must_input(root: str) -> List[Tuple[str, int, str]]:
    """Find every ``MUST INPUT`` marker in the project source."""
    hits: List[Tuple[str, int, str]] = []
    skip_dirs = {".git", "__pycache__", ".pytest_cache", "logs", "models", "data"}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for filename in filenames:
            if not filename.endswith((".py", ".md", ".yaml", ".yml", ".txt")):
                continue
            path = os.path.join(dirpath, filename)
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    for number, line in enumerate(handle, start=1):
                        if "MUST INPUT" in line:
                            hits.append(
                                (os.path.relpath(path, root), number, line.strip())
                            )
            except OSError:
                continue
    return hits


def run_check(cfg: AppConfig, root: str, probe_cameras: bool = True) -> int:
    print("=" * 78)
    print("FRC 2026 perception -- preflight check (Jetson Orin Nano Super)")
    print("=" * 78)
    print(config_summary(cfg))

    disabled = [c.name for c in cfg.cameras if not c.enabled]
    if disabled:
        print(f"cameras disabled in profile {cfg.profile!r} (not checked): {', '.join(disabled)}")

    report = CheckReport()
    check_python(report)
    on_jetson = check_platform(cfg, report)
    available = check_imports(report)
    check_config(cfg, report)
    check_cuda(cfg, report, available.get("torch", False), on_jetson)
    check_tensorrt(cfg, report)
    check_model(cfg, report, available.get("ultralytics", False))
    check_field_layout(cfg, report)
    check_field_geometry(cfg, report)
    check_calibration(cfg, report)
    check_camera_paths(cfg, report)
    if probe_cameras:
        check_cameras(cfg, report, available.get("cv2", False))
    else:
        report.add(WARN, "camera.probe", "skipped (--no-camera-probe)")
    check_networktables(cfg, report)
    check_team_values(cfg, report)
    check_controller_safety(cfg, report)

    report.print()

    markers = scan_must_input(root)
    print(f"\n--- MUST INPUT markers in source ({len(markers)}) ---")
    for path, number, line in markers:
        print(f"  {path}:{number}: {line[:110]}")

    print("\n" + "=" * 78)
    print(
        f"PASS={report.count(PASS)}  WARNING={report.count(WARN)}  "
        f"MUST INPUT={report.count(MUST)}  FAIL={report.count(FAIL)}"
    )
    if report.exit_code:
        print("RESULT: FAIL -- fix the items above before running on the robot.")
    elif report.count(MUST):
        print(
            "RESULT: NOT READY FOR THE FIELD -- no hard failures, but MUST INPUT "
            "values are still unfilled. The system will run and degrade safely."
        )
    else:
        print("RESULT: all checks passed.")
    print("=" * 78)
    return report.exit_code


def parse_replay(values: Optional[List[str]]) -> Dict[str, str]:
    """``--replay cam0=path`` pairs into a dict."""
    mapping: Dict[str, str] = {}
    for item in values or []:
        if "=" not in item:
            raise SystemExit(f"--replay expects NAME=PATH, got {item!r}")
        name, path = item.split("=", 1)
        if not name.strip() or not path.strip() or name.strip() in mapping:
            raise SystemExit("--replay requires unique names and nonempty paths")
        mapping[name.strip()] = path.strip()
    return mapping


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="run preflight checks and exit"
    )
    parser.add_argument(
        "--no-camera-probe",
        action="store_true",
        help="with --check, do not try to open the cameras",
    )
    parser.add_argument(
        "--sim-nt",
        action="store_true",
        help="use a simulated NetworkTables backend instead of a roboRIO",
    )
    parser.add_argument(
        "--sim-red",
        action="store_true",
        help="with --sim-nt, report the RED alliance (default: unknown)",
    )
    parser.add_argument(
        "--replay",
        action="append",
        metavar="NAME=PATH",
        help="serve a camera from a video file or image directory instead of hardware",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="configuration profile (frc_7447 | frc_dual_color | frc_single_color | rover_mono); "
        "default: $FRC_PROFILE or frc_dual_color",
    )
    parser.add_argument("--server", default=None,
                        help="NT server host, e.g. 127.0.0.1 for a desktop robot simulation")
    parser.add_argument("--nt", choices=("auto", "direct", "bridge"), default=None,
                        help="NetworkTables path (default: config; the Jetson must use bridge)")
    parser.add_argument("--sim-camera", action="store_true",
                        help="SIMULATION ONLY: serve every object camera from simulator ground "
                             "truth (camera.backend='sim'); needs a robot simulation publishing Sim/*")
    parser.add_argument("--verbose", "-v", action="store_true", help="debug logging")
    args = parser.parse_args(argv)
    if args.sim_camera and args.server not in ("127.0.0.1", "::1", "localhost"):
        parser.error("simulated camera truth requires an explicit loopback --server")

    root = os.path.dirname(os.path.abspath(__file__))
    cfg = load_config(args.profile)
    if args.server is not None:
        cfg.networktables.server_override = args.server
    if args.nt is not None:
        cfg.networktables.backend = args.nt
    if args.sim_camera:
        cfg.navigation.collection.enabled = os.environ.get("FRC_SIM_SWEEPS") == "1"
        cfg.navigation.collection.coverage = os.environ.get("FRC_SIM_COVERAGE") == "1"
        cfg.navigation.collection.trajectory = os.environ.get("FRC_SIM_TRAJECTORY") == "1"
        cfg.navigation.collection.adaptive = os.environ.get("FRC_SIM_ADAPTIVE") == "1"
        cfg.navigation.collection.continuity = os.environ.get("FRC_SIM_STABLE") == "1"
        cfg.navigation.collection.refine = os.environ.get("FRC_SIM_REFINE") == "1"
        cfg.navigation.collection.swerve = os.environ.get("FRC_SIM_SWERVE") == "1"
        cfg.navigation.shared_route_budget = os.environ.get("FRC_SIM_ROUTE_BUDGET") == "1"
        if os.environ.get("FRC_SIM_KEEP") == "1":
            cfg.navigation.keep_moving = True
        # Phase 1 execution experiment (simulation only): publish the bounded
        # holonomic motion reference Java tracks with FRC_SIM_EXECUTION=motion.
        cfg.jetson_outputs.motion_reference = os.environ.get("FRC_SIM_EXECUTION") == "motion"
        if cfg.navigation.collection.refine:
            # Translation cap remains zero for pure turns. Anchor stays
            # inside the Java short-align tolerance of 5 cm.
            cfg.jetson_outputs.turn_anchor_m = .04
        if cfg.navigation.collection.continuity:
            # Known synthetic label dimensions. No object positions or actor IDs.
            half_side = cfg.sim_camera.robot_bumper_size_m / 2
            cfg.ranging.robot_face_to_center_m = half_side
            for key in ("robot", "bumper_blue", "bumper_red"):
                cfg.ranging.class_contact_height_m[key] = cfg.sim_camera.bumper_bottom_m
            radius = half_side * 2**.5
            cfg.navigation.opponent_radius_m = max(radius, cfg.navigation.opponent_radius_m)
            cfg.jetson_outputs.default_robot_radius_m = max(radius, cfg.jetson_outputs.default_robot_radius_m)
        # Phase 2 arms: FRC_SIM_ROBOT_CENTER=near_face selects the Phase 1
        # obstacle model, box_fit the whole-box centre fit (default: footprint).
        center = os.environ.get("FRC_SIM_ROBOT_CENTER")
        if center in ("footprint", "near_face", "box_fit"):
            cfg.ranging.robot_center_model = center
        if cfg.ranging.robot_center_model in ("footprint", "box_fit"):
            # The synthetic bumper labels have a known size and lower edge:
            # configured as "the largest robot we expect" (no per-object truth).
            cfg.ranging.other_robot_half_side_m = cfg.sim_camera.robot_bumper_size_m / 2
            for key in ("robot", "bumper_blue", "bumper_red"):
                cfg.ranging.class_contact_height_m[key] = cfg.sim_camera.bumper_bottom_m
            cfg.ranging.robot_bumper_top_m = cfg.sim_camera.bumper_top_m
        # Escape arm: FRC_SIM_ESCAPE_RATIO sets navigation.escape_min_outward_ratio.
        ratio = os.environ.get("FRC_SIM_ESCAPE_RATIO")
        if ratio:
            cfg.navigation.escape_min_outward_ratio = float(ratio)
        # Phase 2C arms: FRC_SIM_VISIBILITY=0 disables the unseen-space cap.
        if os.environ.get("FRC_SIM_VISIBILITY") == "0":
            cfg.visibility.enabled = False
        # Phase 3 arm: FRC_SIM_SEARCH=scan|spin selects the moving-search mode.
        search = os.environ.get("FRC_SIM_SEARCH")
        if search in ("scan", "spin"):
            cfg.navigation.search_moving_mode = search
        # Phase 3 arm: FRC_SIM_ZEROV=<sigma> enables the zero-velocity test
        # and the clipped-drift rule (both off by default).
        zerov = os.environ.get("FRC_SIM_ZEROV")
        if zerov:
            cfg.world_model.velocity_zero_below_sigma = float(zerov)
            cfg.world_model.clipped_drift_is_not_motion = True
        # Phase 3 arm: FRC_SIM_CORR=1 compensates the team estimator's pose
        # corrections in the tracks (localization.compensate_pose_corrections).
        if os.environ.get("FRC_SIM_CORR") == "1":
            cfg.localization.compensate_pose_corrections = True
        # Phase 3 arm: FRC_SIM_LOOK=1 turns a camera toward capped travel;
        # FRC_SIM_FRESH=<s> shortens how long observed-clear space is trusted.
        if os.environ.get("FRC_SIM_LOOK") == "1":
            cfg.visibility.look_toward_travel = True
        if os.environ.get("FRC_SIM_FRESH"):
            cfg.visibility.fresh_s = float(os.environ["FRC_SIM_FRESH"])
        # Phase 3 arm: FRC_SIM_STAGE=<metres> enables staging near blocked fuel.
        stage = os.environ.get("FRC_SIM_STAGE")
        if stage:
            cfg.navigation.stage_near_blocked_fuel_m = float(stage)
        # Synthetic robots are solid bodies this tall; the sim detector labels
        # them whenever their bumper band is in frame.
        cfg.visibility.obstacle_height_m = cfg.sim_camera.bumper_top_m
        if os.environ.get("FRC_SIM_SPLIT_YAW"):
            from frc_perception.config import split_sim_cameras
            if len(cfg.cameras) != 1 or os.environ.get("FRC_SIM_REAR") == "1":
                raise ValueError("split layout requires one simulated front source")
            cfg.cameras = split_sim_cameras(cfg.cameras[0], float(os.environ["FRC_SIM_SPLIT_YAW"]))
        if os.environ.get("FRC_SIM_REAR") == "1":
            from frc_perception.config import mirrored_rear_camera
            fov = os.environ.get("FRC_SIM_REAR_HFOV")
            cfg.cameras.append(mirrored_rear_camera(cfg.cameras[0], float(fov) if fov else None))
        cfg.sim_camera.seed = int(os.environ.get("FRC_CAMERA_SEED", "0"))
        perturbation = os.environ.get("FRC_SENSOR_TEST")
        if perturbation == "noise":
            cfg.sim_camera.box_noise_px = 5.
        elif perturbation == "delay":
            cfg.sim_camera.latency_mean_s = .135
        elif perturbation == "false-positive":
            cfg.sim_camera.false_positives_per_frame = .15
        elif perturbation == "drops":
            cfg.sim_camera.frame_drop_prob = .4
        log_dir = os.environ.get("FRC_SIM_DECISIONS")
        if log_dir == "off":
            cfg.logging.decision_log_enabled = False
        elif log_dir:
            cfg.logging.decision_log_dir = log_dir
        for cam in cfg.cameras:
            if cam.enabled and cam.use_for_objects:
                cam.backend = "sim"
                cam.use_for_apriltags = False

    if args.check:
        return run_check(cfg, root, probe_cameras=not (args.no_camera_probe or args.replay))

    from frc_perception.app import PerceptionApp
    from frc_perception.logging_setup import setup_logging
    from frc_perception.nt_io import SimulatedNT

    setup_logging(cfg.logging, verbose=args.verbose)

    issues = [i for i in validate_config(cfg) if i.severity == "FAIL"]
    if issues:
        for issue in issues:
            print(f"CONFIG FAIL {issue.where}: {issue.message}", file=sys.stderr)
        print("refusing to start with an invalid configuration", file=sys.stderr)
        return 1

    backend = None
    if args.sim_nt:
        backend = SimulatedNT(is_red=True if args.sim_red else None)

    app = PerceptionApp(cfg, nt=backend, replay_paths=parse_replay(args.replay))
    app.install_signal_handlers()
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
