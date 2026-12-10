"""Preflight respects the profile: disabled cameras are irrelevant, and the
camera probe reports what the frames actually are (requirement 2)."""

import importlib.util
import os

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("run_entry", os.path.join(ROOT, "run.py"))
run_entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_entry)

from frc_perception.config import load_config  # noqa: E402


def names(report):
    return [name for _status, name, _detail in report.results]


def test_disabled_camera_is_not_checked_anywhere():
    cfg = load_config("frc_single_color")
    cfg.cameras[1].device_path = "/dev/definitely-not-a-camera"
    report = run_entry.CheckReport()
    run_entry.check_config(cfg, report)
    run_entry.check_calibration(cfg, report)
    run_entry.check_camera_paths(cfg, report)
    run_entry.check_cameras(cfg, report, have_cv2=True)
    assert not [n for n in names(report) if "cam1" in n], names(report)
    assert report.count(run_entry.FAIL) <= 1  # only cam0 (no device here) may fail


def test_probe_reports_gray_content_in_a_three_channel_stream(tmp_path):
    path = str(tmp_path / "mono.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    rng = np.random.default_rng(0)
    for _ in range(5):
        gray = rng.integers(0, 255, (240, 320), dtype=np.uint8)
        writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    writer.release()
    cfg = load_config("rover_mono")
    cfg.cameras[0].device_path = path
    report = run_entry.CheckReport()
    run_entry.check_cameras(cfg, report, have_cv2=True)
    (status, _name, detail), = [r for r in report.results if r[1] == "camera.cam0"]
    assert "320x240" in detail and "content MONO" in detail, detail
    assert status == run_entry.PASS


def test_measured_zero_angle_is_not_reported_missing():
    cfg = load_config("rover_mono")
    cam = cfg.cameras[0]
    cam.pitch_deg, cam.yaw_deg, cam.roll_deg = 0.0, 0.0, 0.0
    report = run_entry.CheckReport()
    run_entry.check_config(cfg, report)
    rows = [r for r in report.results if "pitch_deg" in r[1]]
    # A measured 0 is accepted (at most a sanity WARNING), never "MUST INPUT".
    assert all(status == run_entry.WARN for status, _n, _d in rows), rows
    cam.pitch_deg = None
    report = run_entry.CheckReport()
    run_entry.check_config(cfg, report)
    assert [r for r in report.results if "pitch_deg" in r[1] and r[0] == run_entry.MUST]
