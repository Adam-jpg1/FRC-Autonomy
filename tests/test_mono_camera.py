"""One mono camera, cleanly: format handling, capture, tags, ranging.

Everything here runs offline.  Frames are synthetic arrays; the capture
thread is driven by a fake ``cv2.VideoCapture``.  None of this is a
camera ACCURACY test -- it proves the code handles the formats and the
geometry consistently.
"""

import math
import threading
import time

import numpy as np
import pytest

from frc_perception.camera import ThreadedCamera, decode_fourcc, frame_timestamp
from frc_perception.config import CameraConfig, DetectorConfig, RangingConfig
from frc_perception.detector import YoloDetector
from frc_perception.geometry import (
    camera_to_robot_transform,
    estimate_ground_object,
    invert_transform,
)
from frc_perception.image_format import (
    ImageFormatError,
    inspect_frame,
    to_gray,
    to_model_input,
)
from frc_perception.types import Frame

# ---------------------------------------------------------------------------
# Format inspection
# ---------------------------------------------------------------------------


def gradient(h=48, w=64):
    return (np.arange(h * w, dtype=np.uint32).reshape(h, w) % 251).astype(np.uint8)


def test_2d_mono_is_recognised():
    fmt = inspect_frame(gradient())
    assert (fmt.layout, fmt.channels, fmt.is_mono) == ("mono2d", 1, True)


def test_one_channel_and_16_bit_mono_are_supported():
    assert inspect_frame(gradient()[:, :, None]).layout == "mono1ch"
    y16 = gradient().astype(np.uint16) * 256
    assert inspect_frame(y16).layout == "mono16"
    assert np.array_equal(to_gray(y16), gradient())


def test_three_channel_image_with_gray_content_is_detected_as_mono():
    gray = gradient()
    three = np.repeat(gray[:, :, None], 3, axis=2)
    # MJPG chroma noise of one or two counts must not make it "colour"
    rng = np.random.default_rng(0)
    three = np.clip(three.astype(int) + rng.integers(-1, 2, three.shape), 0, 255).astype(np.uint8)
    fmt = inspect_frame(three)
    assert fmt.channels == 3 and fmt.is_mono and fmt.layout == "mono_in_3ch"


def test_real_colour_is_colour():
    img = np.zeros((48, 64, 3), np.uint8)
    img[:, :, 2] = 200  # red
    assert inspect_frame(img).layout == "bgr"


def test_unsupported_arrays_are_refused_not_guessed():
    with pytest.raises(ImageFormatError):
        inspect_frame(np.zeros((4, 4, 2), np.uint8))
    with pytest.raises(ImageFormatError):
        inspect_frame(np.zeros((4, 4), np.float32))


def test_model_input_replicates_mono_and_preserves_colour():
    gray = gradient()
    out = to_model_input(gray, 3)
    assert out.shape == (48, 64, 3) and out.dtype == np.uint8
    assert np.array_equal(out[:, :, 0], gray) and np.array_equal(out[:, :, 2], gray)
    colour = np.dstack([gray, 255 - gray, gray // 2])
    assert to_model_input(colour, 3) is colour  # untouched for the colour model
    assert to_model_input(colour, 1).ndim == 2


class _CapturingModel:
    names = {0: "fuel", 1: "bumper_blue", 2: "bumper_red"}

    def __init__(self):
        self.shapes = []

    def predict(self, image, **_kwargs):
        self.shapes.append(image.shape)
        return []


def test_detector_feeds_the_weights_three_channels_from_a_mono_frame():
    detector = YoloDetector(DetectorConfig())
    detector._model = _CapturingModel()
    detector.predict(Frame("cam0", 1, 0.0, gradient()))
    detector.predict(Frame("cam0", 2, 0.0, gradient()[:, :, None]))
    assert detector._model.shapes == [(48, 64, 3), (48, 64, 3)]


# ---------------------------------------------------------------------------
# Capture thread with a fake V4L2 device
# ---------------------------------------------------------------------------


class FakeCapture:
    """Delivers 2-D mono frames; reports a negotiated GREY 640x400 mode."""

    instances = []
    fail_after = None

    def __init__(self, source, backend=None):
        self.props = {}
        self.reads = 0
        FakeCapture.instances.append(self)

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def get(self, prop):
        import cv2

        if prop == cv2.CAP_PROP_FOURCC:
            return float(sum(ord(c) << (8 * i) for i, c in enumerate("GREY")))
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 640.0
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 400.0
        if prop == cv2.CAP_PROP_FPS:
            return 60.0
        if prop == cv2.CAP_PROP_POS_MSEC:
            return 0.0  # driver gives nothing usable
        return 0.0

    def grab(self):
        self.reads += 1
        if FakeCapture.fail_after is not None and self.reads > FakeCapture.fail_after:
            return False
        time.sleep(0.005)
        return True

    def retrieve(self):
        return True, np.full((400, 640), 90, np.uint8)

    def release(self):
        pass


def wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_capture_records_negotiated_format_and_mono_content(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    FakeCapture.instances, FakeCapture.fail_after = [], None
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    cfg = CameraConfig(name="rover", device_path="/dev/fake", width=640, height=400,
                       fps=60, color_mode="mono", fx=500, fy=500, cx=320, cy=200)
    camera = ThreadedCamera(cfg, freshness_s=0.5)
    camera.start()
    try:
        assert wait_for(lambda: camera.read_latest() is not None)
        frame = camera.read_latest()
        assert camera.negotiated["fourcc"] == "GREY"
        assert (camera.negotiated["width"], camera.negotiated["height"]) == (640, 400)
        assert frame.image.ndim == 2
        assert frame.capture_format["layout"] == "mono2d"
        assert frame.capture_format["size_mismatch"] == ""
        # no usable driver timestamp and no measured latency: explicit bound
        assert frame.timestamp_source == "receive_time"
        assert frame.timestamp_uncertainty_s == pytest.approx(0.05 + 1 / 60)
        assert frame.timestamp <= frame.receive_time
    finally:
        camera.stop()


def test_reconnect_increments_epoch_and_sequence_keeps_rising(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    FakeCapture.instances, FakeCapture.fail_after = [], 3
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(ThreadedCamera, "RECONNECT_BACKOFF_S", (0.01,))
    camera = ThreadedCamera(CameraConfig(name="rover", device_path="/dev/fake", width=640, height=400), 0.5)
    camera.start()
    try:
        assert wait_for(lambda: camera.read_latest() is not None and camera.read_latest().epoch >= 2)
        frame = camera.read_latest()
        assert frame.seq > 3  # not reset by the reconnect
    finally:
        camera.stop()


def test_size_mismatch_against_calibration_is_flagged(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    FakeCapture.instances, FakeCapture.fail_after = [], None
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    cfg = CameraConfig(name="rover", device_path="/dev/fake", width=1280, height=800,
                       fx=900, fy=900, cx=640, cy=400)
    camera = ThreadedCamera(cfg, 0.5)
    camera.start()
    try:
        assert wait_for(lambda: camera.read_latest() is not None)
        assert "calibrated at 1280x800" in camera.read_latest().capture_format["size_mismatch"]
    finally:
        camera.stop()


def test_decode_fourcc():
    assert decode_fourcc(float(sum(ord(c) << (8 * i) for i, c in enumerate("MJPG")))) == "MJPG"


def test_timestamp_prefers_driver_time_only_when_it_is_in_our_clock():
    cfg = CameraConfig(name="c", fps=50, max_receive_latency_s=0.03)
    assert frame_timestamp(cfg, 10.0, 9.99)[1] == "driver_monotonic"
    assert frame_timestamp(cfg, 10.0, 1234.5)[1] == "receive_time"  # other clock: ignored
    assert frame_timestamp(cfg, 10.0, 10.01)[1] == "receive_time"   # after receipt: impossible
    cfg.exposure_latency_s = 0.012
    stamp, source, _ = frame_timestamp(cfg, 10.0, None)
    assert source == "receive_minus_latency" and stamp == pytest.approx(9.988)


# ---------------------------------------------------------------------------
# AprilTags: lens distortion handled consistently with object ranging
# ---------------------------------------------------------------------------

K = dict(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
DIST = (-0.30, 0.08, 0.0, 0.0, 0.0)
TAG_SIZE = 0.1651


def render_distorted_tag(tag_center, dist):
    cv2 = pytest.importorskip("cv2")
    w, h = 640, 480
    k = np.array([[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1]])
    side = 160
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, 3, side)
    half = TAG_SIZE / 2
    cx_, cy_, cz_ = tag_center
    corners3d = np.array([[cx_ - half, cy_ - half, cz_], [cx_ + half, cy_ - half, cz_],
                          [cx_ + half, cy_ + half, cz_], [cx_ - half, cy_ + half, cz_]])
    ideal = (k @ (corners3d / corners3d[:, 2:3]).T).T[:, :2].astype(np.float32)
    src = np.array([[0, 0], [side, 0], [side, side], [0, side]], np.float32)
    homography = cv2.getPerspectiveTransform(src, ideal)
    undistorted_img = cv2.warpPerspective(marker, homography, (w, h), borderValue=255)
    # sample the ideal image at the undistorted location of every distorted pixel
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 1, 2).astype(np.float32)
    und = cv2.undistortPoints(grid, k, np.array(dist), P=k).reshape(h, w, 2)
    return cv2.remap(undistorted_img, und[:, :, 0], und[:, :, 1], cv2.INTER_LINEAR, borderValue=255)


_DETECTOR = []


def _pupil_detector(pupil):
    # ONE detector for the whole session: pupil_apriltags' Detector.__del__
    # intermittently segfaults when instances are created and destroyed
    # repeatedly (observed with pupil-apriltags 1.0.4 / Python 3.13).  The
    # production localizer likewise keeps one detector for its lifetime.
    if not _DETECTOR:
        _DETECTOR.append(pupil.Detector(families="tag36h11"))
    return _DETECTOR[0]


def detect_translation(image, cam, undistort):
    pupil = pytest.importorskip("pupil_apriltags")
    from frc_perception.apriltag_locator import AprilTagLocalizer
    from frc_perception.config import AprilTagConfig

    locator = AprilTagLocalizer(AprilTagConfig(tag_size_m=TAG_SIZE), field_map=None)
    gray = np.ascontiguousarray(locator.undistort(image, cam) if undistort else image, dtype=np.uint8)
    detector = _pupil_detector(pupil)
    found = detector.detect(gray, estimate_tag_pose=True,
                            camera_params=(K["fx"], K["fy"], K["cx"], K["cy"]), tag_size=TAG_SIZE)
    assert found, "tag not detected"
    return np.asarray(found[0].pose_t).reshape(3)


def test_tag_pose_with_distortion_is_correct_only_after_undistortion():
    truth = np.array([0.55, 0.35, 1.6])  # off-centre, where barrel distortion bites
    image = render_distorted_tag(truth, DIST)
    cam = CameraConfig(name="c", width=640, height=480, dist_coeffs=DIST, **K)
    raw_error = np.linalg.norm(detect_translation(image, cam, undistort=False) - truth)
    fixed_error = np.linalg.norm(detect_translation(image, cam, undistort=True) - truth)
    assert fixed_error < 0.03
    assert raw_error > 3 * fixed_error  # ignoring distortion is measurably wrong


# ---------------------------------------------------------------------------
# Ranging: elevated bumper boxes
# ---------------------------------------------------------------------------


def synthetic_cam():
    return CameraConfig(name="c", width=640, height=480, fx=500, fy=500, cx=320, cy=240,
                        mount_x_m=0.2, mount_y_m=0.0, mount_z_m=0.5,
                        pitch_deg=15.0, yaw_deg=0.0, roll_deg=0.0)


def pixel_of(cam, x, y, z):
    point = invert_transform(camera_to_robot_transform(cam)) @ np.array([x, y, z, 1.0])
    return (500 * point[0] / point[2] + 320, 500 * point[1] / point[2] + 240)


@pytest.mark.parametrize("true_x,bumper_bottom", [(2.0, 0.08), (3.5, 0.08), (5.0, 0.12)])
def test_elevated_bumper_box_ranges_to_its_measured_position(true_x, bumper_bottom):
    cam = synthetic_cam()
    u, v = pixel_of(cam, true_x, 0.0, bumper_bottom)  # lower edge of the bumper box
    box = (u - 40, v - 30, u + 40, v)
    measured = estimate_ground_object(box, cam, RangingConfig(), contact_height_m=bumper_bottom)
    assumed = estimate_ground_object(box, cam, RangingConfig(), contact_height_m=None)
    assert measured.valid and measured.x_robot_m == pytest.approx(true_x, abs=0.01)
    assert not measured.contact_height_assumed
    # Ranging the same box at the floor plane OVER-estimates the distance
    assert assumed.contact_height_assumed
    assert assumed.x_robot_m > true_x * 1.05
