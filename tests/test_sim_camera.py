"""The frame-free simulated colour camera (camera.backend = "sim").

It turns simulator ground truth into the same ``Detection`` boxes YOLO would
produce, through the configured intrinsics and mount, so everything
downstream (ranging, H7 rejection, tracking, navigation) is the real code.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from frc_perception import geometry
from frc_perception.config import (
    CLASS_BUMPER_BLUE,
    CLASS_BUMPER_RED,
    CLASS_FUEL,
    CLASS_ROBOT,
    CameraConfig,
    SimCameraConfig,
)
from frc_perception.sim_camera import SimDetector, SimFrameSource, SimTruth, detections_for

LEGACY = (CLASS_FUEL, CLASS_BUMPER_BLUE, CLASS_BUMPER_RED)
SINGLE = (CLASS_FUEL, CLASS_ROBOT)
FUEL_R = 0.075


def _cam(**kw) -> CameraConfig:
    base = dict(name="cam0", backend="sim", width=1280, height=800, horizontal_fov_deg=70.0,
                mount_x_m=0.0, mount_y_m=0.0, mount_z_m=0.50, pitch_deg=15.0, yaw_deg=0.0,
                roll_deg=0.0, use_for_objects=True, use_for_apriltags=False)
    base.update(kw)
    return CameraConfig(**base)


def _perfect() -> SimCameraConfig:
    """No noise, no misses, no false positives: geometry only."""
    return SimCameraConfig(seed=1, box_noise_px=0.0, detect_prob_near=1.0, detect_prob_far=1.0,
                           false_positives_per_frame=0.0, frame_drop_prob=0.0,
                           latency_mean_s=0.0, latency_jitter_s=0.0)


def _truth(pose=(2.0, 4.0, 0.0), fuel=(), robots=()) -> SimTruth:
    return SimTruth(pose=pose, fuel=tuple(fuel), robots=tuple(robots), time=0.0)


def _rng(seed=0):
    return np.random.default_rng(seed)


def _bottom_centre(det):
    return (det.x1 + det.x2) / 2.0, det.y2


def test_fuel_in_view_ranges_back_to_its_true_floor_position():
    cam, sc = _cam(), _perfect()
    truth = _truth(fuel=[(4.0, 4.3, FUEL_R)])  # 2.0 m ahead, 0.3 m left
    dets = detections_for(truth, cam, sc, LEGACY, _rng())
    assert [d.class_name for d in dets] == [CLASS_FUEL]
    px, py = _bottom_centre(dets[0])
    hit = geometry.ground_intersection(px, py, cam, 0.0)
    assert hit is not None
    # The box bottom-centre is the ball's lowest visible silhouette point, a
    # little in front of the contact point; within a ball radius is right.
    assert hit[0] == pytest.approx(2.0, abs=FUEL_R)
    assert hit[1] == pytest.approx(0.3, abs=0.02)
    assert px < cam.width / 2.0  # physically LEFT appears on image left


def test_objects_behind_or_outside_the_field_of_view_are_not_seen():
    cam, sc = _cam(), _perfect()
    truth = _truth(fuel=[(1.0, 4.0, FUEL_R), (3.0, 7.5, FUEL_R)])  # behind; 80 deg to the left
    assert detections_for(truth, cam, sc, LEGACY, _rng()) == []


def test_mount_yaw_rotates_what_the_camera_sees():
    sc = _perfect()
    truth = _truth(fuel=[(2.0, 6.0, FUEL_R)])  # 2 m directly LEFT of the robot
    assert detections_for(truth, _cam(), sc, LEGACY, _rng()) == []
    assert len(detections_for(truth, _cam(yaw_deg=90.0), sc, LEGACY, _rng())) == 1


def test_a_ball_hidden_behind_a_nearer_robot_is_not_detected():
    cam, sc = _cam(), _perfect()
    robot = (3.5, 4.0, 0.0, True)
    hidden = (5.0, 4.0, FUEL_R)
    beside = (5.0, 5.6, FUEL_R)
    dets = detections_for(_truth(fuel=[hidden, beside], robots=[robot]), cam, sc, LEGACY, _rng())
    fuel = [d for d in dets if d.class_name == CLASS_FUEL]
    assert len(fuel) == 1
    px, _ = _bottom_centre(fuel[0])
    assert px < cam.width / 2.0  # the one we see is the one on the left


def test_bumper_class_follows_alliance_and_single_mode_uses_robot():
    cam, sc = _cam(), _perfect()
    truth = _truth(robots=[(4.5, 3.4, 0.0, True), (4.5, 4.8, 0.0, False)])
    by_x = sorted(detections_for(truth, cam, sc, LEGACY, _rng()), key=lambda d: d.x1)
    # The blue robot is on our LEFT (y=4.8), so it appears on image left.
    assert [d.class_name for d in by_x] == [CLASS_BUMPER_BLUE, CLASS_BUMPER_RED]
    names = sorted(d.class_name for d in detections_for(truth, cam, sc, SINGLE, _rng()))
    assert names == [CLASS_ROBOT, CLASS_ROBOT]


def test_lifted_fuel_is_still_detected_but_ranges_to_the_wrong_floor_point():
    """A ball in a hopper or in the air is seen like the real camera sees it."""
    cam, sc = _cam(), _perfect()
    airborne = _truth(fuel=[(4.0, 4.0, 0.45)])
    dets = detections_for(airborne, cam, sc, LEGACY, _rng())
    assert len(dets) == 1
    px, py = _bottom_centre(dets[0])
    hit = geometry.ground_intersection(px, py, cam, 0.0)
    assert hit is None or hit[0] > 2.5  # ground ranging puts it far beyond 2.0 m


def test_misses_and_false_positives_follow_their_rates():
    cam = _cam()
    sc = replace(_perfect(), detect_prob_near=0.7, detect_prob_far=0.7,
                 false_positives_per_frame=0.2)
    truth = _truth(fuel=[(4.0, 4.0, FUEL_R)])
    rng = _rng(7)
    hits = fps = 0
    for _ in range(2000):
        dets = detections_for(truth, cam, sc, LEGACY, rng)
        hits += any(d.confidence >= 0.5 and abs((d.x1 + d.x2) / 2 - cam.width / 2) < 30 for d in dets)
        fps += sum(1 for d in dets if d.confidence < 0.5)
    assert 0.65 < hits / 2000 < 0.75
    assert 0.15 < fps / 2000 < 0.25


def test_detection_probability_falls_with_distance():
    cam = _cam(pitch_deg=5.0)
    sc = replace(_perfect(), detect_prob_near=0.95, detect_prob_far=0.40,
                 near_range_m=1.0, far_range_m=6.0)
    rng = _rng(3)
    def rate(x):
        return sum(bool(detections_for(_truth(fuel=[(2.0 + x, 4.0, FUEL_R)]), cam, sc, LEGACY, rng))
                   for _ in range(1000)) / 1000
    assert rate(1.5) > rate(5.5) + 0.3


def test_same_seed_same_detections():
    cam = _cam()
    sc = replace(_perfect(), box_noise_px=2.0, detect_prob_near=0.8, false_positives_per_frame=0.3)
    truth = _truth(fuel=[(4.0, 4.0, FUEL_R), (4.5, 3.5, FUEL_R)], robots=[(5.0, 5.0, 1.0, False)])
    a = [detections_for(truth, cam, sc, LEGACY, _rng(11)) for _ in range(3)]
    b = [detections_for(truth, cam, sc, LEGACY, _rng(11)) for _ in range(3)]
    assert [[(d.class_name, d.x1, d.y2) for d in f] for f in a] == \
           [[(d.class_name, d.x1, d.y2) for d in f] for f in b]


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_frame_source_releases_frames_after_latency_stamped_with_capture_time():
    clock = _Clock()
    truth = _truth(fuel=[(4.0, 4.0, FUEL_R)])
    sc = replace(_perfect(), fps=20.0, latency_mean_s=0.040)
    truth = replace(truth, time=clock.t)
    src = SimFrameSource(_cam(), sc, feed=lambda: truth, clock=clock, freshness_s=0.5)
    src.poll()  # captures at t=100.000
    assert src.read_latest() is None  # not delivered yet
    clock.t = 100.041
    src.poll()
    frame = src.read_latest()
    assert frame is not None
    assert frame.timestamp == pytest.approx(100.000)
    assert frame.receive_time == pytest.approx(100.040)  # capture + latency
    assert frame.image.shape == (800, 1280, 3)  # what the scheduler reads for image size
    dets = SimDetector(LEGACY, sc).predict(frame, frame.camera_id, frame.timestamp)
    assert [d.class_name for d in dets] == [CLASS_FUEL]
    assert dets[0].capture_timestamp == pytest.approx(100.000)


def test_no_ground_truth_means_no_frames():
    clock = _Clock()
    src = SimFrameSource(_cam(), _perfect(), feed=lambda: None, clock=clock, freshness_s=0.5)
    for _ in range(5):
        clock.t += 0.05
        src.poll()
    assert src.read_latest() is None
    assert not src.health().healthy
    assert "ground truth" in src.health().last_error


def test_dropped_frames_are_never_delivered():
    clock = _Clock()
    truth = _truth()
    sc = replace(_perfect(), fps=20.0, frame_drop_prob=1.0)
    truth = replace(truth, time=clock.t)
    src = SimFrameSource(_cam(), sc, feed=lambda: truth, clock=clock, freshness_s=0.5)
    for _ in range(10):
        clock.t += 0.05
        src.poll()
    assert src.read_latest() is None


def test_ground_truth_is_only_used_by_the_sim_camera():
    """Spec 4.5: no module in the decision pipeline may read simulator truth."""
    import pathlib
    root = pathlib.Path(geometry.__file__).parent
    allowed = {"sim_camera.py", "nt_io.py", "app.py", "config.py"}
    offenders = [p.name for p in root.glob("*.py")
                 if p.name not in allowed and "SimTruth" in p.read_text()]
    assert offenders == []
    app = (root / "app.py").read_text()
    # app.py only constructs the sim camera from it; it never reads its fields.
    assert ".fuel" not in app.replace("self.cfg", "") or "truth.fuel" not in app
    assert "truth.robots" not in app and "truth.pose" not in app


def test_validation_rules_for_simulated_cameras():
    from frc_perception.config import load_config, validate_config

    def issues(cfg):
        return {(i.where, i.severity) for i in validate_config(cfg)}

    cfg = load_config("frc_7447")
    cfg.cameras[0].backend = "sim"
    found = issues(cfg)
    assert any(w == "cameras[cam0].backend" for w, _ in found)  # flagged as simulated
    cfg.cameras[0].use_for_apriltags = True
    assert any(w == "cameras[cam0].use_for_apriltags" for w, _ in issues(cfg))


def test_app_uses_the_sim_detector_and_frames_for_sim_cameras():
    from frc_perception.app import PerceptionApp
    from frc_perception.config import load_config
    from frc_perception.nt_io import SimulatedNT

    cfg = load_config("frc_7447")
    cfg.cameras[0].backend = "sim"
    app = PerceptionApp(cfg, nt=SimulatedNT())
    assert type(app.detector).__name__ == "SimDetector"
    assert type(app.cameras.sources[0]).__name__ == "SimFrameSource"
    assert cfg.networktables.read_sim_truth is True
    assert app.cameras.sources[0].feed() is None  # SimulatedNT has no simulator truth


def test_paused_world_and_clock_stall_do_not_create_new_exposures():
    clock = _Clock()
    sample = replace(_truth(), time=100., sequence=1)
    src = SimFrameSource(_cam(), _perfect(), lambda: sample, clock)
    src.poll()
    first = src.read_latest()
    clock.t += 30
    src.poll()
    assert src.read_latest() is first
    assert not src.health().healthy
    sample = replace(sample, time=clock.t, sequence=2)
    src.poll()
    clock.t += .1
    src.poll()
    assert src.read_latest().seq == first.seq + 1
    assert src.read_latest().timestamp == sample.time


def test_batch_projection_matches_scalar_with_near_plane_and_distortion():
    from frc_perception.sim_camera import _Projector, _SPHERE_DIRS
    cam = _cam(dist_coeffs=[.11, -.05, .01, -.015, .02])
    proj = _Projector(cam, (3., 4., .3))
    centers = np.random.default_rng(31).uniform([1., 0., 0.], [10., 8., .6], (300, 3))
    points = centers[:, None, :] + .075 * _SPHERE_DIRS
    expected = list(map(proj.box, points))
    actual = list(proj.boxes(points))
    assert len(actual) == len(expected)
    for batch, scalar in zip(actual, expected):
        if scalar is None:
            assert batch is None
        else:
            assert batch == pytest.approx(scalar, abs=1e-8)


@pytest.mark.parametrize("side", [-1,1])
def test_mirrored_mount_and_chassis_heading_preserve_intake_side(side):
    import math
    h=math.radians(30)*side
    x,y=2.0,side*.35
    cam=_cam(mount_x_m=.18,mount_y_m=.09*side,yaw_deg=8*side)
    world=(4+x*math.cos(h)-y*math.sin(h),3+x*math.sin(h)+y*math.cos(h),FUEL_R)
    detections=detections_for(_truth((4.,3.,h),[world]),cam,_perfect(),LEGACY,_rng())
    assert len(detections)==1
    hit=geometry.ground_intersection(*_bottom_centre(detections[0]),cam,0.)
    assert hit[0]==pytest.approx(x,abs=FUEL_R)
    assert hit[1]==pytest.approx(y,abs=.025)


@pytest.mark.parametrize("yaw", [0., 180.])
def test_visible_bumper_ranges_to_center_in_camera_frame(yaw):
    from frc_perception.app import _range_one
    from frc_perception.config import RangingConfig
    cam = _cam(yaw_deg=yaw, mount_x_m=.1)
    sign = 1 if yaw == 0 else -1
    sc = _perfect()
    truth = _truth(robots=[(2.1 + sign * 2., 4., 0., True)])
    det, = detections_for(truth, cam, sc, SINGLE, _rng())
    # The fixed face-to-centre offset is the LEGACY model; Phase 2's default
    # footprint model is covered in tests/test_robot_footprint.py.
    cfg = RangingConfig(robot_face_to_center_m=.43, robot_center_model="near_face")
    estimate = _range_one(det, cam, cfg, None, sc.bumper_bottom_m)
    assert estimate.valid
    assert estimate.x_robot_m == pytest.approx(.1 + sign * 2., abs=.015)


@pytest.mark.parametrize("side", [-1, 1])
def test_crossing_visibility_before_entry(side):
    from frc_perception.config import split_sim_cameras
    front = _cam()
    truth = _truth((6., 3.8, 0.), robots=[(7.4, 3.8 + side*2.8, 0., True)])
    assert not detections_for(truth, front, _perfect(), LEGACY, _rng())
    cams = split_sim_cameras(front, 30)
    assert any(detections_for(truth, c, _perfect(), LEGACY, _rng()) for c in cams)
    assert all(c.horizontal_fov_deg == front.horizontal_fov_deg for c in cams)
    with pytest.raises(ValueError):
        split_sim_cameras(front, 35)
