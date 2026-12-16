"""Robot centre from the whole bumper box (robot_center_model = "box_fit").

The "footprint" model places the centre from the box's bottom-CENTRE pixel.
That pixel column and the box's lowest row come from different points of the
bumper (the lowest row is the nearest corner), so the estimate moves with the
robot's position in the image: a parked robot drifts by 0.1-0.3 m while our
robot only turns in place, which the tracker then reads as a 0.2-0.3 m/s
velocity.  "box_fit" fits a square bumper band to x1, x2, y1 and y2 instead.

Simulation geometry only: the sim camera draws the same square band, so the
noise-free fit is exact here.  Real bumpers, labels and lenses differ; the
fit falls back to the footprint estimate when the box does not fit.
"""

import math
import time
from dataclasses import replace

import numpy as np
import pytest

from frc_perception.app import PerceptionApp
from frc_perception.config import load_config
from frc_perception.geometry import robot_to_field
from frc_perception.nt_io import SimulatedNT
from frc_perception.robot_box_fit import fit_robot_center
from frc_perception.sim_camera import SimTruth, detections_for


def _setup(model):
    cfg = load_config("frc_7447")
    sc = replace(load_config("frc_7447").sim_camera, box_noise_px=0.0, detect_prob_near=1.0,
                 detect_prob_far=1.0, false_positives_per_frame=0.0)
    cfg.sim_camera = sc
    cfg.ranging.robot_center_model = model
    cfg.ranging.other_robot_half_side_m = sc.robot_bumper_size_m / 2
    cfg.ranging.robot_bumper_top_m = sc.bumper_top_m
    for key in ("robot", "bumper_blue", "bumper_red"):
        cfg.ranging.class_contact_height_m[key] = sc.bumper_bottom_m
    cam = replace(next(c for c in cfg.cameras if c.enabled and c.use_for_objects), backend="sim")
    cfg.cameras = [cam]
    return cfg, cam, PerceptionApp(cfg, nt=SimulatedNT())


def _centre_errors(model, robot, headings):
    cfg, cam, app = _setup(model)
    names = list(cfg.detector.class_names)
    out = []
    for hd in headings:
        pose = (4.0, 4.0, math.radians(hd))
        truth = SimTruth(pose=pose, fuel=(), robots=(robot,), time=0.0)
        dets = detections_for(truth, cam, cfg.sim_camera, names, np.random.default_rng(0), 1, 0.0)
        assert len(dets) == 1
        d = dets[0]
        if d.x1 <= 1 or d.x2 >= cam.width - 1:
            continue
        (obs,) = app._range_detections([d], cam)
        fx, fy = robot_to_field(obs.x_robot_m, obs.y_robot_m, *pose)
        out.append(math.hypot(fx - robot[0], fy - robot[1]))
    return out


HEADINGS = [-20, -15, -10, -5, 0, 5, 10, 15, 20]


@pytest.mark.parametrize("robot", [(6.5, 4.0, 0.3, True), (6.5, 4.0, 0.0, True),
                                   (5.8, 4.6, 0.7, False)])
def test_box_fit_centre_does_not_move_with_image_position(robot):
    footprint = _centre_errors("footprint", robot, HEADINGS)
    fitted = _centre_errors("box_fit", robot, HEADINGS)
    assert len(fitted) == len(footprint) >= 5
    # The bias this replaces (documents the defect, not a target).
    assert max(footprint) > 0.04
    assert max(fitted) < 0.02, fitted


def test_parked_robot_seen_while_we_turn_has_a_stable_centre():
    """Spread of the estimated centre over a +/-20 deg turn in place."""
    robot = (6.5, 4.0, 0.3, True)
    cfg, cam, app = _setup("box_fit")
    names = list(cfg.detector.class_names)
    pts = []
    for hd in HEADINGS:
        pose = (4.0, 4.0, math.radians(hd))
        truth = SimTruth(pose=pose, fuel=(), robots=(robot,), time=0.0)
        (d,) = detections_for(truth, cam, cfg.sim_camera, names, np.random.default_rng(0), 1, 0.0)
        (obs,) = app._range_detections([d], cam)
        pts.append(robot_to_field(obs.x_robot_m, obs.y_robot_m, *pose))
    xs, ys = zip(*pts)
    assert max(xs) - min(xs) < 0.03 and max(ys) - min(ys) < 0.03


def test_clipped_box_keeps_the_footprint_estimate():
    cfg, cam, app = _setup("box_fit")
    cfg_fp, cam_fp, app_fp = _setup("footprint")
    names = list(cfg.detector.class_names)
    pose = (4.0, 4.0, math.radians(30))
    truth = SimTruth(pose=pose, fuel=(), robots=((6.5, 4.0, 0.3, True),), time=0.0)
    (d,) = detections_for(truth, cam, cfg.sim_camera, names, np.random.default_rng(0), 1, 0.0)
    assert d.x2 >= cam.width - 1  # cut by the right image edge
    (a,) = app._range_detections([d], cam)
    (b,) = app_fp._range_detections([d], cam_fp)
    assert (a.x_robot_m, a.y_robot_m) == pytest.approx((b.x_robot_m, b.y_robot_m))
    assert a.partial and b.partial


def test_a_box_that_no_square_bumper_explains_is_rejected():
    cfg, cam, _app = _setup("box_fit")
    rng = cfg.ranging
    # Tall narrow box: no 0.86 m bumper band at any range has this shape.
    fit = fit_robot_center((600.0, 100.0, 640.0, 500.0), cam, 0.43, rng.class_contact_height_m["robot"]
                           or 0.04, rng.robot_bumper_top_m, (2.0, 0.0), max_rms_px=4.0)
    assert fit is None


def test_without_a_bumper_top_height_box_fit_falls_back():
    cfg, cam, app = _setup("box_fit")
    cfg.ranging.robot_bumper_top_m = None
    cfg_fp, cam_fp, app_fp = _setup("footprint")
    names = list(cfg.detector.class_names)
    pose = (4.0, 4.0, 0.2)
    truth = SimTruth(pose=pose, fuel=(), robots=((6.5, 4.0, 0.3, True),), time=0.0)
    (d,) = detections_for(truth, cam, cfg.sim_camera, names, np.random.default_rng(0), 1, 0.0)
    (a,) = app._range_detections([d], cam)
    (b,) = app_fp._range_detections([d], cam_fp)
    assert (a.x_robot_m, a.y_robot_m) == pytest.approx((b.x_robot_m, b.y_robot_m))


def test_box_fit_is_cheap_enough_for_the_control_cycle():
    cfg, cam, app = _setup("box_fit")
    names = list(cfg.detector.class_names)
    truth = SimTruth(pose=(4.0, 4.0, 0.1), fuel=(), robots=((6.5, 4.0, 0.3, True),), time=0.0)
    (d,) = detections_for(truth, cam, cfg.sim_camera, names, np.random.default_rng(0), 1, 0.0)
    app._range_detections([d], cam)
    n = 40
    t0 = time.perf_counter()
    for _ in range(n):
        app._range_detections([d], cam)
    per = (time.perf_counter() - t0) / n
    assert per < 0.004, per  # desktop; Jetson cost is unmeasured
