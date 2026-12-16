"""A robot pressed against our front bumper must still be observed.

Found while tracing crowd contacts (Phase 3 bench): a robot within
0.9-1.05 m of our centre (under 0.2 m of gap) fills the bottom of the image.
Its bumper box is cut by the image's lower edge, the ground-contact range is
refused (``outside_usable_image``) and no observation reaches the tracker,
so the robot closest to us is the one we stop seeing.

When the lower edge is clipped, the ground point under the image's bottom
row (at the class's measured contact height) bounds the near face: the
robot is at most that far.  It is reported as a PARTIAL observation (wide
occupancy around that point).  Without a measured contact height the
measurement stays refused (never a guessed range).
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from frc_perception.app import PerceptionApp
from frc_perception.config import load_config
from frc_perception.geometry import robot_to_field
from frc_perception.nt_io import SimulatedNT
from frc_perception.sim_camera import SimTruth, detections_for


def _setup(contact=True):
    cfg = load_config("frc_7447")
    sc = replace(cfg.sim_camera, box_noise_px=0.0, detect_prob_near=1.0,
                 detect_prob_far=1.0, false_positives_per_frame=0.0)
    cfg.sim_camera = sc
    cfg.ranging.robot_center_model = "footprint"
    cfg.ranging.other_robot_half_side_m = sc.robot_bumper_size_m / 2
    for key in ("robot", "bumper_blue", "bumper_red"):
        if contact:
            cfg.ranging.class_contact_height_m[key] = sc.bumper_bottom_m
        else:
            cfg.ranging.class_contact_height_m.pop(key, None)
    cam = replace(next(c for c in cfg.cameras if c.enabled and c.use_for_objects), backend="sim")
    cfg.cameras = [cam]
    return cfg, cam, PerceptionApp(cfg, nt=SimulatedNT())


def _observe(cfg, cam, app, robot, pose=(4.0, 4.0, 0.0)):
    truth = SimTruth(pose=pose, fuel=(), robots=(robot,), time=0.0)
    dets = detections_for(truth, cam, cfg.sim_camera, list(cfg.detector.class_names),
                          np.random.default_rng(0), 1, 0.0)
    assert len(dets) == 1
    return dets[0], app._range_detections(dets, cam)


@pytest.mark.parametrize("ahead,side,yaw", [(0.95, 0.0, 0.0), (0.9, -0.4, 0.0),
                                            (1.0, 0.1, 0.4), (0.95, 0.3, 1.2)])
def test_robot_with_clipped_lower_edge_is_still_observed(ahead, side, yaw):
    cfg, cam, app = _setup()
    robot = (4.0 + ahead, 4.0 + side, yaw, True)
    det, obs = _observe(cfg, cam, app, robot)
    assert det.y2 >= cam.height - cfg.ranging.robot_clip_margin_px  # the case under test
    assert len(obs) == 1
    fx, fy = robot_to_field(obs[0].x_robot_m, obs[0].y_robot_m, 4.0, 4.0, 0.0)
    err = math.hypot(fx - robot[0], fy - robot[1])
    assert obs[0].partial
    # The occupancy circle (extent radius) must still cover the true centre.
    assert err < obs[0].extent_radius_m
    # The bound is not beyond the robot: the reported visible point is no
    # farther ahead than the robot's centre (its near face is nearer still).
    assert obs[0].visible_x_robot_m <= ahead


def test_without_a_contact_height_a_clipped_robot_is_refused_not_guessed():
    cfg, cam, app = _setup(contact=False)
    det, obs = _observe(cfg, cam, app, (4.95, 4.0, 0.0, True))
    assert det.y2 >= cam.height - cfg.ranging.robot_clip_margin_px
    assert obs == []


def test_an_unclipped_robot_does_not_use_the_frame_bound():
    cfg, cam, app = _setup()
    det, obs = _observe(cfg, cam, app, (6.0, 4.3, 0.2, True))
    assert det.y2 < cam.height * cam.usable_bottom_max_frac
    assert app.range_frame_bottom == 0
    assert len(obs) == 1 and not obs[0].partial


def test_the_bound_counts_and_is_partial():
    cfg, cam, app = _setup()
    _observe(cfg, cam, app, (4.95, 4.0, 0.0, True))
    assert app.range_frame_bottom == 1


def test_box_jitter_near_the_frame_bottom_is_not_ranged_as_ground_contact():
    """Live crowd: noise lifted a clipped box 2-4 px off the frame edge and
    the edge was ranged as the robot's contact, 0.25-0.9 m off."""
    from dataclasses import replace as _r
    cfg, cam, app = _setup()
    robot = (4.95, 4.0, 0.0, True)
    det, _ = _observe(cfg, cam, app, robot)
    lifted = _r(det, y2=cam.height - 4.0)
    (obs,) = app._range_detections([lifted], cam)
    assert obs.partial
    fx, fy = robot_to_field(obs.x_robot_m, obs.y_robot_m, 4.0, 4.0, 0.0)
    assert math.hypot(fx - robot[0], fy - robot[1]) < obs.extent_radius_m


@pytest.mark.parametrize("ahead,side,yaw", [(0.95, 0.0, 0.0), (0.9, -0.4, 0.0),
                                            (1.0, 0.1, 0.4), (0.95, 0.3, 1.2)])
def test_a_clipped_robot_is_not_placed_over_our_own_centre(ahead, side, yaw):
    """Crossing regression: the wide partial circle around the frame-bottom
    bound covered our own centre, so every clipped robot became a deep
    overlap and the planner refused to start (0 fuel in 10 crossing trials).
    The robot's near face lies between our own bumper and the bound."""
    cfg, cam, app = _setup()
    det, (obs,) = _observe(cfg, cam, app, (4.0 + ahead, 4.0 + side, yaw, True))
    assert math.hypot(obs.x_robot_m, obs.y_robot_m) > obs.extent_radius_m
    fx, fy = robot_to_field(obs.x_robot_m, obs.y_robot_m, 4.0, 4.0, 0.0)
    assert math.hypot(fx - 4.0 - ahead, fy - 4.0 - side) < obs.extent_radius_m
