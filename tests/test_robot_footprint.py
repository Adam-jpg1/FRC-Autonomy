"""Phase 2B: robot centre and occupied extent (audit M8).

Reproduction first: through Phase 1 a robot obstacle was placed at the
ranged VISIBLE bumper point.  The sim camera + real ranging code put a parked
robot 0.22-0.50 m short of its centre, leaving its far half outside the
obstacle disc (docs/NEXT_PHASES_NOTES.md, parked blocker).
"""
import math

import numpy as np
import pytest

from frc_perception.robot_footprint import (
    box_clearance, enclosing_radius, estimate_center, partial_enclosing_radius, square_corners)

H = 0.43  # sim bumper half side


# ---------------------------------------------------------------- pure math

@pytest.mark.parametrize("heading", np.linspace(0.0, math.pi / 2, 13))
@pytest.mark.parametrize("bearing", [0.0, 0.3, -0.6, 1.2])
def test_disc_contains_footprint_for_every_orientation(heading, bearing):
    """Seen along any ray, at any orientation, the whole robot is inside the disc."""
    rng = 4.0
    cx, cy = rng * math.cos(bearing), rng * math.sin(bearing)
    corners = square_corners(cx, cy, heading, H)
    # Visible point: nearest point of the footprint along the view ray
    # (the box bottom-centre of the near face/corner).
    ux, uy = math.cos(bearing), math.sin(bearing)
    near = min(corners, key=lambda p: p[0] * ux + p[1] * uy)
    along = near[0] * ux + near[1] * uy
    # Face-on: the near "point" on the ray is the face centre.
    vx, vy = along * ux, along * uy
    est = estimate_center(vx, vy, 0.0, 0.0, H)
    for px, py in corners:
        assert math.hypot(px - est.center_x_m, py - est.center_y_m) <= est.extent_radius_m + 1e-9
    assert math.hypot(est.center_x_m - cx, est.center_y_m - cy) <= est.center_uncertainty_m + 0.21 * H


def test_offset_is_along_the_ray_from_the_lens_not_the_robot_origin():
    est = estimate_center(3.0, 1.0, 0.3, 1.0, H)  # camera offset sideways
    assert est.center_y_m == pytest.approx(1.0)
    assert est.center_x_m > 3.0


def test_partial_box_keeps_visible_point_and_widens_extent():
    est = estimate_center(3.0, 0.5, 0.0, 0.0, H, partial=True)
    assert (est.center_x_m, est.center_y_m) == (3.0, 0.5)
    assert est.extent_radius_m == pytest.approx(partial_enclosing_radius(H))
    assert est.partial


def test_unknown_size_smaller_assumption_undercovers_and_is_detectable():
    """A larger real robot than assumed is NOT covered: the assumption matters."""
    assumed, real = 0.35, 0.50
    est = estimate_center(3.0, 0.0, 0.0, 0.0, assumed)
    corners = square_corners(3.0 + real * math.sqrt(2), 0.0, math.pi / 4, real)
    worst = max(math.hypot(px - est.center_x_m, py - est.center_y_m) for px, py in corners)
    assert worst > est.extent_radius_m
    # With the right assumption it is covered.
    est2 = estimate_center(3.0, 0.0, 0.0, 0.0, real)
    assert max(math.hypot(px - est2.center_x_m, py - est2.center_y_m)
               for px, py in corners) <= est2.extent_radius_m + 1e-9


def test_enclosing_radius_values():
    assert enclosing_radius(H) == pytest.approx(H * (math.sqrt(2) + (math.sqrt(2) - 1) / 2))


def test_box_clearance_sign():
    assert box_clearance(0, 0, 0, (0.43, 0.42), 1.0, 0, 0, (0.43, 0.43)) == pytest.approx(0.14)
    assert box_clearance(0, 0, 0, (0.43, 0.42), 0.8, 0, 0, (0.43, 0.43)) < 0


# --------------------------------------------- through the sim camera + ranging

def _cfg():
    from frc_perception.config import load_config
    cfg = load_config()
    cfg.ranging.robot_center_model = "footprint"
    cfg.ranging.other_robot_half_side_m = H
    for k in ("robot", "bumper_blue", "bumper_red"):
        cfg.ranging.class_contact_height_m[k] = cfg.sim_camera.bumper_bottom_m
    sc = cfg.sim_camera
    sc.box_noise_px = 0.0
    sc.false_positives_per_frame = 0.0
    return cfg


def _field_estimates(cfg, pose, robots):
    from frc_perception.app import _range_one, footprint_fields, robot_footprint_from_range
    from frc_perception.geometry import robot_to_field
    from frc_perception.sim_camera import SimTruth, detections_for
    cam = cfg.cameras[0]
    truth = SimTruth(pose, (), tuple(robots), 0.0)
    out = []
    for d in detections_for(truth, cam, cfg.sim_camera, ["fuel", "robot"], np.random.default_rng(1)):
        if d.class_name != "robot":
            continue
        hit = _range_one(d, cam, cfg.ranging, None, cfg.sim_camera.bumper_bottom_m)
        if not hit.valid:
            continue
        fp = robot_footprint_from_range(d, hit, cam, H, cfg.ranging, cfg.sim_camera.bumper_bottom_m)
        f = footprint_fields(fp)
        cx, cy = robot_to_field(f["x_robot_m"], f["y_robot_m"], *pose)
        vx, vy = robot_to_field(fp.visible_x_m, fp.visible_y_m, *pose)
        out.append((cx, cy, fp.extent_radius_m, vx, vy, fp.partial))
    return out


def _covers(est, robot):
    cx, cy, r = est[:3]
    return all(math.hypot(px - cx, py - cy) <= r + 0.03
               for px, py in square_corners(robot[0], robot[1], robot[2], H))


@pytest.mark.parametrize("name,robot", [
    ("front_facing", (7.3, 3.8, 0.0)),
    ("side_facing", (7.3, 3.8, math.pi / 2)),
    ("angled", (7.3, 3.8, 0.3)),
    ("corner_facing", (7.3, 3.8, math.pi / 4)),
])
def test_parked_robot_centre_and_extent(name, robot):
    cfg = _cfg()
    for pose in [(4.5, 3.8, 0.0), (5.0, 2.6, 0.45), (4.2, 5.0, -0.5)]:
        ests = _field_estimates(cfg, pose, [robot + (False,)])
        assert ests, f"{name}: robot not detected from {pose}"
        est = ests[0]
        err = math.hypot(est[0] - robot[0], est[1] - robot[1])
        assert err < 0.12, f"{name} from {pose}: centre error {err:.3f} m"
        assert _covers(est, robot), f"{name} from {pose}: footprint not covered"
        # The visible point is reported separately and lies on the near side.
        assert math.hypot(est[3] - pose[0], est[4] - pose[1]) < math.hypot(robot[0] - pose[0], robot[1] - pose[1])


def test_legacy_near_face_model_reproduces_the_bias():
    """Reproduction of the Phase 1 defect with the preserved legacy model."""
    from frc_perception.app import _range_one
    from frc_perception.config import load_config
    from frc_perception.geometry import robot_to_field
    from frc_perception.sim_camera import SimTruth, detections_for
    cfg = load_config()
    cfg.ranging.robot_center_model = "near_face"
    cfg.sim_camera.box_noise_px = 0.0
    cam = cfg.cameras[0]
    pose = (5.5, 3.8, 0.0)
    det, = [d for d in detections_for(SimTruth(pose, (), ((7.3, 3.8, math.pi / 4, False),), 0.0), cam,
                                      cfg.sim_camera, ["robot"], np.random.default_rng(0))]
    hit = _range_one(det, cam, cfg.ranging, None, cfg.ranging.class_contact_height_m.get("robot"))
    x, _ = robot_to_field(hit.x_robot_m, hit.y_robot_m, *pose)
    assert 7.3 - x > 0.3  # obstacle placed > 0.3 m short of the centre
    # ... and the configured 0.55 m disc misses the far corner (7.3 + 0.61).
    assert x + cfg.navigation.opponent_radius_m < 7.3 + H * math.sqrt(2)


def test_unseen_rear_portion_is_occupied():
    """A robot seen only from its front: its rear (never observed) is inside the disc."""
    cfg = _cfg()
    robot = (7.3, 3.8, 0.0)
    est, = _field_estimates(cfg, (4.5, 3.8, 0.0), [robot + (False,)])
    rear = (robot[0] + H, robot[1])
    assert math.hypot(rear[0] - est[0], rear[1] - est[1]) < est[2]


def test_partially_clipped_robot_is_marked_partial_and_covered():
    cfg = _cfg()
    cam = cfg.cameras[0]
    # Put the robot at the edge of the field of view.
    half_fov = math.radians(cam.hfov_deg if getattr(cam, "hfov_deg", None) else 35.0)
    pose = (4.5, 3.8, 0.0)
    for bearing in np.linspace(0.45, 0.75, 16):
        robot = (pose[0] + 2.0 * math.cos(bearing), pose[1] + 2.0 * math.sin(bearing), 0.2)
        ests = _field_estimates(cfg, pose, [robot + (False,)])
        clipped = [e for e in ests if e[5]]
        if clipped:
            assert _covers(clipped[0], robot)
            return
    pytest.skip(f"no clipped detection produced at this mount (half fov {half_fov:.2f})")


def test_two_adjacent_robots_merged_into_one_box_stay_covered():
    """Two touching robots producing ONE observation: merged extent covers both."""
    from frc_perception.types import FieldObservation, ObjectRole
    from frc_perception.world_model import _merged_extent
    a = FieldObservation("cam0", 0.0, "robot", ObjectRole.UNKNOWN, 0.9, 7.3, 3.4, 3.0,
                         extent_radius_m=enclosing_radius(H))
    b = FieldObservation("cam0", 0.0, "robot", ObjectRole.UNKNOWN, 0.9, 7.3, 4.26, 3.0,
                         extent_radius_m=enclosing_radius(H))
    x, y = 7.3, 3.83
    r = _merged_extent([a, b], x, y)
    for robot in [(7.3, 3.4, 0.0), (7.3, 4.26, 0.0)]:
        for px, py in square_corners(*robot, H):
            assert math.hypot(px - x, py - y) <= r


def test_one_robot_two_bumper_faces_merge_to_one_track():
    """Corner-on robot detected as two faces by one camera: one physical track."""
    from frc_perception.config import WorldModelConfig
    from frc_perception.types import FieldObservation, ObjectRole
    from frc_perception.world_model import WorldModel
    wm = WorldModel(WorldModelConfig())
    r = enclosing_radius(H)
    for k in range(3):
        t = 0.05 * k
        wm.update([FieldObservation("cam0", t, "robot", ObjectRole.UNKNOWN, 0.9, 7.22, 3.75, 3.0,
                                    frame_sequence=k, extent_radius_m=r),
                   FieldObservation("cam0", t, "robot", ObjectRole.UNKNOWN, 0.9, 7.36, 3.88, 3.0,
                                    frame_sequence=k, extent_radius_m=r)], t)
    robots = wm.robots(0.1)
    assert len(robots) == 1
    assert robots[0].radius_m >= r


def test_robot_near_field_boundary_extent_is_kept():
    """Near a wall the disc may extend past the boundary; it is never shrunk."""
    cfg = _cfg()
    robot = (7.3, 0.5, 0.0)
    ests = _field_estimates(cfg, (5.0, 1.5, -0.4), [robot + (False,)])
    assert ests
    assert _covers(ests[0], robot)
    assert ests[0][2] == pytest.approx(enclosing_radius(H))


def test_track_extent_published_and_used_by_planner():
    """Jetson/Robots and the planner both use the track's own extent."""
    from frc_perception.config import NavigationConfig
    from frc_perception.crossing import robot_radius
    from frc_perception.types import ObjectRole, Track
    cfg = NavigationConfig()
    t = Track(1, "robot", ObjectRole.UNKNOWN, 7.3, 3.8, radius_m=0.70)
    assert robot_radius(t, cfg) == pytest.approx(0.70)
    t.radius_m = None
    assert robot_radius(t, cfg) == pytest.approx(cfg.opponent_radius_m)
    t.radius_m = 0.1  # never smaller than the configured radius
    assert robot_radius(t, cfg) == pytest.approx(cfg.opponent_radius_m)


@pytest.mark.parametrize("heading", [0.0, 0.3, math.pi / 4, math.pi / 2])
def test_clipped_robot_centre_uses_its_visible_edge(heading):
    """A box cut by the image edge still has one true silhouette edge.

    Placing the centre at the clipped box's bottom-centre put it 0.5-0.7 m off
    (and flipping between clipped and unclipped frames corrupted velocity).
    """
    cfg = _cfg()
    pose = (4.5, 3.8, 0.0)
    errors = []
    for side in (1, -1):
        for bearing in np.linspace(0.40, 0.80, 21):
            robot = (pose[0] + 2.4 * math.cos(bearing), pose[1] + side * 2.4 * math.sin(bearing), heading)
            for est in _field_estimates(cfg, pose, [robot + (False,)]):
                if est[5]:
                    errors.append(math.hypot(est[0] - robot[0], est[1] - robot[1]))
                    assert _covers(est, robot)
    assert errors, "no clipped detection produced"
    # Before: 0.5-0.7 m and the robot was not always covered.  The residual
    # grows as more of the robot leaves the frame (the box bottom is then no
    # longer its nearest contact point); the tracker down-weights these.
    assert max(errors) < 0.45, f"clipped centre errors {sorted(errors)[-3:]}"
    assert sorted(errors)[len(errors) // 2] < 0.35


def test_box_a_few_pixels_inside_the_edge_counts_as_clipped():
    """Box noise moves a clipped edge inward; that box is still clipped."""
    from frc_perception.app import robot_footprint_from_range
    from frc_perception.types import Detection
    cfg = _cfg()
    cam = cfg.cameras[0]
    from frc_perception.app import _range_one
    det = Detection("robot", 0.9, cam.width - 260.0, 300.0, cam.width - 3.0, 420.0, cam.name, 1, 0.0)
    hit = _range_one(det, cam, cfg.ranging, None, cfg.sim_camera.bumper_bottom_m)
    assert hit.valid
    fp = robot_footprint_from_range(det, hit, cam, H, cfg.ranging, cfg.sim_camera.bumper_bottom_m)
    assert fp.partial
