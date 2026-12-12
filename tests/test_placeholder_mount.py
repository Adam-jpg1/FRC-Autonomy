"""The colour camera is not bought yet: frc_7447 carries a PLACEHOLDER mount.

Answer 2 (Round 2): front-centre, 0.50 m high, 15 degrees down, 1280x800,
~70 degree HFOV, marked MUST INPUT.  The values exist so simulation can
range objects; --check must still say they are not measurements.
"""

from frc_perception.config import load_config, validate_config


def test_frc_7447_colour_camera_has_the_placeholder_mount():
    cam = load_config("frc_7447").cameras[0]
    assert cam.use_for_objects and not cam.use_for_apriltags
    assert (cam.mount_x_m, cam.mount_y_m, cam.mount_z_m) == (0.0, 0.0, 0.50)
    assert (cam.pitch_deg, cam.yaw_deg, cam.roll_deg) == (15.0, 0.0, 0.0)
    assert (cam.width, cam.height, cam.horizontal_fov_deg) == (1280, 800, 70.0)
    assert cam.mount_placeholder is True


def test_placeholder_mount_is_still_reported_as_must_input():
    issues = [i for i in validate_config(load_config("frc_7447")) if i.severity == "MUST INPUT"]
    hits = [i for i in issues if i.where == "cameras[cam0].mount" and "placeholder" in i.message]
    assert len(hits) == 1


def test_a_measured_mount_clears_the_placeholder_report():
    cfg = load_config("frc_7447")
    cfg.cameras[0].mount_placeholder = False
    assert not any("placeholder" in i.message for i in validate_config(cfg))
