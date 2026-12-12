"""K3 + K9: the default profile for team 7447's robot.

The two Arducam B0332 mono cameras are the team's PhotonVision cameras
(APRILTAG_LEFT / APRILTAG_RIGHT); PhotonVision owns them and the Jetson
never opens them.  The Jetson owns exactly one new front-facing colour
camera (Arducam B0385, OV9782) for objects.  The pose comes from the
team's estimator (external mode).
"""

import pytest

from frc_perception.config import DEFAULT_PROFILE, PROFILES, load_config, validate_config


def test_default_profile_is_the_team_robot():
    assert DEFAULT_PROFILE == "frc_7447" and "frc_7447" in PROFILES
    assert load_config().profile == "frc_7447"


def test_k3_one_colour_object_camera_and_no_jetson_tag_cameras():
    cfg = load_config("frc_7447")
    cams = cfg.enabled_cameras
    assert len(cams) == 1
    cam = cams[0]
    assert cam.use_for_objects is True and cam.use_for_apriltags is False
    assert cam.color_mode == "color"
    assert "B0385" in cam.model
    assert cfg.localization.mode == "external"
    assert cfg.networktables.legacy_odometry_topics is False


def test_k3_mount_stays_unmeasured():
    cam = load_config("frc_7447").enabled_cameras[0]
    assert (cam.mount_x_m, cam.mount_y_m, cam.mount_z_m) == (0.0, 0.0, 0.0)
    assert cam.pitch_deg is None and cam.yaw_deg is None and cam.roll_deg is None
    issues = [i for i in validate_config(load_config("frc_7447")) if i.severity == "MUST INPUT"]
    assert any("cam0" in i.where or "cam0" in i.message for i in issues)


def test_k3_warns_when_a_jetson_camera_solves_tags_in_external_mode():
    cfg = load_config("frc_7447")
    cfg.cameras[0].use_for_apriltags = True
    warnings = [i for i in validate_config(cfg)
                if i.severity == "WARNING" and i.where == "localization.mode"]
    assert warnings and "PhotonVision" in warnings[0].message


def test_k3_no_warning_in_fused_mode():
    cfg = load_config("rover_mono")
    assert not [i for i in validate_config(cfg)
                if i.severity == "WARNING" and i.where == "localization.mode"]


def test_existing_profiles_are_unchanged():
    dual = load_config("frc_dual_color")
    assert len(dual.enabled_cameras) == 2
    assert dual.localization.mode == "fused"
    assert load_config("rover_mono").localization.mode == "fused"
