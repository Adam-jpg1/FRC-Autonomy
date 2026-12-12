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
    # Changed requirement (Round 2 answer 2): the camera now carries a
    # PLACEHOLDER mount for simulation, but it is still not a measurement
    # and is still reported as MUST INPUT.
    cam = load_config("frc_7447").enabled_cameras[0]
    assert cam.mount_placeholder is True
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


# -- K9: values confirmed from the team's code -------------------------------

TEAM_VALUES = {
    "networktables.team_number": 7447,
    "localization.apriltag.field_variant": "welded",
    "navigation.own_robot_radius_m": pytest.approx(0.5 * (0.84 ** 2 + 0.86 ** 2) ** 0.5),
    "navigation.robot_top_speed_mps": 4.94,
    "controller.full_scale_speed_mps": 4.94,
    "controller.full_scale_omega_radps": pytest.approx(6.283, abs=1e-3),
    "navigation.max_speed_mps": 3.5,
    "navigation.max_accel_mps2": 4.5,
}


def _get(cfg, dotted):
    obj = cfg
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def test_k9_team_values_and_their_sources():
    cfg = load_config("frc_7447")
    for field, expected in TEAM_VALUES.items():
        assert _get(cfg, field) == expected, field
        source = cfg.value_sources.get(field, "")
        assert "2026-rebuilt" in source or "Round 2 task" in source, (field, source)


def test_k9_check_reports_them_as_pass(capsys):
    import run

    report = run.CheckReport()
    run.check_team_values(load_config("frc_7447"), report)
    passed = {name for status, name, _ in report.results if status == run.PASS}
    assert set(TEAM_VALUES) <= passed
    assert not [r for r in report.results if r[0] != run.PASS]


def test_k9_unconfirmed_physical_values_stay_unfilled():
    cfg = load_config("frc_7447")
    assert cfg.navigation.max_decel_mps2 == load_config("frc_dual_color").navigation.max_decel_mps2
    assert "navigation.max_decel_mps2" not in cfg.value_sources
    assert cfg.enabled_cameras[0].mount_placeholder is True  # placeholder, not measured
    assert not any(k.startswith("cameras") for k in cfg.value_sources)
