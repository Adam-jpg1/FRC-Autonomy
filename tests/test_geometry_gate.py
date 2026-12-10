"""The geometry gate on the FINAL published command (review regression).

Checkpoint e220db8 put the gate inside PlanningNavigator, but
``build_navigator`` returns the legacy reactive navigator when geometry is
missing (or when ``navigation.mode == "reactive"``), so the gate was
bypassed.  The gate now sits in PerceptionApp between navigation and the
controller.  These tests check the PUBLISHED VirtualController axes with an
ENABLED controller (in memory only).
"""

import json

import pytest

from frc_perception.app import PerceptionApp
from frc_perception.config import AppConfig, CameraConfig, NetworkTablesConfig
from frc_perception.field_geometry import NamedPose
from frc_perception.navigation import Navigator
from frc_perception.planning_navigator import PlanningNavigator
from frc_perception.sim import ScriptedNT

AXES = ("left_x", "left_y", "right_x")


def make_app(tmp_path, *, mode="planner", geometry="missing", allow=False):
    cfg = AppConfig(networktables=NetworkTablesConfig(server_override="127.0.0.1"))
    cfg.cameras = [CameraConfig(name="cam0", enabled=False)]
    cfg.localization.require_tag_initialization = False
    cfg.localization.apriltag.field_layout_path = str(tmp_path / "no-layout.json")  # no tag fallback
    cfg.logging.decision_log_enabled = False
    cfg.controller.enabled = True  # in memory only
    cfg.navigation.mode = mode
    cfg.navigation.allow_unverified_geometry = allow
    cfg.navigation.search_rotate_when_stationary = True
    if geometry == "missing":
        cfg.field_data.field_geometry_path = str(tmp_path / "does-not-exist.json")
    elif geometry == "verified":
        doc = {"schema": "frc-field-geometry/1", "id": "test-verified", "verified": True,
               "field": {"length_m": 16.0, "width_m": 8.0}, "obstacles": [], "poses": {}}
        path = tmp_path / "verified.json"
        path.write_text(json.dumps(doc))
        cfg.field_data.field_geometry_path = str(path)
    else:  # the repository's perimeter-only, UNVERIFIED competition file
        cfg.field_data.field_geometry_path = "data/fields/rebuilt_2026_competition.json"
    nt = ScriptedNT()
    return PerceptionApp(cfg, nt=nt), nt


def drive(app, nt, cycles=40, goal=True):
    if goal and isinstance(app.navigator, PlanningNavigator):
        app.navigator.set_goal(NamedPose("goal", 12.0, 4.0, None, 0.2))
    published = []
    t = 100.0
    for i in range(cycles):
        nt.odometry = (3.0, 4.0, 0.0, 5.0 + 0.02 * i)
        app.step(now=t)
        published.append(dict(nt.published_controller))
        t += 0.02
    return published


def moved(published):
    return any(abs(p.get(axis, 0.0)) > 1e-9 for p in published for axis in AXES)


@pytest.mark.parametrize("mode", ["planner", "reactive"])
def test_missing_geometry_publishes_zero_on_every_axis(tmp_path, mode):
    app, nt = make_app(tmp_path, mode=mode, geometry="missing", allow=True)
    # Missing geometry => the legacy reactive navigator is what runs.
    assert isinstance(app.navigator, Navigator)
    published = drive(app, nt)
    assert published[-1]["enabled"]  # the controller is live ...
    assert not moved(published)      # ... and every published axis is exactly zero
    assert app.last_motion.stop_reason == "no_field_geometry"
    assert app.last_snapshot["navigation"]["authorization"]["would_have"] is not None


@pytest.mark.parametrize("mode", ["planner", "reactive"])
def test_unverified_geometry_publishes_zero_unless_explicitly_allowed(tmp_path, mode):
    app, nt = make_app(tmp_path, mode=mode, geometry="unverified", allow=False)
    published = drive(app, nt)
    assert not moved(published)
    assert app.last_motion.stop_reason == "geometry_unverified"
    # The plan is still computed and recorded for the display (planner mode).
    if mode == "planner":
        assert app.last_snapshot["navigation"]["plan"] is not None

    allowed, nt2 = make_app(tmp_path, mode=mode, geometry="unverified", allow=True)
    assert moved(drive(allowed, nt2))  # control: the same setup does move when allowed


@pytest.mark.parametrize("mode", ["planner", "reactive"])
def test_verified_geometry_authorizes_motion(tmp_path, mode):
    app, nt = make_app(tmp_path, mode=mode, geometry="verified", allow=False)
    assert moved(drive(app, nt))
    assert app.last_snapshot["navigation"]["authorization"]["authorized"]
