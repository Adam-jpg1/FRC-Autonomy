"""H7 (round 1): fuel that is NOT on the carpet must not be ranged as if it were.

Ranging assumes the box bottom touches the floor.  FUEL is shot through the
air constantly and sits in robot hoppers.
(a) the width cross-check is MANDATORY for fuel: FUEL is a 5.91 in
    (0.150 m) foam ball (2026 manual 5.10), so the default is set and an
    unset/invalid diameter FAILs validation;
(b) fuel whose box lies inside or above a detected robot box in the same
    frame is rejected (``RangeRejection.INSIDE_ROBOT_BOX``);
(c) a ball flying through the air is not seen at a consistent ground
    position, so it never collects ``min_hits_to_confirm`` hits on one track.
"""

import math

import pytest

from frc_perception.config import AppConfig, DetectorConfig, validate_config
from frc_perception.types import Detection, FieldObservation, ObjectRole, RangeRejection


def test_fuel_diameter_is_the_published_value():
    assert DetectorConfig().fuel_diameter_m == pytest.approx(0.150)


def test_missing_fuel_diameter_fails_validation():
    from frc_perception.config import load_config

    cfg = load_config("frc_7447")  # one colour object camera
    cfg.detector.fuel_diameter_m = None
    issues = [i for i in validate_config(cfg) if i.where == "detector.fuel_diameter_m"]
    assert issues and issues[0].severity == "FAIL"


def _det(cls, x1, y1, x2, y2):
    return Detection(class_name=cls, confidence=0.9, x1=x1, y1=y1, x2=x2, y2=y2,
                     camera_id="cam0", frame_sequence=1, capture_timestamp=1.0)


def test_fuel_inside_or_above_a_robot_box_is_rejected():
    from frc_perception.app import fuel_in_robot_box

    robot = _det("bumper_red", 400, 300, 700, 520)
    in_hopper = _det("fuel", 520, 330, 560, 370)       # inside the robot box
    above = _det("fuel", 540, 200, 580, 240)            # above it (in the air over the robot)
    on_floor_in_front = _det("fuel", 520, 560, 560, 600)  # below the bumper bottom: on the carpet
    beside = _det("fuel", 100, 330, 140, 370)            # not over the robot at all
    robots = [robot]
    assert fuel_in_robot_box(in_hopper, robots, margin_px=4.0)
    assert fuel_in_robot_box(above, robots, margin_px=4.0)
    assert not fuel_in_robot_box(on_floor_in_front, robots, margin_px=4.0)
    assert not fuel_in_robot_box(beside, robots, margin_px=4.0)


def test_app_counts_the_rejection_reason():
    from frc_perception.app import PerceptionApp
    from frc_perception.config import load_config
    from frc_perception.nt_io import SimulatedNT

    cfg = load_config("rover_mono")
    app = PerceptionApp(cfg, nt=SimulatedNT())
    cam = cfg.cameras[0]
    if cam.mount_z_m is None or cam.pitch_deg is None or cam.fx is None:
        cam.mount_z_m, cam.pitch_deg, cam.fx, cam.fy = 0.5, -15.0, 600.0, 600.0
        cam.cx, cam.cy, cam.width, cam.height = 640.0, 400.0, 1280, 800
    robot = _det("bumper_red", 400, 300, 700, 520)
    fuel = _det("fuel", 520, 330, 560, 370)
    app._range_detections([robot, fuel], cam)
    assert app.range_rejections.get(RangeRejection.INSIDE_ROBOT_BOX.value, 0) == 1


def test_airborne_fuel_never_confirms():
    from frc_perception.config import WorldModelConfig
    from frc_perception.world_model import WorldModel

    wm = WorldModel(WorldModelConfig())
    t = 0.0
    # projected "ground" position jumps ~1 m per frame as the ball flies
    for i in range(6):
        wm.update([FieldObservation("cam0", t, "fuel", ObjectRole.GAME_PIECE, 0.9,
                                    3.0 + 1.0 * i, 3.0 + 0.4 * i, 2.0)], t)
        t += 1 / 30
    assert wm.game_pieces(t) == []
