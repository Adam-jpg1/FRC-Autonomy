"""Collision avoidance is separate from alliance strategy (requirement 3)."""

import pytest

from frc_perception.alliance import normalize_class
from frc_perception.config import DetectorConfig, WorldModelConfig
from frc_perception.detector import YoloDetector
from frc_perception.types import Alliance, FieldObservation, ObjectRole
from frc_perception.world_model import WorldModel


def robot_obs(t, x, y, hint, camera="cam0", seq=0, conf=0.9):
    role = {"red": ObjectRole.OPPONENT, "blue": ObjectRole.FRIENDLY}.get(hint, ObjectRole.UNKNOWN)
    return FieldObservation(camera_id=camera, timestamp=t, class_name="robot", role=role,
                            confidence=conf, x_field_m=x, y_field_m=y, range_m=3.0, quality=1.0,
                            frame_sequence=seq, alliance_hint=hint)


def world(alliance=Alliance.BLUE):
    w = WorldModel(WorldModelConfig(min_hits_to_confirm=1))
    w.set_alliance(alliance)
    return w


def test_colour_flicker_keeps_one_track_and_never_guesses():
    w = world()
    hints = ["red", "blue", "red", "unknown", "blue", "red"]
    for i, hint in enumerate(hints):
        w.update([robot_obs(0.1 * i, 5.0 + 0.01 * i, 4.0, hint, seq=i)], 0.1 * i)
    assert len(w.all_tracks) == 1, "identity must survive a flickering colour"
    track = w.all_tracks[0]
    assert track.alliance == "unknown"  # votes split: no confirmation
    assert track.role is ObjectRole.UNKNOWN
    assert w.opponents() == [] and len(w.obstacle_robots()) == 1


def test_consistent_colour_confirms_alliance_role():
    w = world(Alliance.BLUE)
    for i in range(3):
        w.update([robot_obs(0.1 * i, 5.0, 4.0, "red", seq=i)], 0.1 * i)
    assert w.all_tracks[0].alliance == "red"
    assert len(w.opponents()) == 1 and len(w.obstacle_robots()) == 1
    w.set_alliance(Alliance.RED)  # alliance data changes: roles follow
    assert len(w.teammates()) == 1 and w.opponents() == []
    assert len(w.obstacle_robots()) == 1  # still avoided


def test_two_cameras_disagreeing_on_colour_see_one_robot():
    w = world()
    w.update([robot_obs(1.0, 5.0, 4.0, "red", camera="cam0"),
              robot_obs(1.0, 5.1, 4.05, "blue", camera="cam1")], 1.0)
    assert len(w.all_tracks) == 1
    assert w.all_tracks[0].alliance == "unknown"


def test_counts_are_separate():
    w = world(Alliance.BLUE)
    for i in range(3):
        w.update([robot_obs(0.1 * i, 3.0, 2.0, "red", seq=i),
                  robot_obs(0.1 * i, 6.0, 2.0, "blue", seq=i),
                  robot_obs(0.1 * i, 9.0, 2.0, "unknown", seq=i)], 0.1 * i)
    assert len(w.robots()) == 3
    assert len(w.obstacle_robots()) == 3
    assert len(w.opponents()) == 1
    assert len(w.teammates()) == 1
    # v1 opponents_field_* list: non-friendly (opponent + unknown by default).
    assert len(w.non_friendly_robots()) == 2


@pytest.mark.parametrize("cls", ["bumper_red", "bumper_blue", "robot"])
def test_mono_normalizes_every_robot_class_to_unknown_alliance(cls):
    assert normalize_class(cls, mono=True) == ("robot", "unknown")


def test_colour_hint_survives_only_in_colour_mode():
    assert normalize_class("bumper_red", mono=False) == ("robot", "red")
    assert normalize_class("fuel", mono=True) == ("fuel", "unknown")


class _Scalar:
    def __init__(self, v):
        self.v = v

    def item(self):
        return self.v


class _Box:
    def __init__(self, cls, conf):
        self.cls, self.conf = _Scalar(cls), _Scalar(conf)
        self.xyxy = [type("T", (), {"tolist": lambda self: [10, 10, 50, 40]})()]


class _Result:
    def __init__(self, boxes, names):
        self.boxes, self.names = boxes, names


def test_detector_collapses_mono_bumper_classes_before_the_confidence_gate():
    cfg = DetectorConfig()
    cfg.per_class_conf = {"fuel": 0.4, "bumper_red": 0.9, "bumper_blue": 0.9, "robot": 0.5}
    detector = YoloDetector(cfg)
    names = {0: "fuel", 1: "bumper_blue", 2: "bumper_red"}
    results = [_Result([_Box(2, 0.6), _Box(1, 0.55)], names)]
    detector.mono_cameras = {"mono"}
    mono = detector._convert(results, "mono", 1, 0.0)
    colour = detector._convert(results, "colour", 1, 0.0)
    # Mono: generic robots gated at the ROBOT threshold (0.5), so both pass.
    assert [d.class_name for d in mono] == ["robot", "robot"]
    # Colour: the colour classes keep their own (here strict) thresholds.
    assert colour == []


def test_fuel_robot_schema_is_accepted_by_the_detector_class_gate():
    from frc_perception.config import FUEL_ROBOT_CLASS_NAMES
    cfg = DetectorConfig(model_schema="fuel_robot", class_names=list(FUEL_ROBOT_CLASS_NAMES))
    detector = YoloDetector(cfg)
    out = detector._convert([_Result([_Box(1, 0.8), _Box(0, 0.7)], {0: "fuel", 1: "robot"})], "c", 1, 0.0)
    assert sorted(d.class_name for d in out) == ["fuel", "robot"]


def test_robot_out_of_view_stays_a_collision_obstacle_until_its_track_expires():
    """Regression (review): the planner took ``robots()``, which hides tracks
    whose *reporting* confidence decayed; a robot that left the camera's
    view vanished from collision avoidance ~1 s before its track expired and
    the demo routed straight through where it had last been seen."""
    # Phase 2: a robot last seen PARKED is held out of view until seen empty
    # (test_parked_robot_hold.py); this test keeps checking plain time expiry.
    cfg = WorldModelConfig(min_hits_to_confirm=2, min_report_confidence=0.15,
                           fresh_timeout_robot_s=0.5, expire_timeout_robot_s=1.5,
                           hold_parked_robot_s=0.0)
    w = WorldModel(cfg)
    w.set_alliance(Alliance.BLUE)
    for i in range(3):
        w.update([robot_obs(0.1 * i, 4.0, 0.8, "unknown", seq=i, conf=0.3)], 0.1 * i)
    later = 0.2 + 1.2  # unseen for 1.2 s: aging, not expired
    assert w.robots(later) == [], "reporting filter has dropped it (by design)"
    assert [t.track_id for t in w.collision_robots(later)] == [w.all_tracks[0].track_id]
    assert w.collision_robots(0.2 + 1.6) == []  # expired: no longer an obstacle


def test_unconfirmed_robot_is_not_a_planner_obstacle_but_teammates_are():
    w = WorldModel(WorldModelConfig(min_hits_to_confirm=3))
    w.set_alliance(Alliance.BLUE)
    w.update([robot_obs(0.0, 4.0, 2.0, "unknown")], 0.0)
    assert w.collision_robots(0.05) == []
    for i in range(1, 4):
        w.update([robot_obs(0.1 * i, 4.0, 2.0, "blue", seq=i)], 0.1 * i)
    assert len(w.collision_robots(0.35)) == 1
