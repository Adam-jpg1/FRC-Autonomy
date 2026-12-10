"""The scoring routine's states, timeouts and recovery (requirement 6)."""

from types import SimpleNamespace

from frc_perception import routine as R
from frc_perception.field_geometry import load_field_geometry

GEOM = load_field_geometry("data/fields/practice_synthetic.json")


class FakeNav:
    def __init__(self):
        self.goal, self.hold = None, None

    def set_goal(self, pose):
        self.goal = pose


def motion(stop=""):
    return SimpleNamespace(stop_reason=stop)


def make(possession, actuate=lambda action: True, **cfg):
    sensor = {"value": possession}
    nav = FakeNav()
    r = R.Routine(R.RoutineConfig(**cfg), nav, GEOM, lambda: sensor["value"], actuate, simulated=True)
    return r, nav, sensor


def test_full_sequence_reaches_done_and_sets_goals():
    r, nav, sensor = make(False)
    r.update(0.0, None, True)
    assert r.status.state == R.DRIVE_TO_STAGING and nav.goal.name == "staging"
    r.update(1.0, motion("arrived"), True)
    assert r.status.state == R.ACQUIRE and nav.goal is None
    sensor["value"] = True
    r.update(2.0, motion(), True)
    assert r.status.state == R.CONFIRM_POSSESSION and nav.hold
    r.update(2.1, motion(), True)
    assert r.status.state == R.DRIVE_TO_SCORE and nav.goal.name == "score" and nav.hold is None
    r.update(5.0, motion("arrived"), True)
    assert r.status.state == R.SCORE and "SIMULATED" in r.status.reason and nav.hold == "scoring"
    sensor["value"] = False
    r.update(5.5, motion(), True)
    assert r.status.state == R.DONE and r.finished


def test_lost_fuel_searches_then_reacquires():
    r, _, _ = make(False)
    r.update(0.0, None, True)
    r.update(1.0, motion("arrived"), True)
    r.update(1.1, motion(), False)
    assert r.status.state == R.SEARCH
    r.update(1.5, motion(), True)
    assert r.status.state == R.ACQUIRE


def test_losing_possession_while_driving_to_score_goes_back_to_acquire():
    r, _, sensor = make(True)
    r.update(0.0, None, True)
    r.update(1.0, motion("arrived"), True)
    r.update(1.1, motion(), True)
    r.update(1.2, motion(), True)
    assert r.status.state == R.DRIVE_TO_SCORE
    sensor["value"] = False
    r.update(2.0, motion(), True)
    assert r.status.state == R.ACQUIRE and "LOST" in r.status.reason


def test_timeouts_retry_then_fail():
    r, nav, _ = make(False, drive_timeout_s=1.0, max_retries=1)
    r.update(0.0, None, True)
    r.update(1.5, motion(), True)
    assert r.status.state == R.DRIVE_TO_STAGING and r.status.retries == 1
    r.update(3.0, motion(), True)
    assert r.status.state == R.FAILED and "retries exhausted" in r.status.reason
    assert nav.goal is None and nav.hold.startswith("routine failed")


def test_missing_possession_sensor_fails_instead_of_guessing():
    r, _, _ = make(None)
    r.update(0.0, None, True)
    r.update(1.0, motion("arrived"), True)
    r.update(2.0, motion("arrived"), True)
    assert r.status.state == R.CONFIRM_POSSESSION
    r.update(2.1, motion(), True)
    assert r.status.state == R.FAILED and "MUST INPUT" in r.status.reason


def test_disabled_mechanisms_cannot_score():
    r, _, _ = make(True, actuate=None)
    r.update(0.0, None, True)
    r.update(1.0, motion("arrived"), True)
    r.update(1.1, motion(), True)
    r.update(1.2, motion(), True)
    r.update(3.0, motion("arrived"), True)
    assert r.status.state == R.FAILED and "mechanisms disabled" in r.status.reason
