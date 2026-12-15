"""Execution fixtures must be feasible for the team's envelope and stay on the field."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))

import trajectory_fixtures as T  # noqa: E402

MAX_SPEED, MAX_ACCEL, MAX_OMEGA = 3.5, 4.5, math.radians(540)


@pytest.mark.parametrize("case", list(T.CASES))
def test_fixture_is_feasible_and_bounded(case):
    prev = None
    dt = 0.01
    t = 0.0
    while t <= T.duration(case):
        x, y, h, vx, vy, w = T.sample(case, t)
        assert 6.0 <= x <= 10.5 and 1.0 <= y <= 7.0
        assert math.hypot(vx, vy) <= MAX_SPEED + 1e-6
        assert abs(w) <= MAX_OMEGA
        if prev is not None:
            assert math.hypot(vx - prev[0], vy - prev[1]) / dt <= MAX_ACCEL
        prev = (vx, vy)
        t += dt
    assert T.pose(case, 0.0) == pytest.approx(T.START)
    _, _, _, vx, vy, w = T.sample(case, T.duration(case) + 0.5)
    assert abs(vx) < 1e-9 and abs(vy) < 1e-9 and abs(w) < 1e-9


def test_fixtures_exercise_holonomic_motion():
    # Pure strafe keeps heading at zero while translating along y.
    x, y, h, vx, vy, _ = T.sample("strafe_fast", 1.0)
    assert abs(vx) < 1e-9 and vy > 1.0 and h == 0.0
    # rotate_translate turns 180 degrees while translating sideways.
    assert T.pose("rotate_translate", 99)[2] == pytest.approx(math.pi)


def test_follower_corrects_toward_reference_and_respects_caps():
    vx, vy, w = T.follower("strafe_fast", 1.0, (8.5, 3.0, 1.0))
    assert vx < 0 and math.hypot(vx, vy) <= MAX_SPEED + 1e-9 and w < 0
