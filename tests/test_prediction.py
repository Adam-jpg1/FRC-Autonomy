"""Robot motion prediction: model geometry and uncertainty growth."""

import math

import pytest

from frc_perception.config import PredictionConfig
from frc_perception.prediction import predict, prediction_radius
from frc_perception.types import ObjectRole, Track


def _track(vx=1.5, vy=0.0, turn=0.0, sigma=0.1, valid=True):
    return Track(1, "robot", ObjectRole.UNKNOWN, 5.0, 4.0, vx=vx, vy=vy, last_seen=10.0,
                 velocity_valid=valid, kind="robot", velocity_sigma=sigma, turn_rate=turn)


def test_constant_velocity_extrapolates_from_last_seen():
    p = predict(_track(), 11.0, PredictionConfig())
    assert (p.x, p.y) == pytest.approx((6.5, 4.0))
    assert p.horizon_s == pytest.approx(1.0)


def test_ctrv_follows_an_arc():
    cfg = PredictionConfig(model="ctrv")
    w = 1.0
    p = predict(_track(turn=w), 10.0 + math.pi / 2, cfg)  # quarter turn, radius 1.5
    assert (p.x, p.y) == pytest.approx((6.5, 5.5), abs=1e-6)


def test_ctrv_with_zero_turn_rate_is_constant_velocity():
    a = predict(_track(turn=0.0), 11.0, PredictionConfig(model="ctrv"))
    b = predict(_track(turn=0.0), 11.0, PredictionConfig(model="cv"))
    assert (a.x, a.y) == pytest.approx((b.x, b.y))


def test_unknown_velocity_stays_put_with_reachable_radius():
    cfg = PredictionConfig()
    p = predict(_track(valid=False), 11.0, cfg)
    assert (p.x, p.y) == (5.0, 4.0)
    assert p.radius_m >= 0.5 * cfg.accel_mps2 * 1.0


def test_radius_grows_monotonically_and_is_capped_in_time():
    cfg = PredictionConfig()
    r = [prediction_radius(t, 0.1, cfg) for t in (0.0, 0.25, 0.5, 1.0, 2.0, 5.0)]
    assert r == sorted(r)
    assert r[-1] == pytest.approx(r[-2])  # max_horizon_s caps it
    assert r[0] == pytest.approx(cfg.sigma_k * cfg.position_sigma_m)


def test_turn_rate_is_clamped():
    cfg = PredictionConfig(model="ctrv", max_turn_rate_rps=1.0)
    a = predict(_track(turn=9.0), 10.5, cfg)
    b = predict(_track(turn=1.0), 10.5, cfg)
    assert (a.x, a.y) == pytest.approx((b.x, b.y))


def test_world_model_estimates_turn_rate_on_an_arc_and_zero_on_a_line():
    from frc_perception.config import WorldModelConfig
    from frc_perception.types import FieldObservation
    from frc_perception.world_model import WorldModel

    def run(path):
        wm = WorldModel(WorldModelConfig())
        t = 0.0
        while t < 1.5:
            x, y = path(t)
            wm.update([FieldObservation("c", t, "robot", ObjectRole.UNKNOWN, 0.9, x, y, 2.0)], t)
            t += 1 / 30
        return wm.robots(t)[0]

    w = 1.0
    arc = run(lambda t: (5 + 1.5 * math.cos(w * t - math.pi / 2), 4 + 1.5 * math.sin(w * t - math.pi / 2)))
    line = run(lambda t: (5 + 1.5 * t, 4.0))
    assert arc.turn_rate == pytest.approx(w, abs=0.25)
    assert abs(line.turn_rate) < 0.05
