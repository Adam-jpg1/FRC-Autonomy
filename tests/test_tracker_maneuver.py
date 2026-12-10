"""Robot tracker response to braking and reversing (simulated observations).

Baseline (fixed 0.6 s window, kept as ``velocity_estimator="window"``):
with clean 20 Hz observations and a reversal from +2 to -2 m/s, the
estimate 0.20 s later was still +0.90 m/s in the OLD direction.  The
adaptive estimator must follow the reversal, while a parked or steadily
moving robot keeps the same low-noise estimate.

All observations are synthetic: these tests say nothing about real camera
noise (``measurement_noise_robot_m`` is an unverified default).
"""

import importlib.util
import math
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from frc_perception.config import CLASS_BUMPER_RED, WorldModelConfig
from frc_perception.types import FieldObservation, ObjectRole
from frc_perception.world_model import WorldModel, fit_velocity_adaptive

_spec = importlib.util.spec_from_file_location(
    "tracker_response", Path(__file__).resolve().parents[1] / "scripts" / "tracker_response.py")
tr = importlib.util.module_from_spec(_spec)
sys.modules["tracker_response"] = tr
_spec.loader.exec_module(tr)

BASE = WorldModelConfig(min_hits_to_confirm=1, measurement_noise_robot_m=0.05)
OLD = replace(BASE, velocity_estimator="window", merge_distance_robot_same_camera_m=None)
NEW = BASE


def reversal_trace(cfg, noise=0.0, seed=1, decel=None, v1=-2.0):
    return tr.run_1d(tr.profile_reversal(2.0, v1, decel), cfg, noise, random.Random(seed))


def at(trace, t):
    i = min(range(len(trace.t)), key=lambda k: abs(trace.t[k] - t))
    return trace.est_v[i]


def test_baseline_is_reproduced_by_the_legacy_estimator():
    old = reversal_trace(OLD)
    assert at(old, tr.EVENT_T + 0.20) == pytest.approx(0.90, abs=0.01)


def test_clean_reversal_is_followed_within_two_samples():
    new = reversal_trace(NEW)
    assert at(new, tr.EVENT_T + 0.20) == pytest.approx(-2.0, abs=0.05)
    m = tr.metrics(new, 2.0, -2.0)
    assert m["sign_delay_s"] <= 0.10 + 1e-9
    assert m["settle_delay_s"] <= 0.10 + 1e-9


def test_noisy_reversal_direction_change_is_faster_than_before():
    old = [tr.metrics(reversal_trace(OLD, 0.05, s), 2.0, -2.0) for s in range(30)]
    new = [tr.metrics(reversal_trace(NEW, 0.05, s), 2.0, -2.0) for s in range(30)]
    worst_new = max(m["sign_delay_s"] for m in new)
    best_old = min(m["sign_delay_s"] for m in old)
    assert worst_new < best_old
    mean = lambda ms, k: sum(m[k] for m in ms) / len(ms)  # noqa: E731
    assert mean(new, "rms_err_1s") < 0.75 * mean(old, "rms_err_1s")


@pytest.mark.parametrize("decel", [8.0, 6.0])
def test_realistic_braking_is_detected_sooner(decel):
    v1 = -2.0 if decel == 8.0 else 0.0
    old = [tr.metrics(reversal_trace(OLD, 0.05, s, decel, v1), 2.0, v1) for s in range(20)]
    new = [tr.metrics(reversal_trace(NEW, 0.05, s, decel, v1), 2.0, v1) for s in range(20)]
    med = lambda ms, k: sorted(m[k] for m in ms)[len(ms) // 2]  # noqa: E731
    assert med(new, "sign_delay_s") <= med(old, "sign_delay_s") - 0.10
    assert med(new, "rms_err_1s") < med(old, "rms_err_1s")


@pytest.mark.parametrize("speed", [0.0, 2.0])
def test_parked_and_steady_robots_stay_as_stable_as_before(speed):
    def stats(cfg):
        runs = [tr.steady_stats(tr.run_1d(lambda t: speed, cfg, 0.05, random.Random(s)), speed)
                for s in range(40)]
        rms = sorted(r["rms_err"] for r in runs)[20]
        flags = sum(r["maneuver_flags"] for r in runs) / sum(r["updates"] for r in runs)
        return rms, flags
    old_rms, _ = stats(OLD)
    new_rms, new_flags = stats(NEW)
    assert new_rms <= old_rms * 1.10
    assert new_flags < 0.01


def test_camera_noisier_than_configured_does_not_create_phantom_maneuvers():
    """Real noise 0.10 m, tracker told 0.05 m: the online noise estimate
    must stop noise being read as braking."""
    cfg = replace(NEW, measurement_noise_robot_m=0.05)
    old = replace(OLD, measurement_noise_robot_m=0.05)
    new_runs = [tr.steady_stats(tr.run_1d(lambda t: 0.0, cfg, 0.10, random.Random(s)), 0.0) for s in range(30)]
    old_runs = [tr.steady_stats(tr.run_1d(lambda t: 0.0, old, 0.10, random.Random(s)), 0.0) for s in range(30)]
    med = lambda rs: sorted(r["rms_err"] for r in rs)[15]  # noqa: E731
    assert med(new_runs) <= med(old_runs) * 1.15
    flags = sum(r["maneuver_flags"] for r in new_runs) / sum(r["updates"] for r in new_runs)
    assert flags < 0.03


@pytest.mark.parametrize("kind", ["perpendicular", "opposite lanes"])
@pytest.mark.parametrize("gap", [0.8, 0.9])
def test_two_robots_passing_close_keep_their_identities(kind, gap):
    outs = [tr.crossing_trial(NEW, 0.05, random.Random(s), gap, kind) for s in range(30)]
    assert all(swaps == 0 for swaps, _ in outs)
    assert all(tracks == 2 for _, tracks in outs)


def test_old_merge_radius_fused_two_close_robots_into_one():
    """Documents WHY the same-camera radius changed (previous behaviour)."""
    outs = [tr.crossing_trial(OLD, 0.05, random.Random(s), 0.8, "perpendicular") for s in range(30)]
    assert sum(1 for swaps, _ in outs if swaps) > 10


def test_one_robot_showing_two_bumper_faces_is_still_one_object():
    model = WorldModel(NEW)
    for i in range(5):
        t = i * 0.05
        model.update([
            FieldObservation("cam0", t, CLASS_BUMPER_RED, ObjectRole.OPPONENT, 0.85, 4.0, 2.0, 3.0),
            FieldObservation("cam0", t, CLASS_BUMPER_RED, ObjectRole.OPPONENT, 0.85, 4.45, 2.35, 3.0),
        ], t)
    assert len(model.all_tracks) == 1


def test_position_estimate_has_no_smoothing_lag_for_a_moving_robot():
    model = WorldModel(NEW)
    for i in range(20):
        t = i * 0.05
        model.update([FieldObservation("cam0", t, CLASS_BUMPER_RED, ObjectRole.OPPONENT, 0.85,
                                       2.0 + 2.0 * t, 4.0, 3.0)], t)
    track = model.all_tracks[0]
    assert track.x == pytest.approx(2.0 + 2.0 * 0.95, abs=1e-6)


def test_maneuver_flag_and_span_are_reported():
    new = WorldModel(NEW)
    for i in range(40):
        t = i * 0.05
        x = 2.0 + 2.0 * t if t <= 1.5 else 5.0 - 2.0 * (t - 1.5)
        new.update([FieldObservation("cam0", t, CLASS_BUMPER_RED, ObjectRole.OPPONENT, 0.85, x, 4.0, 3.0)], t)
        if abs(t - 1.65) < 1e-9:
            track = new.all_tracks[0]
            assert track.maneuver and track.velocity_span_s < 0.3


def test_fit_rejects_too_few_samples_and_absurd_speeds():
    assert not fit_velocity_adaptive([(0.0, 0.0, 0.0), (0.05, 0.1, 0.0)], 3, 0.1, 6.0, 0.05).valid
    fast = [(i * 0.05, i * 1.0, 0.0) for i in range(6)]
    assert not fit_velocity_adaptive(fast, 3, 0.1, 6.0, 0.05).valid
    assert math.isfinite(fit_velocity_adaptive([(i * 0.05, 0.1 * i, 0.0) for i in range(6)],
                                               3, 0.1, 6.0, 0.05).vx)
