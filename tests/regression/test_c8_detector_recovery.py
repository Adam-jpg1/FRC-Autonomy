"""C8 (round 1): five inference errors disabled detection until reboot.

The scheduler skipped an unhealthy detector forever, so it never got the
chance to succeed again.  Now, while unhealthy, one frame is let through
every ``detector.recovery_probe_interval_s``; a success restores health.
After ``detector.reload_after_failures`` consecutive failures the model is
closed and reloaded (rate-limited).  ``detector_recovery_attempts`` is
published.
"""

import numpy as np

from frc_perception.camera import CameraManager
from frc_perception.config import AppConfig
from frc_perception.detector import YoloDetector
from frc_perception.inference_scheduler import InferenceScheduler
from frc_perception.types import Frame

from tests.test_inference_scheduler import FakeClock, FakeSource


class FlakyModel:
    names = {0: "fuel", 1: "bumper_red", 2: "bumper_blue"}

    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    def predict(self, image, **kw):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("CUDA error: an illegal memory access")
        return []


def _setup(failures, **detector_kw):
    cfg = AppConfig()
    for k, v in detector_kw.items():
        setattr(cfg.detector, k, v)
    cfg.detector.model_input_channels = 3
    det = YoloDetector(cfg.detector)
    det._model = FlakyModel(failures)
    det._health.loaded = det._health.healthy = True
    source = FakeSource("cam0")
    manager = CameraManager([source], cfg.frame_freshness_s)
    clock = FakeClock(start=100.0)
    sched = InferenceScheduler(manager, det, cfg, clock=clock)
    return sched, det, source, clock


def _run(sched, source, clock, cycles, start_seq=1):
    for i in range(cycles):
        clock.advance(1 / 30)
        f = source.produce(start_seq + i, clock.now)
        f.image = np.zeros((48, 64, 3), dtype=np.uint8)
        sched.run_cycle()


def test_detector_recovers_after_transient_failures():
    sched, det, source, clock = _setup(failures=5)
    _run(sched, source, clock, 10)
    assert not det.healthy()  # 5 failures: unhealthy, as before
    calls = det._model.calls
    _run(sched, source, clock, 300, start_seq=100)
    assert det._model.calls > calls      # it was probed again
    assert det.healthy()                 # and recovered
    assert det.health().consecutive_failures == 0
    assert det.health().recovery_attempts >= 1


def test_probes_are_rate_limited_while_unhealthy():
    sched, det, source, clock = _setup(failures=10_000, reload_after_failures=10_000)
    _run(sched, source, clock, 10)
    calls = det._model.calls
    _run(sched, source, clock, 90, start_seq=100)  # 3 s at 30 Hz
    probes = det._model.calls - calls
    assert 2 <= probes <= 4  # one per recovery_probe_interval_s (1.0 s), not every frame


def test_model_is_reloaded_after_persistent_failures(monkeypatch):
    sched, det, source, clock = _setup(failures=10_000, reload_after_failures=20)
    reloads = []

    def fake_load():
        reloads.append(clock.now)
        det._model = FlakyModel(0)
        det._health.loaded = det._health.healthy = True
        return True

    monkeypatch.setattr(det, "load", fake_load)
    _run(sched, source, clock, 30 * 40, start_seq=1)  # 40 s
    assert len(reloads) == 1
    assert det.healthy()
    assert det.health().reloads == 1


def test_recovery_attempts_are_published():
    from frc_perception.app import PerceptionApp
    from frc_perception.config import load_config
    from frc_perception.nt_io import SimulatedNT

    app = PerceptionApp(load_config("rover_mono"), nt=SimulatedNT(pose_stream=True))
    app.step(now=1.0)
    assert "detector_recovery_attempts" in app.nt.published_perception
