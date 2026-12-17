import json

import pytest

from scripts.sim import gamepad


def recording():
    return [dict(t=0, axes=[-1, 1, 0, 1, 0, -1]), dict(t=.25, axes=[0]*6)]


def test_recording_preserves_legal_full_stick_and_trigger_values(tmp_path):
    path = tmp_path / "driver.json"
    path.write_text(json.dumps(recording()))
    assert gamepad.read_recording(path, .5) == recording()


@pytest.mark.parametrize("key,bad", [
    ("t", False), ("t", .01), ("t", float("nan")), ("t", "0"),
    ("axes", [True] * 6), ("axes", [0, 0, -1, 0, 0, 0]),
    ("axes", [float("inf")] * 6), ("axes", [1.01] * 6),
    ("axes", [0] * 5), ("axes", {}), ("axes", "000000"),
])
def test_recording_rejects_invalid_values(key, bad):
    data = recording()
    data[0][key] = bad
    with pytest.raises(ValueError):
        gamepad.validate_recording(data, .5)


@pytest.mark.parametrize("bad", [None, {}, [], [None], [{}], recording()[:1],
                                  recording()[::-1], recording()*2])
def test_recording_rejects_missing_or_unsorted_samples(bad):
    with pytest.raises(ValueError):
        gamepad.validate_recording(bad, .5)


def test_recording_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "driver.json"
    path.write_text('[{"t":0,"axes":[1,0,0,0,0,0],"axes":[0,0,0,0,0,0]}]')
    with pytest.raises(ValueError):
        gamepad.read_recording(path, .1)


def test_recorded_driver_requires_local_runner_session(tmp_path, monkeypatch):
    # Fail if the harness attempts network setup before checking authority.
    import runpy
    import sys
    from pathlib import Path

    monkeypatch.setitem(sys.modules, "ntcore", object())
    monkeypatch.setitem(sys.modules, "gamepad", gamepad)
    monkeypatch.delenv("FRC_SIM_SESSION", raising=False)
    harness = runpy.run_path(str(Path(gamepad.__file__).with_name("closed_loop_smoke.py")))
    path = tmp_path / "driver.json"
    path.write_text(json.dumps(recording()))
    args = harness["arguments"]().parse_args([
        "--driver-log", str(path), "--out", str(tmp_path / "trial.json"), "--seconds", ".5"
    ])
    with pytest.raises(ValueError, match="isolated simulation"):
        harness["run"](args)
