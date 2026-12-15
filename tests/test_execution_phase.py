import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sim"))
from execution_report import report
from gamepad import normalize
from motion_fixture import CASES, reference


@pytest.mark.parametrize("case", CASES)
def test_execution_reference_is_deterministic_and_local(case):
    samples = [reference(case, i / 50) for i in range(201)]
    assert samples == [reference(case, i / 50) for i in range(201)]
    for (x, y, h), valid in samples:
        assert 7 <= x <= 9.1 and 3 <= y <= 5 and math.isfinite(h)
        if case not in ("resume", "invalid"):
            assert valid


def test_source_invalid_and_resume():
    assert not reference("invalid", 3)[1]
    assert not reference("resume", 1.05)[1]
    assert reference("resume", 1.55)[1]


def test_controller_axes():
    assert normalize(-32768, 32767, 32767, 0, 0) == [-1.0, 1.0, 1.0, 0.0, 0.0, 0.0]


def test_reference_join_is_by_sequence_and_only_first_request_counts():
    a = [23, 10000, 12000, 12500, 4, 1, 8, 4, 0, 1, 0, 0, 0.5, 0, 0, 0, 0, 123.0] + [
        0.0
    ] * 16
    r = dict(
        stages=[
            [22, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            [23, 1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 1.0, 0.0, 1.0],
        ],
        references=[a, a],
        collected=0,
    )
    trial = dict(rows=[r], metrics=dict(seed=1, fixture="empty"))
    s = report(trial)["stats"]
    assert s["publish_request_ms"]["n"] == 1
    assert s["publish_request_ms"]["95"] == 2.5
    assert s["proposal_request_mps"]["50"] == 0
    a[1] = 15000
    with pytest.raises(ValueError):
        report(trial)


def test_segment_screen_does_not_interpolate_across_a_gap():
    from reference_screen import screen

    rows = [
        dict(
            references=[[i]],
            stages=[[i, i * 0.04, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]],
        )
        for i in range(1, 5)
    ]
    result = screen(dict(rows=rows))
    assert result["extrapolated_100ms_error_m"]["n"] == 1
    assert result["extrapolated_100ms_error_m"]["100"] == pytest.approx(0)
    del rows[2]
    assert screen(dict(rows=rows))["extrapolated_100ms_error_m"]["n"] == 0


def test_plot_rejects_different_execution_stimuli():
    from execution_plot import plot

    with pytest.raises(ValueError, match="stimulus"):
        plot(dict(metrics={"stimulus": "left"}), dict(metrics={"stimulus": "reverse"}))
