"""Regressions for post-run pickup reporting, independent of robot control."""
import json

import pytest

from scripts.sim.collection_curve import curve


def score(tmp_path, fixture, samples, **extra):
    path = tmp_path / "trial.json"
    path.write_text(json.dumps(dict(metrics=dict(fixture=fixture, **extra),
                                    rows=[dict(ticks=t, collected=n) for t, n in samples])))
    return curve(path)


@pytest.mark.parametrize("fixture,count", [("standard", 3), ("empty", 0), ("single", 0), ("wall", 0)])
def test_unknown_empty_or_uncollected_is_not_complete(tmp_path, fixture, count):
    report = score(tmp_path, fixture, [(0, 0), (50, count)])
    assert report["t100_s"] is None
    assert report["tail_after_90_s"] is None


def test_recorded_physics_window_and_delayed_sampling(tmp_path):
    result = score(tmp_path, "line", [(105, 0), (600, 2), (1349, 4)], initial_ticks=100, end_ticks=1350)
    assert result["t25_s"] == 2
    assert result["at5s"] == 4
    assert result["at10s"] is None
    assert result["marginal_pps"] == [0.8]


def test_scheduled_inventory_does_not_end_at_first_pile(tmp_path):
    result = score(tmp_path, "waves", [(0, 0), (750, 9), (15000, 43)])
    assert result["available"] == 54
    assert result["t100_s"] is None


def test_counter_reset_cannot_become_negative_throughput(tmp_path):
    with pytest.raises(ValueError):
        score(tmp_path, "line", [(0, 0), (5, 4), (10, 0)])
