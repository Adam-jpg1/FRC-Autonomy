"""Physics-clock exposure is distinct from host-clock contact episodes."""

import pytest

from scripts.sim.contact_metrics import trial_contacts


def sample(t, ticks, count):
    return dict(t=t, ticks=ticks, truth=[0, 0, 0],
                robots=[.8, 0, 0, 0, -.8, 0, 0, 1][:4 * count])


def test_contact_pair_seconds_and_union_use_ticks():
    result = trial_contacts([sample(i / 10, i * 10, 2) for i in range(3)])
    assert result["contacts"] == 2
    assert result["contact_s"] == pytest.approx(.4)
    assert result["contact_pair_physics_s"] == pytest.approx(.16)
    assert result["contact_union_physics_s"] == pytest.approx(.08)


def test_single_sample_contact_and_repeated_tick():
    result = trial_contacts([sample(0, 5, 0), sample(.1, 5, 1), sample(.2, 8, 0)])
    assert result["contact_pair_physics_s"] == pytest.approx(.012)
    assert result["contact_union_physics_s"] == pytest.approx(.012)


@pytest.mark.parametrize("ticks", [None, 4, 5])
def test_no_fabricated_duration_without_advancing_clock(ticks):
    result = trial_contacts([sample(0, 5, 1), sample(.1, ticks, 1)])
    assert result["contact_pair_physics_s"] is None
    assert result["contact_union_physics_s"] is None
