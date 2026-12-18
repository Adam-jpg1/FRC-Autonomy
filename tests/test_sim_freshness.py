"""Perception process lifetime is independent of visibility memory."""
import pytest

from scripts.run_full_sim import perception_settings


@pytest.mark.parametrize("seconds", [None, "0", "0.35", "1", "10"])
def test_launch_does_not_change_visibility_ttl(seconds):
    env = {} if seconds is None else {"FRC_SIM_FRESH": seconds}
    for fresh in (True, False):
        settings = perception_settings(env, fresh)
        assert env.get("FRC_SIM_FRESH") == settings["FRC_SIM_FRESH"] == seconds
        assert env["FRC_SIM_FRESH_PERCEPTION"] == str(int(fresh))
