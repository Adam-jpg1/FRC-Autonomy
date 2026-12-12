"""H1 (round 1): track confidence must decay LINEARLY with time unseen.

update() used to write the decayed value back every cycle and then decay
that again: at 30 Hz the confidence fell exponentially (0.100 after 0.5 s
instead of 0.675) and a briefly occluded ball vanished.
"""

import pytest

from frc_perception.config import WorldModelConfig
from frc_perception.types import FieldObservation, ObjectRole
from frc_perception.world_model import WorldModel


def obs(t):
    return FieldObservation("cam0", t, "fuel", ObjectRole.GAME_PIECE, 0.9, 3.0, 3.0, 2.0)


def test_confidence_decays_linearly_and_the_track_stays_reported():
    cfg = WorldModelConfig()
    wm = WorldModel(cfg)
    t = 0.0
    for _ in range(3):
        wm.update([obs(t)], t)
        t += 1 / 30
    last_seen = t - 1 / 30
    (track,) = wm.all_tracks
    conf0 = track.confidence_at_last_seen
    expire = cfg.expire_timeout_game_piece_s
    # 0.5 s unseen at 30 Hz
    while t < last_seen + 0.5 - 1e-9:
        wm.update([], t)
        t += 1 / 30
    wm.update([], last_seen + 0.5)
    expected = conf0 * (1 - 0.5 / expire)
    assert wm._decayed_confidence(track, last_seen + 0.5) == pytest.approx(expected)
    assert track.confidence == pytest.approx(expected)  # display value, never compounded
    assert track.confidence_at_last_seen == conf0       # update() never writes decay back
    # reported until the LINEAR decay crosses min_report_confidence
    cutoff = expire * (1 - cfg.min_report_confidence / conf0)
    assert wm.game_pieces(last_seen + cutoff - 0.05)
    assert not wm.game_pieces(last_seen + cutoff + 0.05)
