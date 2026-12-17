import pytest

from scripts.sim.cross_errors import evaluate


def test_cross_errors_realign_and_deduplicate():
    rows = [dict(t=i*.05+.015, physics=dict(sample_age_s=.015),
                 sim=dict(robots=[[i*.1, 0, 0, 0]]), tracks=[]) for i in range(20)]
    tr = dict(kind='robot', id=1, last_seen=.1, age_s=.065, x=.2, y=0,
              velocity_valid=True, vx=2, vy=0, uncertainty=[[.5, 1.33, 0, 1]])
    rows[3]['tracks'] = [tr]
    rows[4]['tracks'] = [dict(tr, uncertainty=[[1., 0, 0, 0]])]
    result = evaluate(rows)
    assert result['filtered_m']['n'] == 1
    assert result['velocity_mps']['max'] < 1e-9
    assert result['recorded_forecast_m']['recent']['0.5']['max'] < 1e-9
    assert '1.0' not in result['recorded_forecast_m']['recent']
    rows[0]['sim']['robots'] *= 2
    with pytest.raises(ValueError):
        evaluate(rows)


def test_incident_window_does_not_join_future_frame_or_wrong_command():
    from scripts.sim.incident_windows import windows
    rows = [dict(t=t, ticks=250*t, truth=[0, 0, 0], robots=[x, 0, 0, 0])
            for t, x in [(0, 2), (1, 2), (3, 2), (4, .8)]]
    snaps = [dict(physics=dict(**r, sample_age_s=.01, state="FOLLOWING",
                               executed_reference=[1]*18, issued_motion=[2]*10),
                  sim=dict(rover=r["truth"], robots=[r["robots"]]),
                  navigation={}, observations=[], tracks=[]) for r in rows]
    samples = windows(snaps, rows)[0]["samples"]
    assert [x["t"] for x in samples] == [1, 3]
    assert all("proposed" not in x for x in samples)
