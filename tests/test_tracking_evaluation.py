from scripts.sim import tracking_bench as bench


def test_forecast_labels_require_affected_actor_and_interval_overlap():
    maneuvers = bench.scenarios()["five"][-1]
    assert not bench._abrupt(maneuvers, 4, .3, .5)  # ends before braking
    assert bench._abrupt(maneuvers, 4, .9, .25)
    assert bench._abrupt(maneuvers, 4, 1.2, .25)  # ongoing braking
    assert not bench._abrupt(maneuvers, 0, 1.2, .25)
    assert not bench._abrupt(maneuvers, 4, 1.8, .25)


def test_horizon_table_keeps_camera_layouts_separate():
    runs = [bench.run("brake", "footprint", layout, 1) for layout in ("front", "rear")]
    table = bench.prediction_table(runs)
    assert "| front |" in table and "| rear |" in table
    for h in bench.HORIZONS:
        assert f"{h} s" in table
        row = runs[0]["prediction"]["cv"][str(h)]
        assert row["n"] == row["ordinary_n"] + row["abrupt_n"]
        assert row["abrupt_n"] > 0
