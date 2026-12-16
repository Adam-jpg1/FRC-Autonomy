import json
from pathlib import Path

import pytest


def test_whole_trial_includes_stationary_tail(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts/sim")
    )
    from throughput import analyze

    rows = [
        dict(
            t=i * 0.1,
            ticks=i * 25,
            speeds=[1 if i <= 10 else 0, 0, 0],
            collected=int(i >= 10),
            goal=None,
            valid=True,
            state="FOLLOWING",
            mode="PATHFIND",
            truth=[min(i, 10) * 0.1, 0, 0],
            estimate=None,
        )
        for i in range(61)
    ]
    (tmp_path / "trial.json").write_text(
        json.dumps(dict(metrics=dict(passed=True), rows=rows))
    )
    metrics = analyze(tmp_path)
    assert metrics["longest_dry_s"] == 5
    assert metrics["translating_pct"] == pytest.approx(100 / 6)
    assert metrics["per_second"] == pytest.approx(1 / 6)
    assert metrics["stops"] == 1


def test_replay_comparison_synchronizes_by_ticks_and_rejects_changed_actors(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts/sim")
    )
    from replay import compare

    a, b = tmp_path / "density", tmp_path / "trajectory"
    metrics = dict(seed=2, fixture="standard", actors=[])
    for folder, host in [(a, 1), (b, 2)]:
        folder.mkdir()
        rows = [dict(t=0, ticks=24), dict(t=host, ticks=274)]
        (folder / "trial.json").write_text(json.dumps(dict(metrics=metrics, rows=rows)))
        (folder / "events.json").write_text("[]")
    compare(a, b, physics=True)
    text = (b / "comparison.html").read_text()
    cfg = json.loads(
        text.split('<script id="cfg" type="application/json">')[1].split("</script>")[0]
    )
    assert cfg["left"]["clock"][-1] == [1, 1]
    assert cfg["right"]["clock"][-1] == [2, 1]
    metrics["actors"] = [{"role": "opponent"}]
    (b / "trial.json").write_text(json.dumps(dict(metrics=metrics, rows=rows)))
    with pytest.raises(ValueError, match="actors"):
        compare(a, b, physics=True)


def test_replay_comparison_names_the_builds_on_each_pane(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts/sim")
    )
    from replay import compare

    a, b = tmp_path / "before", tmp_path / "after"
    for folder in (a, b):
        folder.mkdir()
        rows = [dict(t=0, ticks=0), dict(t=1, ticks=250)]
        (folder / "trial.json").write_text(json.dumps(dict(metrics=dict(seed=2, fixture="standard"), rows=rows)))
        (folder / "events.json").write_text("[]")
    compare(a, b, physics=True, labels=("Phase 1 (11b152d)", "Phase 2 (da8e49a)"))
    text = (b / "comparison.html").read_text()
    cfg = json.loads(text.split('<script id="cfg" type="application/json">')[1].split("</script>")[0])
    assert (cfg["left"]["label"], cfg["right"]["label"]) == ("Phase 1 (11b152d)", "Phase 2 (da8e49a)")
