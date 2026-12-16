import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_omitted_samples_and_post_collection_hold_are_separate(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/sim"))
    from measure import measure, paired

    rows = [
        dict(
            t=t,
            truth=[0, 0, 0],
            robots=[],
            valid=True,
            state="FOLLOWING",
            mode="PATHFIND",
            speeds=[0, 0, 0],
            collected=n,
        )
        for t, n in [(0, 0), (0.1, 1), (0.2, 1), (0.9, 1), (1.0, 1)]
    ]
    metrics = dict(
        fixture="line",
        seed=1,
        camera_seed=1,
        actors=[],
        start=[0, 0, 0],
        station="Blue1",
        seconds=1,
        sensor="normal",
        collected=1,
    )
    (tmp_path / "trial.json").write_text(json.dumps(dict(metrics=metrics, rows=rows)))
    (tmp_path / "java.log").write_text("")
    result = measure(tmp_path)
    assert result["stationary_s"] == pytest.approx(0.3)
    assert result["stationary_through_last_pickup_s"] == pytest.approx(0.1)
    assert result["motion_omitted_s"] == pytest.approx(0.7)
    assert result["longest_stationary_s"] == pytest.approx(0.2)
    assert paired(result, result)["collected"] == 0
    with pytest.raises(ValueError, match="camera_seed"):
        paired(result, dict(result, camera_seed=2))


def test_direct_launcher_fails_before_starting_robot_without_ntcore(tmp_path):
    output = tmp_path / "trial"
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/run_full_sim.py",
            "--team-repo",
            tmp_path,
            "--nt",
            "direct",
            "--perception-python",
            "/bin/false",
            "--out",
            output,
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2 and "needs pyntcore" in result.stderr
    assert not output.exists()


def test_portable_pair_preserves_both_inspectors(tmp_path, monkeypatch):
    import base64

    monkeypatch.syspath_prepend(str(ROOT / "scripts/sim"))
    from replay import compare

    base, candidate = tmp_path / "base", tmp_path / "pass"
    for folder in (base, candidate):
        folder.mkdir()
        (folder / "replay.html").write_text(f"<script>/* {folder.name} → */</script>")
        (folder / "events.json").write_text("[]")
        (folder / "trial.json").write_text(
            json.dumps({"metrics": {"fixture": "line", "seed": 97}})
        )
    compare(base, candidate)
    compare(base, candidate, portable=True)
    assert "../base/replay.html" in (candidate / "comparison.html").read_text()
    page = (candidate / "portable.html").read_text()
    cfg = json.loads(
        page.split('<script id="cfg" type="application/json">')[1].split("</script>")[0]
    )
    for pane, folder in [("left", base), ("right", candidate)]:
        assert (
            base64.b64decode(cfg[pane]["html64"])
            == (folder / "replay.html").read_bytes()
        )


def test_clock_qualification_rejects_catch_up_and_reset(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/sim"))
    from trial_clock import qualify

    rows = [dict(t=i/10, ticks=i*25) for i in range(41)]
    assert qualify(rows)["qualified"]
    for i in range(11,21):
        rows[i]["ticks"]=250
    assert qualify(rows)["ratio"] == 1
    assert not qualify(rows)["qualified"]
    rows[-1]["ticks"]=0
    assert qualify(rows)["reason"]=="clock discontinuity"


def test_clock_qualification_rejects_a_second_heartbeat_publisher(monkeypatch):
    """A leftover perception process on the same NT server interleaves its
    own heartbeats and goals with the trial's; Java then restarts the motion
    stream every few cycles (Phase 2 crossing runs of 2026-12-16 06:07+
    collected 0 fuel this way).  Such a trial is not evidence."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/sim"))
    from trial_clock import qualify

    rows = [dict(t=i / 10, ticks=i * 25, heartbeat=100 + i) for i in range(41)]
    assert qualify(rows)["qualified"]
    rows[20]["heartbeat"] = 4912
    result = qualify(rows)
    assert not result["qualified"]
    assert result["reason"] == "heartbeat went backwards (second publisher?)"
    # Heartbeat 0 (nothing published yet) is not a regression.
    rows = [dict(t=i / 10, ticks=i * 25, heartbeat=0 if i < 5 else i) for i in range(41)]
    assert qualify(rows)["qualified"]
