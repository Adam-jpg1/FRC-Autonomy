"""Phase 3 benchmark plumbing: manifest resume and per-trial metrics."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))

import collection_bench as cb  # noqa: E402
from collection_metrics import metrics_from_rows  # noqa: E402


def test_plan_is_reproducible_and_complete():
    a = cb.plan(["line", "dense"], ["coverage", "sweeps"], [], [1, 2])
    b = cb.plan(["line", "dense"], ["coverage", "sweeps"], [], [1, 2])
    assert [t["key"] for t in a] == [t["key"] for t in b]
    assert len({t["key"] for t in a}) == 8
    assert all(t["status"] == "pending" for t in a)


def test_resume_keeps_statuses_and_only_queues_unfinished(tmp_path):
    m = tmp_path / "manifest.json"
    trials = cb.plan(["line"], ["coverage"], [], [1, 2, 3])
    trials[0]["status"] = "completed"
    trials[1]["status"] = "failed"
    trials[1]["error"] = "AssertionError: assist did not move robot"
    cb.save_manifest(m, trials, {})
    again = cb.load_manifest(m, cb.plan(["line"], ["coverage"], [], [1, 2, 3, 4]))
    by = {t["key"]: t for t in again}
    assert by[trials[0]["key"]]["status"] == "completed"
    assert by[trials[1]["key"]]["error"].startswith("AssertionError")
    assert len(cb.todo(again, retry=False)) == 2          # seed 3 and new seed 4
    assert len(cb.todo(again, retry=True)) == 3           # plus the failed one
    counts = json.loads(m.read_text())["counts"]
    assert counts == {"pending": 1, "completed": 1, "failed": 1, "unqualified": 0}


def _rows(points, path=None):
    rows = []
    for i, (t, c) in enumerate(points):
        x = path[i] if path else (t, 0.0, 0.0)
        rows.append(dict(ticks=int(round(t / 0.004)), collected=c, truth=list(x), reason=""))
    return rows


def test_idle_time_counts_long_gaps_and_the_unfinished_tail():
    rows = _rows([(0, 0), (0.5, 1), (1.0, 2), (3.5, 3), (4.0, 3), (6.0, 3)])
    m = metrics_from_rows(rows, available=5)
    # gap 1.0 -> 3.5 (2.5 s) plus tail 3.5 -> 6.0 (2.5 s); 0 -> 0.5 is short
    assert m["idle_s"] == 5.0
    done = metrics_from_rows(rows, available=3)
    assert done["idle_s"] == 2.5  # nothing left after the last piece


def test_path_and_heading_reversals():
    pts = [(i * 0.1, 0) for i in range(11)]
    path = [(i * 0.1, 0.0, 0.3 * ((-1) ** i)) for i in range(11)]  # wiggling heading
    m = metrics_from_rows(_rows(pts, path), available=1)
    assert abs(m["path_m"] - 1.0) < 1e-6
    assert m["heading_reversals_per_s"] > 5
    straight = metrics_from_rows(_rows(pts, [(i * 0.1, 0.0, 0.0) for i in range(11)]), available=1)
    assert straight["heading_reversals_per_s"] == 0


def test_suites_cover_the_required_cases_and_seed_sets_are_disjoint():
    from benchmark import CASES
    for name, cases in cb.SUITES.items():
        assert cases and all(c in CASES for c in cases), name
    uncrowded, traffic = set(cb.SUITES["uncrowded"]), set(cb.SUITES["traffic"])
    # Lines, dense and wide piles, irregular, competing regions, wall/corner,
    # depleted regions, isolated leftovers.
    assert {"line", "dense", "wide", "irregular", "concentrations", "wall_group",
            "corner", "depleted", "isolated"} <= uncrowded
    # Crossing traffic, parked obstacle, crowded six-robot field.
    assert {"cross", "repeat", "side_exit", "crowd"} <= traffic
    assert not set(cb.SEEDS["tuning"]) & set(cb.SEEDS["heldout"])


def test_suite_expands_to_cases_on_the_command_line():
    a = cb.parse(["--team", ".", "--out", "x", "--suite", "uncrowded", "--seed-set", "tuning"])
    assert a.cases == cb.SUITES["uncrowded"] and a.seeds == cb.SEEDS["tuning"]


def test_resume_rejects_incompatible_evidence(tmp_path):
    import pytest
    team = tmp_path / "team"
    team.mkdir()
    args = ["--team", str(team), "--out", str(tmp_path), "--cases", "line",
            "--seeds", "1", "--dry-run"]
    assert cb.main(args) == cb.main(args) == 0
    with pytest.raises(ValueError, match="incompatible"):
        cb.main(args + ["--seconds", "5"])
    (team / "build.gradle").write_text("changed")
    with pytest.raises(ValueError, match="incompatible"):
        cb.main(args)
