import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.sim import collection_bench as bench

storage = bench.storage


def test_budget_and_verified_compression(tmp_path):
    p = tmp_path / "java.log"
    p.write_bytes(b"x" * (storage.MIB + 1))
    with pytest.raises(RuntimeError, match="log budget"):
        storage.check_space(tmp_path, 1, 1)
    with pytest.raises(RuntimeError, match="reserve"):
        storage.check_space(tmp_path, 10**12)
    with pytest.raises(ValueError, match="unowned"):
        storage.compact(tmp_path, "foreign", False)
    dest = tmp_path / "java.log.gz"
    dest.write_bytes(b"other evidence")
    with pytest.raises(FileExistsError):
        storage.compress(p)
    assert p.stat().st_size == storage.MIB + 1
    assert dest.read_bytes() == b"other evidence"


def test_retention_uses_outcomes_and_preserves_attempts(tmp_path, monkeypatch):
    import collection_metrics
    import execution_report

    def launch(cmd, check, env):
        out = Path(cmd[cmd.index("--out") + 1])
        seed = int(cmd[cmd.index("--seed") + 1])
        out.mkdir()
        (out / ".benchmark-owner").write_text(env["FRC_BENCH_OWNER"])
        (out / "trial.json").write_text(str(seed))
        (out / "replay.html").write_text("render")
        (out / "decisions").mkdir()
        (out / "decisions/decisions-run.jsonl").write_text(str(seed))
        (out / "java.log").write_text("log")
        return SimpleNamespace(returncode=int(seed in (2, 4)))

    monkeypatch.setattr(bench.subprocess, "run", launch)
    monkeypatch.setattr(execution_report, "read", lambda p: {})
    monkeypatch.setattr(execution_report, "report", lambda t: {"clock": {"qualified": True}})
    monkeypatch.setattr(collection_metrics, "trial_metrics",
                        lambda p: {"contacts": int(p.read_text() == "5"), "final": 4})
    team = tmp_path / "team"
    team.mkdir()
    args = ["--team", str(team), "--out", str(tmp_path), "--cases", "line",
            "--seeds", "1", "2", "3", "4", "5", "--reserve-mib", "1"]
    assert bench.main(args) == bench.main(args) == 0
    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 5
    for row in rows:
        folder = Path(row["out"])
        assert (folder / "replay.html").exists() == (row["seed"] in (1, 2, 5))
        assert gzip.open(folder / "java.log.gz").read() == b"log"
        assert gzip.open(folder / "decisions/decisions-run.jsonl.gz").read() == (folder / "trial.json").read_bytes()
    stats = json.loads((tmp_path / "aggregate.json").read_text())
    assert sum(item["pickups"] for item in stats.values()) == 20
    assert len(stats) == 3


def test_inspector_loads_rotated_compressed_decisions(tmp_path):
    from frc_perception.decision_trace import SCHEMA, load_run
    for n in range(2):
        path = tmp_path / f"decisions-test-{n:03d}.jsonl"
        path.write_text(json.dumps(dict(schema=SCHEMA, cycle=n)) + "\n")
        storage.compress(path)
    assert [s["cycle"] for s in load_run(str(tmp_path))["snapshots"]] == [0, 1]
