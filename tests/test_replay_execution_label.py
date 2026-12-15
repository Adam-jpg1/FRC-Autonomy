"""Phase 2A: every physics replay names the execution architecture that ran.

Regression: replay.py only labelled time-parameterized fixtures, so every
other motion-reference replay (live collection, endpoint fixtures) fell back
to the endpoint wording and the decision drawer claimed "PathPlanner".
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))


def _row(t, tick):
    return dict(t=t, ticks=tick, fuel=None, robots=[], truth=[8.0, 4.0, 0.0], speeds=[0, 0, 0],
                collected=0, mode="", state="FOLLOWING", intake=False, valid=True)


@pytest.mark.parametrize("argv,expected", [
    (["run_full_sim.py", "--execution", "motion", "--fixture", "line"], "motion"),
    (["run_full_sim.py", "--execution", "endpoint", "--motion", "lateral"], "endpoint"),
    (["run_full_sim.py", "--execution", "rolling", "--fixture", "line"], "rolling"),
    (["run_full_sim.py", "--fixture", "line"], "endpoint"),
])
def test_header_names_execution(tmp_path, argv, expected):
    from replay import annotate
    (tmp_path / "command.json").write_text(json.dumps(argv))
    rows = [_row(0.02 * i, 100 + 5 * i) for i in range(10)]
    trial = tmp_path / "trial.json"
    trial.write_text(json.dumps(dict(metrics={}, rows=rows)))
    run, _, _ = annotate(trial)
    assert run["header"]["execution"] == expected
