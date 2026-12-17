import json
from scripts.sim.acceptance import evaluate


def test_launcher_failure_and_contact_cannot_pass(tmp_path):
    assert evaluate(tmp_path, 1)["classification"] == "infrastructure"
    rows = [dict(truth=[0, 0, 0], robots=[.8, 0, 0, 0], ticks=i*10,
                 t=i*.04, collected=1) for i in range(3)]
    m = dict(passed=True, actors=[{}], fixture="single", clock_quality=dict(qualified=True))
    path = tmp_path / "trial.json"
    path.write_text(json.dumps(dict(rows=rows, metrics=m)))
    assert evaluate(tmp_path, 1)["classification"] == "infrastructure"
    assert evaluate(tmp_path, 0)["classification"] == "contact_review"
    rows[0]["robots"] = []
    path.write_text(json.dumps(dict(rows=rows, metrics=m)))
    assert evaluate(tmp_path, 0)["classification"] == "incomplete_actors"
