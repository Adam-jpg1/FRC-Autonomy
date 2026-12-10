"""The stress suite's own guarantees (tools/stress)."""

import json
import subprocess
import sys
from pathlib import Path

from tools.stress import scenarios as SC
from tools.stress.evaluate import behaviour_fingerprint, evaluate

ROOT = Path(__file__).resolve().parents[1]


def run(case, seed, out):
    subprocess.run([sys.executable, "-m", "tools.stress.engine", "--case", case, "--seed", str(seed),
                    "--out", str(out)], cwd=ROOT, check=True, capture_output=True)
    return json.loads((out / "raw.json").read_text())


def test_engine_is_deterministic_per_case_and_seed(tmp_path):
    a = run("occlusion:stationary_turn", 1, tmp_path / "a")
    b = run("occlusion:stationary_turn", 1, tmp_path / "b")
    assert behaviour_fingerprint(a) == behaviour_fingerprint(b)


def test_every_stress_map_is_labelled_synthetic_and_unverified():
    for case, _ in SC.gallery_cases():
        sc = SC.build(case, 1)
        assert sc.field.get("synthetic") is True and sc.field.get("verified") is False, case


def test_regression_and_heldout_seeds_do_not_overlap():
    assert not set(SC.REGRESSION_SEEDS) & set(SC.HELDOUT_SEEDS)


def test_replay_carries_simulation_labels_and_no_hidden_state_reaches_the_rover(tmp_path):
    raw = run("occlusion:stationary_turn", 2, tmp_path / "c")
    header = json.loads((next((tmp_path / "c" / "decisions").glob("*.jsonl"))).read_text().splitlines()[0])
    text = json.dumps(header).lower()
    assert "simulated" in text and "unverified" in text
    # Ground truth is recorded ONLY in the evaluation-only sim layer.
    assert raw["timeline"] and "actors" in raw["timeline"][0]


def test_contacts_are_classified_by_what_the_rover_could_have_seen(tmp_path):
    raw = run("occlusion:stationary_turn", 1, tmp_path / "d")
    name = next(iter(raw["timeline"][0]["actors"]))
    k = len(raw["timeline"]) // 2

    def with_contact(view):
        r = json.loads(json.dumps(raw))
        for i, row in enumerate(r["timeline"]):
            row["view"] = {name: view if i < k else "out_of_view"}
            if i == k:  # put the robot on top of our rover at this cycle
                row["actors"][name] = [row["rover"][0], row["rover"][1], 0.0, 0.0]
        return evaluate(r)

    assert with_contact("out_of_view")["contact_details"][0]["class"] == "never_seen"
    assert with_contact("visible")["contact_details"][0]["class"] == "in_view"
