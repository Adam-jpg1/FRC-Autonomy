"""Label conversion and held-out evaluation helpers (requirement 3)."""

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))

import convert_labels  # noqa: E402
import evaluate_heldout  # noqa: E402


def test_label_text_maps_both_bumper_classes_to_robot():
    text, problems = convert_labels.convert_label_text("0 .5 .5 .1 .1\n1 .2 .2 .1 .1\n2 .7 .7 .2 .2\n7 .1 .1 .1 .1\n")
    assert text.splitlines() == ["0 .5 .5 .1 .1", "1 .2 .2 .1 .1", "1 .7 .7 .2 .2"]
    assert len(problems) == 1  # the unknown class is reported, not silently mapped


def make_dataset(root):
    for split in ("train", "val"):
        os.makedirs(os.path.join(root, "images", split, "session_a"))
        os.makedirs(os.path.join(root, "labels", split, "session_a"))
        with open(os.path.join(root, "images", split, "session_a", "f1.png"), "wb") as handle:
            handle.write(b"not really a png")
        with open(os.path.join(root, "labels", split, "session_a", "f1.txt"), "w") as handle:
            handle.write("2 .5 .5 .2 .2\n0 .1 .1 .05 .05\n")


def test_conversion_is_nondestructive(tmp_path):
    src = tmp_path / "dataset"
    make_dataset(str(src))
    before = {p: open(p, "rb").read() for p in map(str, src.rglob("*")) if os.path.isfile(p)}
    manifest = convert_labels.convert(str(src), str(tmp_path / "out"))
    after = {p: open(p, "rb").read() for p in map(str, src.rglob("*")) if os.path.isfile(p)}
    assert before == after  # source untouched
    assert manifest["counts"]["train"] == {"images": 1, "fuel": 1, "robot": 1}
    converted = (tmp_path / "out" / "labels" / "train" / "session_a" / "f1.txt").read_text()
    assert converted.split()[0] == "1"
    assert (tmp_path / "out" / "conversion_manifest.json").exists()
    with pytest.raises(SystemExit):  # refuses to overwrite
        convert_labels.convert(str(src), str(tmp_path / "out"))
    with pytest.raises(SystemExit):  # refuses to write inside the source
        convert_labels.convert(str(src), str(src / "nested"))


def test_matching_counts_legacy_predictions_as_robots():
    truth = [("robot", (0, 0, 10, 10)), ("fuel", (20, 20, 24, 24)), ("fuel", (50, 50, 54, 54))]
    predicted = [("robot", (1, 1, 10, 10), 0.9), ("fuel", (20, 20, 24, 24), 0.8), ("fuel", (80, 80, 84, 84), 0.7)]
    m = evaluate_heldout.match(truth, predicted)
    assert m["robot"] == {"tp": 1, "fn": 0, "fp": 0}
    assert m["fuel"] == {"tp": 1, "fn": 1, "fp": 1}


def test_heldout_evaluation_reports_missing_weights_honestly(tmp_path):
    done = subprocess.run([sys.executable, os.path.join(ROOT, "training", "evaluate_heldout.py"),
                           "--weights", str(tmp_path / "missing.pt"), "--heldout", str(tmp_path)],
                          capture_output=True, text=True)
    assert done.returncode == 2
    assert "NOT EVALUATED" in done.stdout and "recall" not in done.stdout.lower().split("not evaluated")[0]


def test_heldout_refuses_sessions_seen_in_training(tmp_path):
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"x")
    make_dataset(str(tmp_path / "train_ds"))
    os.makedirs(tmp_path / "heldout" / "session_a" / "images")
    done = subprocess.run([sys.executable, os.path.join(ROOT, "training", "evaluate_heldout.py"),
                           "--weights", str(weights), "--heldout", str(tmp_path / "heldout"),
                           "--training-dataset", str(tmp_path / "train_ds")], capture_output=True, text=True)
    assert done.returncode == 2 and "session_a" in done.stdout
