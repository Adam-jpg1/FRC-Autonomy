"""The one-command offline demo, run as a test (requirement 8).

The perception input is synthetic and the motion is a simulated plant: this
checks decision code, not camera accuracy or real driving.
"""

import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_demo():
    spec = importlib.util.spec_from_file_location("offline_demo", os.path.join(ROOT, "scripts", "offline_demo.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_offline_demo_assertions_pass(tmp_path):
    demo = load_demo()
    result = demo.run(str(tmp_path), seconds=150.0, seed=7)
    checks = demo.check(result)
    failed = [c for c in checks if not c["passed"]]
    assert len(checks) >= 7
    assert not failed, failed


def test_goal_trial_rehearsal_arrives_with_heading(tmp_path):
    import json
    import subprocess
    import sys

    done = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "goal_trial.py"), "--sim", "--log-dir", str(tmp_path)],
        capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    summary = json.loads((tmp_path / "trial_summary.json").read_text())
    assert summary["outcome"] == "arrived" and summary["drive_profile"] == "differential"
    assert summary["simulated_truth"]["position_error_m"] <= summary["goal"]["tolerance_m"]
    assert summary["simulated_truth"]["heading_error_deg"] <= 6.0
    assert summary["receiver_feedback_seen"]  # the simulated receiver echoed our heartbeat
