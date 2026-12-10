"""The one-command offline demo, run as a test (requirement 8).

The perception input is synthetic and the motion is a simulated plant: this
checks decision code, not camera accuracy or real driving.
"""

import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_demo():
    spec = importlib.util.spec_from_file_location("offline_demo", os.path.join(ROOT, "scripts", "offline_demo.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    demo = load_demo()
    result = demo.run(str(out), seconds=150.0, seed=7)
    demo.write_replay(str(out), result["cfg"])
    return demo, result, out


def test_offline_demo_assertions_pass(demo_run):
    demo, result, _ = demo_run
    checks = demo.check(result)
    failed = [c for c in checks if not c["passed"]]
    assert len(checks) >= 7
    assert not failed, failed


def test_generated_replay_in_a_real_browser(demo_run):
    """The ACTUAL replay.html the demo writes, driven in Chromium: every
    frc-decision/2 record loads, direct seek to the pose dropout, the exact
    follower path is drawn, step/scrub/seek agree, headings and left/right
    (tools/inspector/browser_check.js)."""
    import json
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    probe = subprocess.run(["node", "-e", "require('playwright')"], capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip("playwright is not available to node")
    _, _, out = demo_run
    replay = out / "replay.html"
    assert replay.exists()
    done = subprocess.run(["node", os.path.join(ROOT, "tools", "inspector", "browser_check.js"),
                           str(replay), str(out / "decisions")], capture_output=True, text=True, timeout=300)
    report = json.loads(done.stdout) if done.stdout.strip().startswith("{") else None
    assert report is not None, done.stdout[-2000:] + done.stderr[-2000:]
    failed = [r for r in report["results"] if not r["ok"]]
    assert not failed, failed
    assert report["passed"] >= 20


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
