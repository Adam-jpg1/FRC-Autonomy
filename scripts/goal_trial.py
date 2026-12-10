#!/usr/bin/env python3
"""Taped-goal trial: drive to ONE field pose and measure how close it got.

    # 1. Rehearse offline (simulated rover; proves nothing about the real one)
    python scripts/goal_trial.py --sim

    # 2. On the rover, READ-ONLY: plans and display only, no stick commands
    python scripts/goal_trial.py --profile rover_mono

    # 3. On the rover, DRIVING (deadman in hand, receiver gate verified)
    python scripts/goal_trial.py --profile rover_mono --enable-drive --max-speed 0.4

The goal is a named pose from the profile's field-geometry file (default
``taped_goal``) or ``--goal X,Y,HEADING_DEG`` in that file's frame.  Tape the
same point on the floor.  Every cycle is recorded to the decision log, so the
trial can be replayed in the inspector afterwards.

What this script can and cannot tell you:

* "requested"/"published" are what this process asked for.  "applied" is
  shown only if the roboRIO receiver echoes our heartbeat
  (docs/RECEIVER_CONTRACT.md).  Neither proves the rover moved.
* The final error it prints is ODOMETRY-REPORTED.  The physical result is
  the tape-measured position you type in at the end (or pass with
  ``--measured``); only that number is evidence of where the rover went.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from frc_perception.config import load_config, validate_config  # noqa: E402
from frc_perception.field_geometry import NamedPose  # noqa: E402
from frc_perception.geometry import wrap_angle  # noqa: E402


def parse_triplet(text: str):
    try:
        x, y, heading = (float(v) for v in text.split(","))
    except ValueError:
        raise SystemExit(f"expected X,Y,HEADING_DEG, got {text!r}")
    return x, y, heading


def resolve_goal(app, args) -> NamedPose:
    if args.goal:
        x, y, heading = parse_triplet(args.goal)
        return NamedPose("cli_goal", x, y, math.radians(heading), args.tolerance or 0.10)
    if app.geometry is None:
        raise SystemExit("no field geometry loaded; pass --goal X,Y,HEADING_DEG")
    try:
        pose = app.geometry.pose(args.pose)
    except KeyError:
        raise SystemExit(f"pose {args.pose!r} not in {app.geometry.path}; have {sorted(app.geometry.poses)}")
    if args.tolerance:
        pose = NamedPose(pose.name, pose.x, pose.y, pose.theta, args.tolerance)
    return pose


def errors(goal: NamedPose, x: float, y: float, theta: float):
    position = math.hypot(goal.x - x, goal.y - y)
    heading = None if goal.theta is None else abs(math.degrees(wrap_angle(goal.theta - theta)))
    return position, heading


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", default="rover_mono")
    parser.add_argument("--pose", default="taped_goal", help="named pose in the field-geometry file")
    parser.add_argument("--goal", default="", help="X,Y,HEADING_DEG instead of a named pose")
    parser.add_argument("--tolerance", type=float, default=0.0, help="arrival tolerance, m")
    parser.add_argument("--max-speed", type=float, default=0.4, help="speed cap for the trial, m/s")
    parser.add_argument("--timeout", type=float, default=30.0, help="give up after N seconds")
    parser.add_argument("--enable-drive", action="store_true",
                        help="publish stick commands (default: read-only, nothing is commanded)")
    parser.add_argument("--sim", action="store_true", help="offline rehearsal with a simulated rover")
    parser.add_argument("--start", default="", help="--sim only: X,Y,HEADING_DEG start (default: 'start' pose)")
    parser.add_argument("--measured", default="", help="tape-measured final X,Y,HEADING_DEG (skips the prompt)")
    parser.add_argument("--log-dir", default="", help="decision log directory (default: logs/goal_trials/<time>)")
    args = parser.parse_args()

    cfg = load_config(args.profile)
    cfg.navigation.max_speed_mps = min(cfg.navigation.max_speed_mps, args.max_speed)
    cfg.logging.decision_log_dir = args.log_dir or os.path.join(
        ROOT, "logs", "goal_trials", time.strftime("%Y%m%d-%H%M%S") + ("-sim" if args.sim else ""))
    cfg.logging.viz_publish_every_n = 1
    os.environ.pop("FRC_DECISION_LOG_DIR", None)
    if cfg.navigation.mode != "planner":
        raise SystemExit(f"navigation.mode is {cfg.navigation.mode!r}; the trial needs the planner")

    from frc_perception.app import PerceptionApp

    if args.sim:
        from frc_perception.receiver_sim import ReceiverSim
        from frc_perception.sim import RobotPlant, ScriptedNT

        cfg.networktables.server_override = "127.0.0.1"  # in-memory NT, never contacted
        cfg.localization.require_tag_initialization = False
        cfg.navigation.allow_unverified_geometry = True  # simulation only
        cfg.controller.enabled = True  # in memory only: feeds the simulated receiver
        nt = ScriptedNT()
        app = PerceptionApp(cfg, nt=nt)
        app.header["plant"] = "SIMULATED rover (goal_trial --sim); not evidence of physical motion"
        app.start_trace(synchronous=True)
        start = parse_triplet(args.start) if args.start else None
        if start is None:
            pose = app.geometry.pose("start") if app.geometry and "start" in app.geometry.poses else None
            start = (pose.x, pose.y, math.degrees(pose.theta or 0.0)) if pose else (1.0, 1.0, 0.0)
        plant = RobotPlant(cfg.navigation.drive_profile, start[0], start[1], math.radians(start[2]),
                           max_accel_mps2=2.0, max_alpha_radps2=6.0)
        receiver = ReceiverSim()
        app.sim_ground_truth = lambda: {"rover": [plant.x, plant.y, plant.theta]}
    else:
        issues = [i for i in validate_config(cfg) if i.severity == "FAIL"]
        if issues:
            for issue in issues:
                print(f"CONFIG FAIL {issue.where}: {issue.message}")
            return 1
        cfg.controller.enabled = bool(args.enable_drive)
        app = PerceptionApp(cfg)
        app.install_signal_handlers()
        app.start()

    goal = resolve_goal(app, args)
    app.navigator.set_goal(goal)
    mode = "SIMULATED" if args.sim else ("DRIVING" if args.enable_drive else "READ-ONLY (nothing commanded)")
    print(f"goal {goal.name}: ({goal.x:.2f}, {goal.y:.2f}) heading "
          f"{'any' if goal.theta is None else f'{math.degrees(goal.theta):.0f} deg'} "
          f"tol {goal.tolerance_m:.2f} m | profile {cfg.profile} / {cfg.navigation.drive_profile} | "
          f"cap {cfg.navigation.max_speed_mps:.2f} m/s | {mode}")
    print(f"decision log: {cfg.logging.decision_log_dir}  (run {app.run_id})")

    period = 1.0 / cfg.loop_hz
    t0 = 100.0 if args.sim else time.monotonic()
    t = t0
    arrived_cycles, outcome, last_print = 0, "timeout", -1.0
    applied_seen = False
    try:
        while t - t0 < args.timeout and not getattr(app, "_stop_requested", False):
            if args.sim:
                nt.odometry = (plant.x, plant.y, plant.theta, t - 0.005)
                app.step(now=t)
                out = receiver.update(t, dict(nt.published_controller), "autonomous", True)
                nt.receiver_feedback = out.feedback(t)
                plant.step((out.left_x, out.left_y, out.right_x), cfg.controller, period)
            else:
                started = time.monotonic()
                app.step(started)
            snap = app.last_snapshot or {}
            motion = (snap.get("navigation") or {}).get("motion") or {}
            command = snap.get("command") or {}
            applied_seen = applied_seen or command.get("applied") is not None
            if t - last_print >= 1.0:
                last_print = t
                pose = snap.get("pose") or {}
                print(f"  t={t - t0:5.1f}s pose={'VALID' if pose.get('valid') else 'INVALID'} "
                      f"({pose.get('x', float('nan')):.2f}, {pose.get('y', float('nan')):.2f}) "
                      f"stop={motion.get('stop_reason') or '-'} reason={motion.get('reason', '')[:60]}")
            if motion.get("stop_reason") == "arrived":
                arrived_cycles += 1
                if arrived_cycles >= 10:
                    outcome = "arrived"
                    break
            else:
                arrived_cycles = 0
            if args.sim:
                t += period
            else:
                elapsed = time.monotonic() - started
                if elapsed < period:
                    time.sleep(period - elapsed)
                t = time.monotonic()
    except KeyboardInterrupt:
        outcome = "interrupted"
    finally:
        app.navigator.set_goal(None)
        app.stop()

    snap = app.last_snapshot or {}
    pose = snap.get("pose") or {}
    summary = {
        "run_id": app.run_id, "outcome": outcome, "mode": mode, "profile": cfg.profile,
        "drive_profile": cfg.navigation.drive_profile, "goal": goal.as_dict(),
        "duration_s": round(t - t0, 2), "decision_log": cfg.logging.decision_log_dir,
        "receiver_feedback_seen": applied_seen,
    }
    if pose.get("valid"):
        position, heading = errors(goal, pose["x"], pose["y"], pose["theta"])
        summary["odometry_reported"] = {"x": pose["x"], "y": pose["y"],
                                        "heading_deg": math.degrees(pose["theta"]),
                                        "position_error_m": position, "heading_error_deg": heading}
    if args.sim:
        position, heading = errors(goal, plant.x, plant.y, plant.theta)
        summary["simulated_truth"] = {"position_error_m": position, "heading_error_deg": heading}

    measured = args.measured
    if not measured and not args.sim and args.enable_drive and sys.stdin.isatty():
        measured = input("\nTape-measure the rover's CENTRE and heading in the same frame as the goal.\n"
                         "Enter X,Y,HEADING_DEG (blank to skip): ").strip()
    if measured:
        x, y, heading = parse_triplet(measured)
        position, heading_err = errors(goal, x, y, math.radians(heading))
        summary["tape_measured"] = {"x": x, "y": y, "heading_deg": heading,
                                    "position_error_m": position, "heading_error_deg": heading_err}

    print("\n" + json.dumps(summary, indent=2))
    if not args.sim:
        if not args.enable_drive:
            print("\nREAD-ONLY run: nothing was commanded; no motion is implied.")
        elif not applied_seen:
            print("\nNo receiver feedback was seen: commands were PUBLISHED, never confirmed APPLIED.")
        if "tape_measured" not in summary:
            print("No tape measurement recorded: the odometry error above is not a physical result.")
    os.makedirs(cfg.logging.decision_log_dir, exist_ok=True)
    with open(os.path.join(cfg.logging.decision_log_dir, "trial_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"\nreplay: python -m tools.inspector.build {cfg.logging.decision_log_dir} -o trial.html")
    return 0 if outcome == "arrived" else 1


if __name__ == "__main__":
    raise SystemExit(main())
