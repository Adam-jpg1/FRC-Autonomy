#!/usr/bin/env python3
"""One-command OFFLINE demo: the real decision code driving a simulated rover.

    python scripts/offline_demo.py                  # run, assert, write replay
    python scripts/offline_demo.py --out demo_output --screenshot

What is REAL here: PerceptionApp (world model, time alignment, pose
estimator, planner, follower, virtual controller, command status,
decision recorder, display publisher), the routine, and the receiver
reference model.  What is SIMULATED and labelled as such: the rover plant,
the roboRIO clock/odometry, object observations (ground truth projected
into the camera's field of view with noise -- NOT camera detections), the
intake/possession sensor and the score action.  No camera, GPU, robot or
network is used.  Nothing here shows that a real rover moves.

Scenario (practice-synthetic map, profile ``rover_mono``, differential):
two fuel targets; on the drive to the scoring pose that passes the crate, a
temporary blockage of both corridors past the crate (an explicit no-route hold), then
a robot that crosses the route ahead (a replan), then an odometry dropout
while driving (pose loss).  The routine runs drive-to-staging ->
acquire -> confirm possession -> drive to score -> score, twice.

Outputs in ``--out``: the decision log (JSONL), ``replay.html`` (open in a
browser: self-contained), ``summary.json`` and optionally ``replay.png``.
Exit code 0 only if every assertion passes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from frc_perception.app import PerceptionApp  # noqa: E402
from frc_perception.config import load_config  # noqa: E402
from frc_perception.decision_trace import load_run, viz_payload  # noqa: E402
from frc_perception.geometry import wrap_angle  # noqa: E402
from frc_perception.nt_io import VIZ_TABLE  # noqa: E402
from frc_perception.receiver_sim import ReceiverSim  # noqa: E402
from frc_perception.routine import (  # noqa: E402
    ACQUIRE, DONE, DRIVE_TO_SCORE, FAILED, Routine, RoutineConfig,
)
from frc_perception.sim import RobotPlant, ScriptedNT  # noqa: E402
from frc_perception.types import ObjectRole, Pose2d, RobotObservation  # noqa: E402

DT = 0.02
RIO_OFFSET = 1234.5          # the RIO clock has its own origin
EXPOSURE_LATENCY = 0.030     # simulated camera exposure -> app latency
OTHER_ROBOT_RADIUS = 0.35    # DEMO value (another practice rover)


class World:
    """Simulated ground truth.  Read by the simulator and the optional
    evaluation layer ONLY -- never by the decision code."""

    def __init__(self):
        self.fuel = {"A": (6.6, 1.0), "B": (2.0, 4.0)}
        self.robots = {}  # name -> (x, y)
        self.crossing = None  # (start_t, x0, y0, vx, vy, duration_s)
        self.blockage_until = None
        self.events = []

    def robot_positions(self, t):
        out = dict(self.robots)
        if self.crossing is not None:
            t0, x0, y0, vx, vy, duration = self.crossing
            k = min(duration, max(0.0, t - t0))
            if t - t0 <= duration + 0.5:  # afterwards it has driven out of the practice area
                out["crossing"] = (x0 + vx * k, y0 + vy * k)
        return out

    def plan_crossing(self, t, path, x, y, geometry):
        """A robot that crosses the planned route 2-3.2 m ahead of the rover,
        starting ~1.3 m to one side (inside the camera's view) at 0.45 m/s;
        it then leaves the practice area.  Start/end must be clear of walls
        and mapped structures."""
        def clear(px, py):
            margin = OTHER_ROBOT_RADIUS + 0.1
            inside = margin <= px <= geometry.length_m - margin and margin <= py <= geometry.width_m - margin
            return inside and float(geometry.blocking_distance(px, py, frozenset())) > margin
        for ahead_m in (2.4, 2.8, 3.2, 2.0):
            ahead = point_along(path, x, y, ahead_m)
            beyond = point_along(path, x, y, ahead_m + 0.2)
            if ahead is None or beyond is None:
                continue
            hx, hy = beyond[0] - ahead[0], beyond[1] - ahead[1]
            norm = math.hypot(hx, hy) or 1.0
            nx, ny = -hy / norm, hx / norm  # left of the route
            for offset in (1.3, 1.1):
                for side in (1.0, -1.0):
                    sx, sy = ahead[0] + side * offset * nx, ahead[1] + side * offset * ny
                    ex, ey = ahead[0] - side * offset * nx, ahead[1] - side * offset * ny
                    if not (clear(sx, sy) and clear(ex, ey) and clear(*ahead)):
                        continue
                    speed, distance = 0.45, 2 * offset
                    self.crossing = (t, sx, sy, (ex - sx) / distance * speed, (ey - sy) / distance * speed,
                                     distance / speed)
                    self.events.append({"t": t, "event": f"robot starts crossing the route {ahead_m} m ahead, "
                                        f"from ({sx:.2f}, {sy:.2f}) to ({ex:.2f}, {ey:.2f}) at {speed} m/s"})
                    return True
        return False
        hx, hy = beyond[0] - ahead[0], beyond[1] - ahead[1]
        norm = math.hypot(hx, hy) or 1.0
        nx, ny = -hy / norm, hx / norm  # left of the route
        for side in (1.0, -1.0):
            sx, sy = ahead[0] + side * 1.4 * nx, ahead[1] + side * 1.4 * ny
            ex, ey = ahead[0] - side * 1.4 * nx, ahead[1] - side * 1.4 * ny
            if all(0.4 <= px <= length - 0.4 for px in (sx, ex)) and all(0.4 <= py <= width - 0.4 for py in (sy, ey)):
                speed, distance = 0.45, 2.8
                self.crossing = (t, sx, sy, (ex - sx) / distance * speed, (ey - sy) / distance * speed, distance / speed)
                self.events.append({"t": t, "event": f"robot starts crossing the route 2.4 m ahead, from "
                                    f"({sx:.2f}, {sy:.2f}) to ({ex:.2f}, {ey:.2f}) at {speed} m/s"})
                return True
        return False


def synth_observations(world, history, cam_hfov, t, seq, rng):
    """Ground truth -> robot-frame observations at EXPOSURE time, within FOV."""
    exposure = t - EXPOSURE_LATENCY
    pose = sample_history(history, exposure)
    if pose is None:
        return []
    out = []
    targets = [("fuel", p) for p in world.fuel.values()] + \
              [("robot", p) for p in world.robot_positions(exposure).values()]
    for cls, (x, y) in targets:
        dx, dy = x - pose.x, y - pose.y
        rng_m = math.hypot(dx, dy)
        bearing = wrap_angle(math.atan2(dy, dx) - pose.theta)
        if rng_m > 6.0 or rng_m < 0.3 or abs(bearing) > cam_hfov / 2:
            continue
        noisy = rng_m * (1.0 + rng.gauss(0.0, 0.02))
        b = bearing + rng.gauss(0.0, 0.01)
        out.append(RobotObservation(
            camera_id="cam0", timestamp=exposure, class_name=cls,
            role=ObjectRole.GAME_PIECE if cls == "fuel" else ObjectRole.UNKNOWN,
            confidence=0.85, x_robot_m=noisy * math.cos(b), y_robot_m=noisy * math.sin(b),
            range_m=noisy, bearing_rad=b, quality=0.9, frame_sequence=seq, alliance_hint="unknown"))
    return out


def point_along(path, x, y, distance):
    from frc_perception.planner import lookahead_point, remaining_path, path_length
    rest, _ = remaining_path([tuple(p) for p in path], x, y)
    if path_length(rest) < distance + 0.5:
        return None
    return lookahead_point([tuple(p) for p in path], x, y, distance)


def sample_history(history, t):
    best = None
    for ts, pose in history:
        if ts <= t:
            best = pose
        else:
            break
    return best


def run(out_dir: str, seconds: float, seed: int) -> dict:
    rng = random.Random(seed)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    cfg = load_config(profile="rover_mono")
    cfg.networktables.server_override = "127.0.0.1"  # never used: in-memory NT
    cfg.localization.require_tag_initialization = False  # no tags in this sim
    cfg.navigation.allow_unverified_geometry = True  # SIMULATION on the synthetic practice map
    cfg.localization.apriltag.field_layout_path = os.path.join(out_dir, "no-tag-layout.json")
    cfg.navigation.opponent_radius_m = OTHER_ROBOT_RADIUS
    cfg.navigation.search_point_field = None
    cfg.controller.enabled = True  # IN MEMORY ONLY: feeds the simulated receiver
    cfg.logging.decision_log_dir = os.path.join(out_dir, "decisions")
    cfg.logging.viz_publish_every_n = 1
    os.environ.pop("FRC_DECISION_LOG_DIR", None)
    cfg.cameras[0].yaw_deg = 0.0  # simulated camera: straight ahead
    cfg.cameras[0].pitch_deg = 0.0
    cfg.cameras[0].roll_deg = 0.0

    nt = ScriptedNT()
    app = PerceptionApp(cfg, nt=nt)
    app.header["perception"] = ("SYNTHETIC: ground truth projected into the camera FOV with noise. "
                                "Not camera detections; not an accuracy test.")
    app.header["plant"] = "SIMULATED rover (sim.RobotPlant); not evidence of physical motion"
    app.start_trace(synchronous=True)
    hfov = math.radians(cfg.cameras[0].horizontal_fov_deg)

    world = World()
    plant = RobotPlant("differential", 1.0, 1.0, 0.0, max_accel_mps2=2.0, max_alpha_radps2=6.0)
    history = deque(maxlen=400)
    receiver = ReceiverSim()
    holding = {"has": False, "release_at": None}
    scored = []

    def possession():
        return holding["has"]

    def actuate(action):
        if action == "score" and holding["has"]:
            holding["release_at"] = t + 0.5
            return True
        return False

    routine = Routine(RoutineConfig(), app.navigator, app.geometry, possession, actuate, simulated=True)
    app.sim_ground_truth = lambda: {
        "rover": [plant.x, plant.y, plant.theta],
        "fuel": {k: list(v) for k, v in world.fuel.items()},
        "robots": {k: list(v) for k, v in world.robot_positions(t).items()},
        "robot_radius_m": OTHER_ROBOT_RADIUS,
        "holding": holding["has"], "routine": routine.status.state,
    }
    seq = [0]
    app.synthetic_observations = "offline_demo: ground truth projected into the camera FOV with noise"
    app._range_results = lambda results, now: synth_observations(world, history, hfov, now, seq[0], rng)

    viz_cycles = []
    nt_publish = nt.publish_table

    def capture(table, payload):
        nt_publish(table, payload)
        if table == VIZ_TABLE:
            viz_cycles.append((payload["cycle"], json.loads(payload["snapshot_json"])["cycle"]))
    nt.publish_table = capture

    acquires, drives_to_score, fast_cycles, runs = 0, 0, 0, 1
    dropout = None
    first_invalid = None
    last_valid_published = None
    motion = None
    min_robot_gap = math.inf
    min_static_clear = math.inf
    lateral_published = 0
    t = 100.0
    end = t + seconds
    while t < end:
        seq[0] += 1
        history.append((t, plant.pose))
        # -- scenario events, keyed to the routine so they always matter --
        state = routine.status.state
        plan = (app.last_snapshot.get("navigation") or {}).get("plan") if app.last_snapshot else None
        crossing_done = world.crossing is not None and t > world.crossing[0] + world.crossing[5] + 1.0
        # The blockage is keyed to the drive to score that must pass the
        # crate (starting west of it), whichever fuel the selector took
        # first -- not to a fixed run number.
        if state == DRIVE_TO_SCORE and plant.x < 3.4 and world.blockage_until is None and plan:
            # Two robots stop in BOTH corridors past the crate: for 6 s there
            # is no route at all, and the rover must hold and say why.
            world.robots["blockage_top"] = (4.0, 3.8)
            world.robots["blockage_low"] = (4.0, 0.8)
            world.blockage_until = t + 6.0
            world.events.append({"t": t, "event": "temporary blockage: robots stop in both corridors "
                                 "past the crate at (4.00, 3.80) and (4.00, 0.80)"})
        if world.blockage_until is not None and t > world.blockage_until and "blockage_top" in world.robots:
            world.robots.pop("blockage_top", None)
            world.robots.pop("blockage_low", None)
            world.events.append({"t": t, "event": "blockage removed"})
        if state == DRIVE_TO_SCORE and world.crossing is None and plan \
                and world.blockage_until is not None and t > world.blockage_until + 0.5 \
                and abs(nt.published_controller.get("left_y", 0.0)) >= 0.3:
            world.plan_crossing(t, plan["path"], plant.x, plant.y, app.geometry)
        driving = abs(nt.published_controller.get("left_y", 0.0)) >= 0.3
        fast_cycles = fast_cycles + 1 if driving else 0
        if dropout is None and drives_to_score >= 2 and fast_cycles >= 10 and crossing_done:
            dropout = (t, t + 1.5)
            world.events.append({"t": t, "event": "odometry DROPOUT begins (pose loss while driving)"})

        in_dropout = dropout is not None and dropout[0] <= t < dropout[1]
        if not in_dropout:
            nt.odometry = (plant.x, plant.y, plant.theta, (t - 0.005) - RIO_OFFSET)

        previous_state = routine.status.state
        routine.update(t, motion, fuel_known=bool(app.world.game_pieces(t)) or app.navigator.pursuing_fuel)
        if routine.status.state != previous_state:
            if routine.status.state == ACQUIRE:
                acquires += 1
            if routine.status.state == DRIVE_TO_SCORE:
                drives_to_score += 1

        app.step(now=t)
        motion = app.last_motion
        snap = app.last_snapshot
        nav_motion = snap["navigation"]["motion"]
        published = dict(nt.published_controller)
        if published.get("enabled") and published.get("left_x", 0.0) != 0.0:
            lateral_published += 1
        pose_valid = snap["pose"]["valid"]
        if pose_valid and published.get("enabled"):
            last_valid_published = (snap["cycle"], published.get("left_y", 0.0))
        if not pose_valid and in_dropout and first_invalid is None:
            first_invalid = {
                "cycle": snap["cycle"], "t": t,
                "published_left_y": published.get("left_y"), "published_left_x": published.get("left_x"),
                "semantic": snap["command"]["semantic"],
                "previous_cycle_left_y": last_valid_published[1] if last_valid_published else None,
            }

        out = receiver.update(t - RIO_OFFSET, published, "autonomous", True)
        nt.receiver_feedback = out.feedback(t - RIO_OFFSET)
        plant.step((out.left_x, out.left_y, out.right_x), cfg.controller, DT)

        # -- simulated intake / scorer -----------------------------------------
        if routine.status.state in (ACQUIRE, "CONFIRM_POSSESSION", "SEARCH") and not holding["has"]:
            for name, (fx, fy) in list(world.fuel.items()):
                if math.hypot(fx - plant.x, fy - plant.y) < 0.40:
                    holding["has"] = True
                    del world.fuel[name]
                    world.events.append({"t": t, "event": f"SIMULATED intake picked up fuel {name}"})
        if holding["release_at"] is not None and t >= holding["release_at"]:
            holding["has"], holding["release_at"] = False, None
            scored.append({"t": t, "pose": [plant.x, plant.y, plant.theta]})
            world.events.append({"t": t, "event": "SIMULATED score: piece released"})

        for name, (rx, ry) in world.robot_positions(t).items():
            min_robot_gap = min(min_robot_gap, math.hypot(rx - plant.x, ry - plant.y)
                                - OTHER_ROBOT_RADIUS - cfg.navigation.own_robot_radius_m)
        min_static_clear = min(min_static_clear, float(app.navigator.planner.clearance_at(plant.x, plant.y, []))
                               + cfg.navigation.wall_margin_extra_m * 0)
        if routine.finished:
            if routine.status.state == DONE and world.fuel:
                world.events.append({"t": t, "event": "routine DONE; restarting for the next fuel"})
                routine = Routine(RoutineConfig(), app.navigator, app.geometry, possession, actuate, simulated=True)
                runs += 1
            else:
                break
        t += DT

    app.stop()
    return {
        "app": app, "cfg": cfg, "plant": plant, "world": world, "routine": routine,
        "first_invalid": first_invalid, "scored": scored, "viz_cycles": viz_cycles,
        "min_robot_gap": min_robot_gap, "min_static_clear": min_static_clear,
        "lateral_published": lateral_published, "t_end": t,
    }


def check(result: dict) -> list:
    app, cfg, plant = result["app"], result["cfg"], result["plant"]
    log = load_run(cfg.logging.decision_log_dir)
    snaps = log["snapshots"]
    checks = []

    def record(name, ok, detail):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    fi = result["first_invalid"]
    record("final command on pose loss is exactly zero translation",
           fi is not None and fi["published_left_y"] == 0.0 and fi["published_left_x"] == 0.0
           and fi["semantic"] == "translation_inhibited",
           fi)

    # Every plan, checked against the inflated obstacles it was planned with.
    from frc_perception.planner import GridPlanner, CircleObstacle
    planner = app.navigator.planner
    need = cfg.navigation.own_robot_radius_m + cfg.navigation.safety_margin_m
    slack = cfg.navigation.grid_resolution_m * math.sqrt(2) * 0.5
    worst, plans_checked, through = math.inf, 0, 0
    seen_plans = set()
    for s in snaps:
        plan = s["navigation"].get("plan")
        if not plan or plan["plan_id"] in seen_plans:
            continue
        seen_plans.add(plan["plan_id"])
        # "moving" circles are robots the timing-aware crossing check handles
        # at the SAME instant (navigation.crossing_mode "timed"); the route
        # is deliberately not inflated around where they are now.
        obstacles = [CircleObstacle(o["x"], o["y"], o["radius_m"]) for o in s["navigation"]["obstacles"]
                     if o.get("kind") != "moving"]
        path = [tuple(p) for p in plan["path"]]
        clear = min(planner.segment_clearance(a, b, obstacles) for a, b in zip(path, path[1:])) \
            if len(path) > 1 else math.inf
        plans_checked += 1
        if plan.get("escaped_start"):
            continue
        worst = min(worst, clear)
        if clear < need - slack - 1e-6:
            through += 1
    record("no route through an inflated obstacle", through == 0 and plans_checked > 0,
           {"plans_checked": plans_checked, "worst_clearance_m": round(worst, 3),
            "required_m": round(need - slack, 3)})

    record("no strafe in differential mode",
           result["lateral_published"] == 0 and plant.strafe_rejected == 0,
           {"cycles_with_nonzero_left_x": result["lateral_published"],
            "plant_strafe_rejected": plant.strafe_rejected})

    record("path clearance: never in contact with robots or static structures",
           result["min_robot_gap"] > 0.0 and result["min_static_clear"] >= cfg.navigation.own_robot_radius_m - 0.02,
           {"min_gap_to_robot_surfaces_m": round(result["min_robot_gap"], 3),
            "min_centre_clearance_to_static_m": round(result["min_static_clear"], 3)})

    score = app.geometry.pose("score")
    if result["scored"]:
        last = result["scored"][-1]["pose"]
        pos_err = math.hypot(last[0] - score.x, last[1] - score.y)
        head_err = abs(wrap_angle(last[2] - score.theta))
    else:
        pos_err = head_err = math.inf
    record("final position/heading error at the scoring pose",
           len(result["scored"]) == 2 and pos_err <= score.tolerance_m + 0.05 and head_err <= math.radians(8),
           {"scored": len(result["scored"]), "position_error_m": round(pos_err, 3),
            "heading_error_deg": round(math.degrees(head_err), 2)})

    log_cycles = {s["cycle"] for s in snaps}
    viz = result["viz_cycles"]
    mismatched = [c for c in viz if c[0] != c[1] or c[0] not in log_cycles]
    record("trace and display cycle IDs match",
           viz and not mismatched,
           {"display_updates": len(viz), "mismatched": len(mismatched), "log_records": len(snaps)})

    replans = sum(1 for s in snaps if (s["navigation"].get("replan_reason") or "").startswith("path_obstructed"))
    stops = sum(1 for s in snaps if s["navigation"]["motion"]["stop_reason"] == "no_route")
    record("blockage caused a replan or an explicit stop", replans + stops > 0,
           {"obstruction_replans": replans, "no_route_stop_cycles": stops})
    return checks


def write_replay(out_dir: str, cfg) -> str:
    try:
        from tools.inspector.build import build_replay_html  # noqa: WPS433
    except ImportError:
        return "(inspector not built)"
    return build_replay_html(cfg.logging.decision_log_dir, os.path.join(out_dir, "replay.html"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(ROOT, "demo_output"))
    parser.add_argument("--seconds", type=float, default=150.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--screenshot", action="store_true", help="render replay.png (needs playwright)")
    parser.add_argument("--browser-check", action="store_true",
                        help="drive the generated replay.html in Chromium (tools/inspector/browser_check.js)")
    parser.add_argument("--open", action="store_true", help="open replay.html in your default browser")
    args = parser.parse_args()

    started = time.perf_counter()
    result = run(args.out, args.seconds, args.seed)
    wall = time.perf_counter() - started
    checks = check(result)
    stats = result["app"].navigator.stats()
    sim_seconds = result["t_end"] - 100.0
    summary = {
        "simulated_seconds": round(sim_seconds, 2),
        "cycles": int(round(sim_seconds / DT)),
        "wall_seconds": round(wall, 2),
        "platform": {"machine": platform.machine(), "processor": platform.processor() or platform.uname().processor,
                     "python": platform.python_version(), "system": platform.system(),
                     "cpu_count": os.cpu_count()},
        "planning": stats,
        "routine_history": result["routine"].status.history,
        "events": result["world"].events,
        "checks": checks,
        "note": ("SIMULATION. Observations are synthetic (not camera detections); the plant is simulated; "
                 "published/applied commands are not evidence that a real rover moved."),
    }
    replay = write_replay(args.out, result["cfg"])
    summary["replay_html"] = replay
    if args.screenshot:
        summary["screenshot"] = screenshot(replay, os.path.join(args.out, "replay.png"))
    browser_ok = True
    if args.browser_check:
        summary["browser_check"] = browser_check(replay, result["cfg"].logging.decision_log_dir)
        browser_ok = summary["browser_check"].get("failed", 1) == 0
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)

    print(f"\nOFFLINE DEMO (simulation; synthetic perception) -- {summary['cycles']} cycles, "
          f"{sim_seconds:.1f} s simulated in {wall:.1f} s wall")
    for e in result["world"].events:
        print(f"  t+{e['t'] - 100.0:6.2f}s  {e['event']}")
    print("\nASSERTIONS")
    for c in checks:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['check']}\n        {c['detail']}")
    p = stats
    print(f"\nPLANNING  cycles that planned={p['planning_cycles']} plans={p['plans_total']} "
          f"p50={p['cycle_plan_ms_p50']:.2f} ms p95={p['cycle_plan_ms_p95']:.2f} ms max={p['cycle_plan_ms_max']:.2f} ms "
          f"deadline={p['deadline_s'] * 1000:.0f} ms misses={p['deadline_misses']}  "
          f"[{summary['platform']['machine']}, {summary['platform']['cpu_count']} CPUs, Python {summary['platform']['python']}]")
    if args.browser_check:
        bc = summary["browser_check"]
        print(f"\nBROWSER CHECK (Chromium, 1366x768): {bc.get('passed', 0)} passed, {bc.get('failed', '?')} failed")
        for r in bc.get("results", []):
            if not r["ok"]:
                print(f"  FAIL  {r['name']}  {json.dumps(r['detail'])[:300]}")
        if "error" in bc:
            print(f"  {bc['error']}")
    print(f"\nreplay : {replay}\nsummary: {os.path.join(args.out, 'summary.json')}")
    if args.open:
        import webbrowser
        webbrowser.open("file://" + os.path.abspath(replay))
    return 0 if all(c["passed"] for c in checks) and browser_ok else 1


def browser_check(html: str, log_dir: str) -> dict:
    """Run tools/inspector/browser_check.js against the generated replay."""
    import subprocess
    script = os.path.join(ROOT, "tools", "inspector", "browser_check.js")
    try:
        done = subprocess.run(["node", script, html, log_dir], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": f"browser check unavailable: {exc}"}
    try:
        return json.loads(done.stdout)
    except json.JSONDecodeError:
        return {"error": f"browser check failed: {(done.stdout + done.stderr).strip()[-300:]}"}


def screenshot(html: str, png: str, cycle_hash: str = "#cycle=auto") -> str:
    """Render the replay with Node Playwright (the browser runs locally)."""
    import subprocess
    script = os.path.join(ROOT, "tools", "inspector", "screenshot.js")
    try:
        done = subprocess.run(["node", script, html, png, cycle_hash], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"screenshot unavailable: {exc}"
    if done.returncode != 0:
        return f"screenshot failed: {done.stderr.strip()[:300]}"
    return png


if __name__ == "__main__":
    sys.exit(main())
