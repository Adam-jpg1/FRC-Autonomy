#!/usr/bin/env python3
"""Two crossing scenarios that start identically: the robot CLEARS our lane, or BRAKES in it.

    python scripts/crossing_scenarios.py            # run 4 cases, assert, write replays
    python scripts/crossing_scenarios.py --open     # ... and open both timed replays
    python scripts/crossing_scenarios.py --screenshot

Each scenario runs twice: with the timing-aware crossing decision
(``navigation.crossing_mode = "timed"``, the default) and with the previous
behaviour (``"swept"``: the other robot's predicted positions become static
circles the route avoids).  Same map, same start, same seed.

What is REAL: PerceptionApp (tracker, pose, planner, crossing decision,
follower, controller, decision log).  What is SIMULATED: the rover plant
(``rover_mono`` limits, differential), the other robot's motion, and the
observations (ground truth projected into the camera FOV with 2 % range
noise and 0.01 rad bearing noise -- NOT camera detections).  The planner
only ever sees those observations as they arrive, one camera frame per
cycle; the ground truth is read only by the simulator and the evaluation
below.  None of this measures camera accuracy or Jetson timing.

Layout (``data/fields/crossing_synthetic.json``, an empty SYNTHETIC 8 x 5 m
area): our rover starts at (0.8, 2.2) facing +x and drives to (7.2, 2.2).
A second robot starts at (5.2, 4.6) and from t = 0.5 s drives -y at
0.45 m/s, straight across our lane (y = 2.2) at about the time we would
reach x = 5.2.  It stays inside the rover's 70-degree camera view while it
approaches (a robot coming from further to the side is not seen in time by
one narrow camera -- see docs/CROSSING.md).  The two scenarios are
identical until t_brake (~5.4 s):

* ``clears``  -- it keeps going and parks at (5.2, 0.45), out of our lane;
* ``brakes``  -- it brakes at 2.0 m/s^2 and stops at (5.2, 2.25), in our lane.

Metrics (from ground truth, evaluation only):

* minimum clearance -- edge-to-edge distance between the two footprints;
* unnecessary stopped time -- seconds our rover was stopped (< 0.05 m/s,
  more than 0.5 m from the goal) although following its current route with its real limits
  would have stayed clear of the robot's TRUE future motion by the margin;
* route switches -- a new plan whose route leaves the previous one by more
  than 0.3 m (and, in brackets, every new plan id adopted);
* maneuver changes -- timed mode only: continue -> yield/hold/detour etc.;
* time to goal -- arrival (within tolerance, heading aligned) after start.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import webbrowser
from collections import deque
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import offline_demo as demo  # noqa: E402
from frc_perception.app import PerceptionApp  # noqa: E402
from frc_perception.config import load_config  # noqa: E402
from frc_perception.crossing import Trajectory, simulate_route  # noqa: E402
from frc_perception.decision_trace import load_run  # noqa: E402
from frc_perception.field_geometry import NamedPose  # noqa: E402
from frc_perception.receiver_sim import ReceiverSim  # noqa: E402
from frc_perception.sim import RobotPlant, ScriptedNT  # noqa: E402

DT = demo.DT
LANE_Y = 2.2
START = (0.8, LANE_Y, 0.0)
GOAL = (7.2, LANE_Y, 0.0)
# The other robot crosses our lane at right angles, far enough ahead that it
# stays inside the rover's single 70-degree camera view while it approaches
# (a robot coming from further to the side is not seen in time by one narrow
# camera -- see docs/CROSSING.md).  It drives -y from the start.
ROBOT_DIR = (0.0, -1.0)
ROBOT_START = (5.2, 4.6)
ROBOT_GO_T = 0.5
ROBOT_SPEED = 0.45
BRAKE_DECEL = 2.0
#: Distance along its path at which it starts braking: it stops with its
#: centre 0.05 m from our lane's centre line -- squarely in our way.
BRAKE_AT_S = (ROBOT_START[1] - (LANE_Y + 0.05)) - ROBOT_SPEED ** 2 / (2 * BRAKE_DECEL)
T_BRAKE = ROBOT_GO_T + BRAKE_AT_S / ROBOT_SPEED
CLEAR_END_S = ROBOT_START[1] - 0.45  # parks at y = 0.45, out of our lane
OTHER_RADIUS = demo.OTHER_ROBOT_RADIUS
SECONDS = 20.0
MAP = "data/fields/crossing_synthetic.json"


def robot_truth(scenario: str, t: float) -> Tuple[float, float]:
    """The other robot's TRUE position at scenario time t (s since start)."""
    if t <= ROBOT_GO_T:
        dist = 0.0
    elif scenario == "clears" or t <= T_BRAKE:
        dist = min(CLEAR_END_S, ROBOT_SPEED * (t - ROBOT_GO_T))
    else:
        tb = min(t - T_BRAKE, ROBOT_SPEED / BRAKE_DECEL)
        dist = BRAKE_AT_S + ROBOT_SPEED * tb - 0.5 * BRAKE_DECEL * tb * tb
    return (ROBOT_START[0] + ROBOT_DIR[0] * dist, ROBOT_START[1] + ROBOT_DIR[1] * dist)


class ScenarioWorld:
    """Ground truth for the simulator (never read by the decision code)."""

    def __init__(self, scenario: str, t0: float) -> None:
        self.scenario, self.t0 = scenario, t0
        self.fuel: Dict[str, Tuple[float, float]] = {}

    def robot_positions(self, t: float) -> Dict[str, Tuple[float, float]]:
        return {"crossing": robot_truth(self.scenario, t - self.t0)}


def run_case(scenario: str, mode: str, out_dir: str, seed: int = 11) -> dict:
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    rng = random.Random(seed)
    cfg = load_config(profile="rover_mono")
    cfg.networktables.server_override = "127.0.0.1"
    cfg.localization.require_tag_initialization = False
    cfg.navigation.allow_unverified_geometry = True  # SIMULATION on a synthetic map
    cfg.field_data.field_geometry_path = os.path.join(ROOT, MAP)
    cfg.localization.apriltag.field_layout_path = os.path.join(out_dir, "no-tag-layout.json")
    cfg.navigation.opponent_radius_m = OTHER_RADIUS
    cfg.navigation.search_point_field = None
    cfg.navigation.crossing_mode = mode
    cfg.controller.enabled = True  # IN MEMORY ONLY: feeds the simulated receiver
    cfg.logging.decision_log_dir = os.path.join(out_dir, "decisions")
    cfg.logging.viz_publish_every_n = 1
    os.environ.pop("FRC_DECISION_LOG_DIR", None)
    cam = cfg.cameras[0]
    cam.yaw_deg = cam.pitch_deg = cam.roll_deg = 0.0

    nt = ScriptedNT()
    app = PerceptionApp(cfg, nt=nt)
    app.header["perception"] = ("SYNTHETIC: ground truth projected into the camera FOV with noise. "
                                "Not camera detections; not an accuracy test.")
    app.header["plant"] = "SIMULATED rover (sim.RobotPlant); not evidence of physical motion"
    app.header["scenario"] = {
        "name": f"crossing_{scenario}", "crossing_mode": mode,
        "description": (f"other robot drives -y across our lane at {ROBOT_SPEED} m/s from t={ROBOT_GO_T} s; "
                        + ("keeps going and parks out of our lane" if scenario == "clears"
                           else f"brakes at t={T_BRAKE:.3f} s and stops in our lane")),
    }
    app.start_trace(synchronous=True)
    hfov = math.radians(cam.horizontal_fov_deg)

    t0 = 100.0
    world = ScenarioWorld(scenario, t0)
    plant = RobotPlant("differential", *START, max_accel_mps2=2.0, max_alpha_radps2=6.0)
    history: deque = deque(maxlen=400)
    receiver = ReceiverSim()
    seq = [0]
    app.synthetic_observations = "crossing_scenarios: ground truth projected into the camera FOV with noise"
    app._range_results = lambda results, now: demo.synth_observations(world, history, hfov, now, seq[0], rng)
    app.navigator.set_goal(NamedPose("goal", GOAL[0], GOAL[1], GOAL[2], 0.15))
    app.sim_ground_truth = lambda: {
        "rover": [plant.x, plant.y, plant.theta],
        "robots": {k: list(v) for k, v in world.robot_positions(t).items()},
        "robot_radius_m": OTHER_RADIUS, "fuel": {},
    }

    own_r = cfg.navigation.own_robot_radius_m
    need = cfg.navigation.crossing_margin_m
    timeline: List[dict] = []
    min_clear = math.inf
    arrived_t: Optional[float] = None
    stopped_s = unnecessary_s = 0.0
    plan_ids: List[int] = []
    prev_path: Optional[List[Tuple[float, float]]] = None
    route_switches = 0
    t = t0
    while t < t0 + SECONDS:
        seq[0] += 1
        history.append((t, plant.pose))
        nt.odometry = (plant.x, plant.y, plant.theta, (t - 0.005) - demo.RIO_OFFSET)
        app.step(now=t)
        snap = app.last_snapshot
        nav = snap["navigation"]
        motion = nav["motion"]
        published = dict(nt.published_controller)
        out = receiver.update(t - demo.RIO_OFFSET, published, "autonomous", True)
        nt.receiver_feedback = out.feedback(t - demo.RIO_OFFSET)
        plant.step((out.left_x, out.left_y, out.right_x), cfg.controller, DT)

        rx, ry = world.robot_positions(t)["crossing"]
        clear = math.hypot(rx - plant.x, ry - plant.y) - own_r - OTHER_RADIUS
        min_clear = min(min_clear, clear)
        plan = nav.get("plan")
        if plan and (not plan_ids or plan["plan_id"] != plan_ids[-1]):
            path = [tuple(p) for p in plan["path"]]
            if prev_path is not None and _route_differs(prev_path, path, plant.x, plant.y):
                route_switches += 1
            plan_ids.append(plan["plan_id"])
            prev_path = path
        crossing = nav.get("crossing") or {}
        speed = math.hypot(plant.vx, plant.vy)
        if arrived_t is None and motion.get("stop_reason") == "arrived":
            arrived_t = t - t0
        near_goal = math.hypot(plant.x - GOAL[0], plant.y - GOAL[1]) < 0.5  # final alignment is not a crossing stop
        if arrived_t is None and speed < 0.05 and t - t0 > 0.5 and not near_goal:
            stopped_s += DT
            path = [tuple(p) for p in ((nav.get("follower") or {}).get("path") or (plan or {}).get("path") or [])]
            if path and _true_continue_clear(cfg, scenario, plant, path, t - t0, own_r, need):
                unnecessary_s += DT
        timeline.append({
            "t": round(t - t0, 3), "cycle": snap["cycle"],
            "chosen": crossing.get("chosen"), "transition": crossing.get("transition"),
            "why": crossing.get("why"), "stop_reason": motion.get("stop_reason"),
            "replan": nav.get("replan_reason"), "plan_id": (plan or {}).get("plan_id"),
            "left_y": published.get("left_y"), "right_x": published.get("right_x"),
            "left_x": published.get("left_x", 0.0),
            "rover": [round(plant.x, 3), round(plant.y, 3), round(plant.theta, 4)],
            "speed": round(speed, 3), "clearance": round(clear, 3),
        })
        if arrived_t is not None and t - t0 > arrived_t + 1.0:
            break
        t += DT
    app.stop()
    stats = app.navigator.stats()
    return {
        "scenario": scenario, "mode": mode, "out_dir": out_dir, "cfg": cfg,
        "min_clearance_m": min_clear, "unnecessary_stopped_s": unnecessary_s, "stopped_s": stopped_s,
        "route_switches": route_switches, "plans": len(plan_ids),
        "time_to_goal_s": arrived_t, "crossing_switches": stats.get("crossing_switches"),
        "planning": {k: stats[k] for k in ("planning_cycles", "cycle_plan_ms_p50", "cycle_plan_ms_p95",
                                           "cycle_plan_ms_max", "deadline_misses")},
        "timeline": timeline,
    }


def _route_differs(a, b, x, y, tol: float = 0.30) -> bool:
    """True when route b leaves route a by more than ``tol`` somewhere ahead."""
    from frc_perception.planner import remaining_path
    rest, _ = remaining_path(list(a), x, y)
    ref = [(x, y)] + list(rest)

    def dist_to(px, py):
        best = math.inf
        for (ax, ay), (bx, by) in zip(ref, ref[1:]):
            dx, dy = bx - ax, by - ay
            L = dx * dx + dy * dy
            u = 0.0 if L <= 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
            best = min(best, math.hypot(px - ax - u * dx, py - ay - u * dy))
        return best if len(ref) > 1 else math.hypot(px - ref[0][0], py - ref[0][1])

    for (ax, ay), (bx, by) in zip(b, b[1:]):
        for k in range(11):
            u = k / 10
            if dist_to(ax + (bx - ax) * u, ay + (by - ay) * u) > tol:
                return True
    return False


def _true_continue_clear(cfg, scenario, plant, path, t_rel, own_r, need) -> bool:
    """Evaluation only: would driving the current route NOW have stayed clear
    of the robot's TRUE future motion?  Uses the same rover limits."""
    traj: Trajectory = simulate_route(cfg.navigation, (plant.x, plant.y, plant.theta), path, 0.0,
                                      cfg.navigation.crossing_horizon_s, 0.05)
    for tt, x, y, _v in traj.samples:
        rx, ry = robot_truth(scenario, t_rel + tt)
        if math.hypot(x - rx, y - ry) - own_r - OTHER_RADIUS < need:
            return False
    return True


def first_divergence(a: List[dict], b: List[dict]) -> Optional[dict]:
    for x, y in zip(a, b):
        keys = ("chosen", "stop_reason", "plan_id", "left_y", "right_x")
        if any(x[k] != y[k] for k in keys):
            return {"t": x["t"], "cycle": x["cycle"],
                    "clears": {k: x[k] for k in keys + ("why",)},
                    "brakes": {k: y[k] for k in keys + ("why",)}}
    return None


def decision_phases(timeline: List[dict]) -> List[dict]:
    """Compress the per-cycle crossing choice into phases for the report."""
    phases: List[dict] = []
    for row in timeline:
        label = row["chosen"] or "none"
        if row["stop_reason"] == "arrived":
            label = "arrived"
        elif row["stop_reason"] and row["stop_reason"] not in ("", None):
            label = f"stop:{row['stop_reason']}"
        if not phases or phases[-1]["action"] != label:
            phases.append({"from_t": row["t"], "action": label, "why": row["why"] or row["replan"] or ""})
        phases[-1]["to_t"] = row["t"]
    return phases


def check(results: Dict[Tuple[str, str], dict]) -> List[dict]:
    checks = []

    def record(name, ok, detail):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    for (scenario, mode), r in results.items():
        record(f"{scenario}/{mode}: no contact with the other robot", r["min_clearance_m"] > 0.0,
               {"min_clearance_m": round(r["min_clearance_m"], 3)})
        record(f"{scenario}/{mode}: reached the goal", r["time_to_goal_s"] is not None,
               {"time_to_goal_s": r["time_to_goal_s"]})
    a, b = results[("clears", "timed")], results[("brakes", "timed")]
    div = first_divergence(a["timeline"], b["timeline"])
    record("timed: identical decisions until the robot's motion differs",
           div is not None and div["t"] >= T_BRAKE - 1e-9,
           {"t_brake_s": round(T_BRAKE, 3), "first_difference": div})
    record("timed: keeps clear of the robot by the crossing margin (clears)",
           a["min_clearance_m"] >= a["cfg"].navigation.crossing_margin_m - 0.05,
           {"min_clearance_m": round(a["min_clearance_m"], 3)})
    acts_a = {p["action"] for p in decision_phases(a["timeline"])}
    acts_b = {p["action"] for p in decision_phases(b["timeline"])}
    record("timed: the decision changes once the evidence changes", acts_a != acts_b or a["route_switches"] != b["route_switches"],
           {"clears": sorted(acts_a), "brakes": sorted(acts_b)})
    return checks


def write_replays(results) -> Dict[Tuple[str, str], str]:
    out = {}
    for key, r in results.items():
        html = os.path.join(r["out_dir"], "replay.html")
        subprocess.run([sys.executable, "-m", "tools.inspector.build", os.path.join(r["out_dir"], "decisions"),
                        "-o", html], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        out[key] = html
    return out


def print_report(results, checks) -> None:
    print(f"\nPlatform: {platform.machine()}, {os.cpu_count()} CPUs, Python {platform.python_version()} "
          "(SIMULATED rover and observations; camera accuracy and Jetson timing UNVERIFIED)\n")
    print("| scenario | crossing mode | min clearance | stopped (unnecessary) | route switches (new plans) | time to goal |"
          " maneuver changes | planning p95 / max, misses |")
    print("|---|---|---|---|---|---|---|---|")
    for (scenario, mode), r in results.items():
        p = r["planning"]
        print(f"| {scenario} | {mode}{' (previous)' if mode == 'swept' else ''} | {r['min_clearance_m']:.2f} m | "
              f"{r['stopped_s']:.2f} s ({r['unnecessary_stopped_s']:.2f} s) | {r['route_switches']} ({r['plans'] - 1}) | "
              f"{'%.2f s' % r['time_to_goal_s'] if r['time_to_goal_s'] is not None else 'not reached'} | "
              f"{r['crossing_switches'] if r['crossing_switches'] is not None else '-'} | "
              f"{(p['cycle_plan_ms_p95'] or 0):.1f} / {(p['cycle_plan_ms_max'] or 0):.1f} ms, "
              f"{p['deadline_misses']} of {p['planning_cycles']} |")
    for scenario in ("clears", "brakes"):
        print(f"\nTimed decisions, {scenario}:")
        for ph in decision_phases(results[(scenario, "timed")]["timeline"]):
            print(f"  {ph['from_t']:5.2f}-{ph['to_t']:5.2f} s  {ph['action']:<18} {ph['why'][:110]}")
    print()
    for c in checks:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['check']}")
        if not c["passed"] or "identical" in c["check"]:
            print(f"        {c['detail']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "crossing_output"))
    ap.add_argument("--open", action="store_true", help="open the two timed replays in a browser")
    ap.add_argument("--screenshot", action="store_true", help="save PNGs of key frames (needs node + playwright)")
    ap.add_argument("--seeds", type=int, default=0,
                    help="also rerun every case with N observation-noise seeds and summarize")
    args = ap.parse_args(argv)
    results = {}
    for scenario in ("clears", "brakes"):
        for mode in ("timed", "swept"):
            results[(scenario, mode)] = run_case(scenario, mode, os.path.join(args.out, f"{scenario}_{mode}"))
    checks = check(results)
    replays = write_replays(results)
    print_report(results, checks)
    summary = {
        f"{s}_{m}": {k: v for k, v in r.items() if k not in ("cfg", "timeline")}
        | {"phases": decision_phases(r["timeline"])} for (s, m), r in results.items()
    }
    summary["checks"] = checks
    summary["t_brake_s"] = T_BRAKE
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("\nReplays:")
    for (s, m), html in replays.items():
        print(f"  {s}/{m}: {html}")
    if args.seeds:
        sweep(args.out, args.seeds)
    if args.screenshot:
        shoot(results, replays)
    if args.open:
        for s in ("clears", "brakes"):
            webbrowser.open("file://" + os.path.abspath(replays[(s, "timed")]))
    return 0 if all(c["passed"] for c in checks) else 1


def sweep(out: str, n: int) -> None:
    rows = {}
    for seed in range(1, n + 1):
        for scenario in ("clears", "brakes"):
            for mode in ("timed", "swept"):
                r = run_case(scenario, mode, os.path.join(out, "seeds", f"{scenario}_{mode}_{seed}"), seed=seed)
                rows.setdefault((scenario, mode), []).append(r)
    print(f"\nNoise-seed sweep ({n} seeds per case): min / median / max")
    print("| scenario | mode | min clearance (m) | stopped (s) | time to goal (s) | reached |")
    print("|---|---|---|---|---|---|")

    def mmm(vals):
        vals = sorted(vals)
        return f"{vals[0]:.2f} / {vals[len(vals) // 2]:.2f} / {vals[-1]:.2f}" if vals else "-"
    for (scenario, mode), rs in rows.items():
        reached = [r["time_to_goal_s"] for r in rs if r["time_to_goal_s"] is not None]
        print(f"| {scenario} | {mode} | {mmm([r['min_clearance_m'] for r in rs])} | "
              f"{mmm([r['stopped_s'] for r in rs])} | {mmm(reached)} | {len(reached)}/{len(rs)} |")


def shoot(results, replays) -> None:
    for (s, m), html in replays.items():
        if m != "timed":
            continue
        div = first_divergence(results[("clears", "timed")]["timeline"], results[("brakes", "timed")]["timeline"])
        cycles = {"before": _cycle_at(results[(s, m)]["timeline"], T_BRAKE - 0.6),
                  "after": _cycle_at(results[(s, m)]["timeline"], (div or {}).get("t", T_BRAKE) + 0.8)}
        for label, cycle in cycles.items():
            png = os.path.join(os.path.dirname(html), f"{label}.png")
            demo.screenshot(html, png, f"#cycle={cycle}")
            print(f"  screenshot {s}/{label}: {png}")


def _cycle_at(timeline, t):
    return min(timeline, key=lambda r: abs(r["t"] - t))["cycle"]


if __name__ == "__main__":
    raise SystemExit(main())
