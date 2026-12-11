"""Run ONE stress case: the production decision code driving a simulated rover.

    python -m tools.stress.engine --case three_futures:brakes --seed 1 --out stress_output/x \
        [--impl-root /path/to/other/checkout] [--impl-label timed@a5251f2] [--crossing-mode swept]

REAL (from ``--impl-root``, default this checkout): PerceptionApp -- tracker,
pose, target selection, planner, crossing decision, follower, controller,
command status, decision log -- and the routine.  SIMULATED and labelled:
the rover plant, the other robots (scripted, see ``actors.py``), the
observations (ground truth projected into the configured camera's field of
view from the rover's OWN pose, with occlusion by nearer robots, seeded
noise and optional jitter/drops: NOT camera detections), the intake, the
scorer, the roboRIO odometry and the receiver.  The planner never reads
ground truth or actor scripts.

Noise is counter-based: the noise on actor A's detection in frame k depends
only on (seed, A, k), so two implementations see identical noise for
identical geometry even when their rovers take different routes.

Writes ``<out>/decisions/*.jsonl`` (replayable) and ``<out>/raw.json`` (the
per-cycle ground-truth timeline used by the evaluation).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _import_impl(impl_root: Optional[str]):
    """Put the implementation under test first on sys.path."""
    root = os.path.abspath(impl_root or ROOT)
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    if ROOT not in sys.path:
        sys.path.append(ROOT)  # tools.stress itself
    import frc_perception  # noqa: F401
    loaded = os.path.dirname(os.path.dirname(os.path.abspath(frc_perception.__file__)))
    if os.path.realpath(loaded) != os.path.realpath(root):
        raise RuntimeError(f"frc_perception loaded from {loaded}, expected {root}")
    return root


DT = 0.02
RIO_OFFSET = 1234.5
T0 = 100.0
CAM_RANGE_M = 6.0
FUEL_RADIUS_M = 0.075
PICKUP_M = 0.40


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def noise(seed: int, stream: str, k: int) -> random.Random:
    return random.Random(f"{seed}:{stream}:{k}")


def visible_set(pose, targets, others, hfov):
    """Which targets the camera can see from ``pose`` (ground truth geometry).

    targets/others: name -> (x, y, radius).  A target is hidden when a nearer
    robot covers >= 60 % of its angular width.  Returns name -> (range, bearing,
    status) with status "visible" | "occluded" | "out_of_view".
    """
    px, py, th = pose
    out = {}
    polar = {}
    for name, (x, y, r) in others.items():
        d = math.hypot(x - px, y - py)
        if d > 1e-6:
            polar[name] = (d, wrap(math.atan2(y - py, x - px) - th), math.asin(min(1.0, r / d)))
    for name, (x, y, r) in targets.items():
        d = math.hypot(x - px, y - py)
        b = wrap(math.atan2(y - py, x - px) - th)
        if d < 0.3 or d > CAM_RANGE_M or abs(b) > hfov / 2:
            out[name] = (d, b, "out_of_view")
            continue
        w = math.asin(min(1.0, r / max(d, r)))
        hidden = False
        for oname, (od, ob, ow) in polar.items():
            if oname == name or od >= d - 0.05:
                continue
            lo, hi = max(b - w, ob - ow), min(b + w, ob + ow)
            if hi - lo >= 0.6 * 2 * w:
                hidden = True
                break
        out[name] = (d, b, "occluded" if hidden else "visible")
    return out


def _wall_stats(ms, deadline_ms, stats):
    """Whole navigator.plan() wall time measured by the engine (this container,
    not the Jetson).  Used when decisions run on frozen clocks."""
    xs = sorted(ms)
    q = lambda p: round(xs[min(len(xs) - 1, int(p * len(xs)))], 3) if xs else None
    return {"planning_cycles": len(xs), "cycle_plan_ms_p50": q(0.5), "cycle_plan_ms_p95": q(0.95),
            "cycle_plan_ms_max": round(xs[-1], 3) if xs else None,
            "deadline_misses": sum(1 for v in xs if v > deadline_ms), "crossing_switches": stats.get("crossing_switches"),
            "timing": "engine-measured navigator.plan() wall time on this container; decisions used frozen clocks"}


def run(case: str, seed: int, out_dir: str, impl_root: Optional[str] = None, impl_label: str = "current",
        crossing_mode: Optional[str] = None, substeps: int = 1,
        overrides: Optional[Dict[str, Any]] = None, deterministic_planning: bool = True) -> Dict[str, Any]:
    """``substeps``: physics sub-steps per 20 ms control cycle (contacts are checked
    at every sub-step; the decision code still runs once per cycle).  1 = the normal
    suite.  ``overrides``: dotted config overrides that define an implementation
    variant (e.g. ``{"navigation.unseen_guard_policy": "stop_look"}``)."""
    root = _import_impl(impl_root)
    from frc_perception.app import PerceptionApp
    from frc_perception.config import load_config
    from frc_perception.field_geometry import NamedPose
    from frc_perception.receiver_sim import ReceiverSim
    from frc_perception.routine import ACQUIRE, CONFIRM_POSSESSION, DONE, SEARCH, Routine, RoutineConfig
    from frc_perception.sim import RobotPlant, ScriptedNT
    from frc_perception.types import ObjectRole, Pose2d, RobotObservation, TagObservation

    from tools.stress.scenarios import build
    sc = build(case, seed)

    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    map_path = os.path.join(out_dir, "map.json")
    with open(map_path, "w", encoding="utf-8") as fh:
        json.dump(sc.field, fh, indent=1)

    cfg = load_config(profile="rover_mono")
    cfg.networktables.server_override = "127.0.0.1"   # never used: in-memory NT
    cfg.localization.require_tag_initialization = False
    cfg.navigation.allow_unverified_geometry = True    # SIMULATION on a synthetic map
    cfg.field_data.field_geometry_path = map_path
    cfg.localization.apriltag.field_layout_path = os.path.join(out_dir, "no-tag-layout.json")
    cfg.navigation.opponent_radius_m = 0.35
    cfg.navigation.search_point_field = None
    if crossing_mode:
        cfg.navigation.crossing_mode = crossing_mode
    for dotted, value in list(sc.cfg.items()) + list((overrides or {}).items()):
        obj = cfg
        parts = dotted.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        setattr(obj, parts[-1], value)
    cfg.controller.enabled = True   # IN MEMORY ONLY: feeds the simulated receiver
    cfg.logging.decision_log_dir = os.path.join(out_dir, "decisions")
    cfg.logging.viz_publish_every_n = 1
    os.environ.pop("FRC_DECISION_LOG_DIR", None)
    cam = cfg.cameras[0]
    cam.yaw_deg = cam.pitch_deg = cam.roll_deg = 0.0
    hfov = math.radians(cam.horizontal_fov_deg)
    deg = dict(sc.degrade)

    nt = ScriptedNT()
    app = PerceptionApp(cfg, nt=nt)
    app.header["perception"] = ("SYNTHETIC: ground truth projected into the configured camera's field of view "
                                "from the rover's own pose, with occlusion and seeded noise. Not camera "
                                "detections; not an accuracy test.")
    app.header["plant"] = "SIMULATED rover (sim.RobotPlant); not evidence of physical motion"
    app.header["scenario"] = {
        "name": sc.case, "family": sc.family, "title": sc.title, "description": sc.description,
        "seed": sc.seed, "implementation": impl_label, "crossing_mode": cfg.navigation.crossing_mode,
        "impl_root": os.path.relpath(root, ROOT) if root != ROOT else ".",
        "simulated_latency": deg or {"latency_s": 0.030, "note": "fixed simulated exposure latency"},
        "latency_note": "SIMULATED latencies; Jetson timing is UNVERIFIED until measured on the Jetson.",
        "ground_truth": "evaluation only (Layers -> SIM ground truth); never read by the decision code",
    }
    app.start_trace(synchronous=True)

    plant_accel = max(cfg.navigation.max_accel_mps2, cfg.navigation.max_decel_mps2)
    own_r = cfg.navigation.own_robot_radius_m
    plant = RobotPlant(cfg.navigation.drive_profile, *sc.start, max_accel_mps2=plant_accel,
                       max_alpha_radps2=cfg.navigation.max_alpha_radps2)
    history: deque = deque(maxlen=500)
    receiver = ReceiverSim()
    fuel = dict(sc.fuel)
    holding = {"has": False, "release_at": None}
    scores: List[Dict[str, Any]] = []
    pickups: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    t = T0
    k = [0]

    def rel(tt: float) -> float:
        return tt - T0

    def actor_truth(tt: float) -> Dict[str, Tuple[float, float, float, float]]:
        return {a.name: a.state(rel(tt)) for a in sc.actors}

    def in_burst(tt: float) -> bool:
        every = deg.get("burst_every_s")
        if not every:
            return False
        phase = random.Random(f"{seed}:burst").uniform(0, every)
        return ((rel(tt) - phase) % every) < deg.get("burst_len_s", 0.0)

    vis_log: Dict[str, str] = {}

    def observe(now: float) -> List[Any]:
        frame = k[0]
        lat = deg.get("latency_s", 0.030) + deg.get("latency_jitter_s", 0.0) * noise(seed, "lat", frame).uniform(-1, 1)
        exposure = now - lat
        pose = None
        for ts, p in history:
            if ts <= exposure:
                pose = p
            else:
                break
        if pose is None:
            return []
        stamp = exposure + (noise(seed, "stamp", frame).gauss(0.0, deg["stamp_error_s"]) if deg.get("stamp_error_s") else 0.0)
        truth = actor_truth(exposure)
        robots = {a.name: (truth[a.name][0], truth[a.name][1], a.radius_m) for a in sc.actors}
        targets = dict(robots)
        targets.update({f"fuel:{n}": (x, y, FUEL_RADIUS_M) for n, (x, y) in fuel.items()})
        seen = visible_set(pose, targets, robots, hfov)
        out = []
        for name, (d, b, status) in seen.items():
            if not name.startswith("fuel:"):
                vis_log[name] = status
            if status != "visible":
                continue
            if deg.get("drop_prob") and noise(seed, "drop:" + name, frame).random() < deg["drop_prob"]:
                continue
            if in_burst(exposure):
                continue
            g = noise(seed, "det:" + name, frame)
            scale = next((a.range_scale for a in sc.actors if a.name == name), 1.0)
            rng_m = d * scale * (1.0 + g.gauss(0.0, sc.noise["range_frac"]))
            bb = b + g.gauss(0.0, sc.noise["bearing_rad"])
            is_fuel = name.startswith("fuel:")
            out.append(RobotObservation(
                camera_id=cam.name, timestamp=stamp, class_name="fuel" if is_fuel else "robot",
                role=ObjectRole.GAME_PIECE if is_fuel else ObjectRole.UNKNOWN,
                confidence=0.85, x_robot_m=rng_m * math.cos(bb), y_robot_m=rng_m * math.sin(bb),
                range_m=rng_m, bearing_rad=bb, quality=0.9, frame_sequence=frame, alliance_hint="unknown"))
        # Stable across processes (Python's hash() of strings is randomized per process,
        # which made every pair of runs look different from the first cycle).
        obs_sig[0] = hashlib.sha1(repr(tuple((o.class_name, round(o.x_robot_m, 4), round(o.y_robot_m, 4),
                                               round(o.timestamp - T0, 4)) for o in out)).encode()).hexdigest()[:12]
        return out

    obs_sig = [0]
    # Deterministic planning: the A* search is bounded by its expansion budget
    # only, not by the wall-clock deadline, so a run's decisions do not depend
    # on how loaded this machine is (24 runs on 4 CPUs changed routes).  The
    # navigator still MEASURES planning time and deadline misses on its own
    # clock; those are this container's timings, not the Jetson's.
    wall_plan = []   # engine-measured wall time of every navigator.plan() call (ms)
    deadline_ms = float(getattr(app.navigator.cfg, "planning_deadline_s", 0.02)) * 1000.0
    if deterministic_planning and hasattr(app.navigator, "planner"):
        app.navigator.planner.clock = lambda: 0.0
        app.navigator.clock = lambda: 0.0
        _plan = app.navigator.plan

        def timed_plan(*a, **k):
            t_0 = time.perf_counter()
            try:
                return _plan(*a, **k)
            finally:
                wall_plan.append((time.perf_counter() - t_0) * 1000.0)
        app.navigator.plan = timed_plan
    app.synthetic_observations = "tools/stress: ground truth projected into the camera FOV (occlusion, seeded noise)"
    app._range_results = lambda results, now: observe(now)

    # ---- localization simulation (shove family) -------------------------------
    # Three INDEPENDENT sensor streams, never ground truth handed over:
    #  * wheel odometry, integrated from what the encoders saw (a shove is
    #    mostly invisible to them) in the RIO's own arbitrary frame;
    #  * the gyro, which sees every rotation (it is in the odometry heading);
    #  * tag frames: one solve per visible tag from the TRUE pose at exposure,
    #    shifted by the map's survey error for that tag, plus seeded noise.
    loc = dict(sc.loc or {})
    lsim: Dict[str, Any] = {"odom": [0.0, 0.0, 0.0], "frame": 0, "held": None, "last": None,
                            "shove_t0": None, "shove_done": None, "first_usable": None,
                            "frames": 0, "usable_frames": 0, "applied": 0.0}
    if loc:
        ltags = {int(k): tuple(v) for k, v in loc["tags"].items()}
        believed = {int(k): tuple(v) for k, v in (loc.get("believed") or {}).items()}
        only = set(loc.get("only_tags") or ltags)
        faults = loc.get("faults") or {}
        rec_dist = 4.0   # "usable" for the evaluation; fixed so every implementation is judged alike

        def blacked_out(tt: float) -> bool:
            b = loc.get("blackout") or {}
            if "window_s" in b and b["window_s"][0] <= rel(tt) < b["window_s"][1]:
                return True
            if "after_shove_s" in b and lsim["shove_t0"] is not None:
                return lsim["shove_t0"] + b["after_shove_s"][0] <= rel(tt) < lsim["shove_t0"] + b["after_shove_s"][1]
            if "after_shove_s" in b and lsim["shove_t0"] is None:
                sh = loc.get("shove") or {}
                # Blackout starts slightly BEFORE the push: when the rover
                # is about to reach the push point.
                return bool(sh) and plant.x >= sh["when_x"] - 0.3
            return False

        def make_tag_obs(frame_key=None, **kw):
            # Older implementations (the baseline) have no frame_key field.
            try:
                return TagObservation(frame_key=frame_key, **kw)
            except TypeError:
                o = TagObservation(**kw)
                o.frame_key = frame_key
                return o

        def tag_frame(now: float) -> List[Any]:
            lsim["frame"] += 1
            frame = lsim["frame"]
            exposure = now - 0.030
            pose = None
            for ts, p in history:
                if ts <= exposure:
                    pose = p
            if pose is None or blacked_out(exposure):
                return []
            px, py, pth = pose
            g = noise(seed, "tag", frame)
            out = []
            wild = faults.get("wild_frame_at_s")
            if wild is not None and lsim.get("wild_frame") is None and rel(exposure) >= wild:
                lsim["wild_frame"] = frame          # exactly ONE frame
            is_wild = lsim.get("wild_frame") == frame
            conflict = any(0 <= rel(exposure) - c < 0.02 * loc["frame_every"]
                           for c in faults.get("conflict_frames_at_s") or ())
            for tid, (tx, ty, facing) in sorted(ltags.items()):
                if tid not in only:
                    continue
                d = math.hypot(tx - px, ty - py)
                bearing = wrap(math.atan2(ty - py, tx - px) - pth)
                view = abs(wrap(math.atan2(py - ty, px - tx) - facing))
                if d > loc["tag_range_m"] or abs(bearing) > hfov / 2 or view > math.radians(loc["tag_max_view_deg"]):
                    continue
                sigma = loc["tag_noise_m"] + loc["tag_noise_per_m"] * d
                bx, by = believed.get(tid, (0.0, 0.0))
                if is_wild:
                    bx, by = bx + faults["wild_offset"][0], by + faults["wild_offset"][1]
                solved = Pose2d(px + bx + g.gauss(0, sigma), py + by + g.gauss(0, sigma),
                                wrap(pth + g.gauss(0, loc["tag_noise_rad"] * (1 + d / 3))))
                out.append(make_tag_obs(
                    camera_id=cam.name, timestamp=exposure, tag_id=tid, robot_pose=solved, distance_m=d,
                    decision_margin=60.0, hamming=0, pose_error=None, frame_key=(cam.name, 0, frame)))
            if conflict and out:
                # A second solve in the SAME frame from a tag id that disagrees.
                o0 = out[0]
                cx, cy = faults["conflict_offset"]
                out.append(make_tag_obs(
                    camera_id=cam.name, timestamp=exposure, tag_id=99, distance_m=o0.distance_m,
                    robot_pose=Pose2d(o0.robot_pose.x + cx, o0.robot_pose.y + cy, o0.robot_pose.theta),
                    decision_margin=60.0, hamming=0, pose_error=None, frame_key=(cam.name, 0, frame)))
            if out:
                lsim["frames"] += 1
                if min(o.distance_m for o in out) <= rec_dist:
                    lsim["usable_frames"] += 1
                    if lsim["shove_t0"] is not None and lsim["first_usable"] is None:
                        lsim["first_usable"] = rel(exposure)
                        events.append({"t": rel(exposure), "kind": "first_tag_evidence",
                                       "label": f"first usable tag frame since the shove began (tags "
                                                f"{sorted(o.tag_id for o in out)}, {min(o.distance_m for o in out):.1f} m)",
                                       "source": "simulation"})
            return out

        def sim_detect_tags(frames, now):
            k_ = k[0]
            dup, swap = faults.get("duplicate_every"), faults.get("swap_every")
            if k_ % loc["frame_every"] != 0:
                # Off cycles: deliver a held (out-of-order) frame or a duplicate.
                if lsim["held"] is not None and lsim.get("release_next"):
                    held, lsim["held"], lsim["release_next"] = lsim["held"], None, False
                    return held
                if dup and lsim["last"] and lsim["frame"] % dup == 0 and not lsim.get("dup_sent") == lsim["frame"]:
                    lsim["dup_sent"] = lsim["frame"]
                    return list(lsim["last"])
                return []
            obs = tag_frame(now)
            if swap and obs and lsim["frame"] % swap == 0 and lsim["held"] is None:
                lsim["held"], lsim["release_next"] = obs, False
                return []
            if lsim["held"] is not None:
                lsim["release_next"] = True          # the newer frame first, the older one next cycle
            lsim["last"] = obs
            return obs
        app._detect_tags = sim_detect_tags

    routine = None
    is_routine = sc.task["type"] == "routine"

    def possession():
        return holding["has"]

    def actuate(action):
        if action == "score" and holding["has"]:
            holding["release_at"] = t + 0.5
            return True
        return False

    if is_routine:
        routine = Routine(RoutineConfig(), app.navigator, app.geometry, possession, actuate, simulated=True)
    else:
        gx, gy, gdeg, gtol = sc.task["pose"]
        app.navigator.set_goal(NamedPose("goal", gx, gy, math.radians(gdeg), gtol))

    def sim_truth():
        tr = actor_truth(t)
        return {
            "rover": [plant.x, plant.y, plant.theta],
            "robots": {n: [round(v[0], 3), round(v[1], 3)] for n, v in tr.items()},
            "robot_velocity": {n: [round(v[2], 3), round(v[3], 3)] for n, v in tr.items()},
            "robot_radius_m": max([a.radius_m for a in sc.actors] or [0.35]),
            "robot_radii": {a.name: a.radius_m for a in sc.actors},
            "robot_roles": {a.name: a.role for a in sc.actors},
            "camera_view": dict(vis_log),
            "fuel": {n: [round(x, 3), round(y, 3)] for n, (x, y) in fuel.items()},
            "holding": holding["has"], "routine": routine.status.state if routine else None,
            "scores": len(scores),
        }
    app.sim_ground_truth = sim_truth

    cmd_queue: deque = deque()
    fb_queue: deque = deque()
    timeline: List[Dict[str, Any]] = []
    prev_path = None
    motion = None
    done_at: Optional[float] = None
    odom_drop = deg.get("odom_dropout")
    wall0 = time.perf_counter()
    max_scores = sc.task.get("max_scores", 1)
    while t < T0 + sc.duration_s:
        k[0] += 1
        history.append((t, (plant.x, plant.y, plant.theta)))
        if not (odom_drop and odom_drop[0] <= rel(t) < odom_drop[1]):
            if loc:
                o = lsim["odom"]
                nt.odometry = (o[0], o[1], o[2], (t - 0.005) - RIO_OFFSET)
            else:
                nt.odometry = (plant.x, plant.y, plant.theta, (t - 0.005) - RIO_OFFSET)
        if routine is not None:
            before = routine.status.state
            routine.update(t, motion, fuel_known=bool(app.world.game_pieces(t)) or app.navigator.pursuing_fuel)
            if routine.status.state != before:
                events.append({"t": rel(t), "kind": "routine", "label": f"routine {before} -> {routine.status.state}",
                               "why": routine.status.reason, "source": "decision"})
        app.step(now=t)
        motion = app.last_motion
        snap = app.last_snapshot
        navd = snap["navigation"]
        mot = navd.get("motion") or {}
        published = dict(nt.published_controller)
        cmd_queue.append(published)
        delivered = cmd_queue[0] if len(cmd_queue) > deg.get("command_delay_cycles", 0) else {}
        if len(cmd_queue) > deg.get("command_delay_cycles", 0):
            cmd_queue.popleft()
        out = receiver.update(t - RIO_OFFSET, delivered, "autonomous", True)
        fb_queue.append(out.feedback(t - RIO_OFFSET))
        if len(fb_queue) > deg.get("feedback_delay_cycles", 0):
            nt.receiver_feedback = fb_queue.popleft()
        sub_clear = None
        p_before = (plant.x, plant.y, plant.theta)
        if substeps <= 1:
            plant.step((out.left_x, out.left_y, out.right_x), cfg.controller, DT)
        else:
            for j in range(substeps):
                plant.step((out.left_x, out.left_y, out.right_x), cfg.controller, DT / substeps)
                ts = rel(t) + DT * (j + 1) / substeps
                for a in sc.actors:
                    ax, ay = a.pos(ts)
                    c = math.hypot(ax - plant.x, ay - plant.y) - own_r - a.radius_m
                    if sub_clear is None or c < sub_clear[0]:
                        sub_clear = (round(c, 5), a.name, round(ts, 4))

        if loc:
            # Encoders: what the wheels drove (all of it) ...
            ddx, ddy, ddth = plant.x - p_before[0], plant.y - p_before[1], wrap(plant.theta - p_before[2])
            c0, s0 = math.cos(p_before[2]), math.sin(p_before[2])
            fwd, left = c0 * ddx + s0 * ddy, -s0 * ddx + c0 * ddy
            sh = loc.get("shove")
            push = (0.0, 0.0, 0.0)
            if sh:
                if lsim["shove_t0"] is None and plant.x >= sh["when_x"]:
                    lsim["shove_t0"] = rel(t)
                    events.append({"t": rel(t), "kind": "shove",
                                   "label": f"SIMULATED shove: {sh['dy']:.2f} m sideways"
                                            + (f", {math.degrees(sh['dtheta']):.0f} deg" if sh["dtheta"] else "")
                                            + f"; wheels see {sh['wheels_see'] * 100:.0f} %",
                                   "source": "simulation"})
                if lsim["shove_t0"] is not None and lsim["shove_done"] is None:
                    frac = DT / sh["duration_s"]
                    lsim["applied"] += frac
                    if lsim["applied"] >= 1.0 - 1e-9:
                        lsim["shove_done"] = rel(t)
                    # sideways in the field frame of the robot at push start
                    th0 = plant.theta
                    pdx, pdy = -math.sin(th0) * sh["dy"] * frac, math.cos(th0) * sh["dy"] * frac
                    plant.x += pdx
                    plant.y += pdy
                    plant.theta = wrap(plant.theta + sh["dtheta"] * frac)
                    push = (pdx, pdy, sh["dtheta"] * frac)
            # ... plus the fraction of the push they registered; the gyro sees all rotation.
            pf, pl = c0 * push[0] + s0 * push[1], -s0 * push[0] + c0 * push[1]
            seen = sh["wheels_see"] if sh else 0.0
            fwd, left = fwd + seen * pf, left + seen * pl
            o = lsim["odom"]
            co, so = math.cos(o[2]), math.sin(o[2])
            lsim["odom"] = [o[0] + co * fwd - so * left, o[1] + so * fwd + co * left,
                            wrap(o[2] + ddth + push[2])]

        # simulated intake, scorer and other robots' intakes
        state = routine.status.state if routine else None
        if routine is not None and state in (ACQUIRE, CONFIRM_POSSESSION, SEARCH) and not holding["has"]:
            for name, (fx, fy) in list(fuel.items()):
                if math.hypot(fx - plant.x, fy - plant.y) < PICKUP_M:
                    holding["has"] = True
                    del fuel[name]
                    pickups.append({"t": rel(t), "piece": name})
                    events.append({"t": rel(t), "kind": "pickup", "label": f"SIMULATED intake: picked up {name}",
                                   "source": "simulation"})
                    break
        for a in sc.actors:
            if a.collects_fuel:
                ax, ay = a.pos(rel(t))
                for name, (fx, fy) in list(fuel.items()):
                    if math.hypot(fx - ax, fy - ay) < 0.30:
                        del fuel[name]
                        events.append({"t": rel(t), "kind": "other_pickup",
                                       "label": f"{a.name} (ground truth) collected {name}", "source": "evaluation"})
        if holding["release_at"] is not None and t >= holding["release_at"]:
            holding["has"], holding["release_at"] = False, None
            scores.append({"t": rel(t), "pose": [plant.x, plant.y, plant.theta]})
            events.append({"t": rel(t), "kind": "score", "label": f"SIMULATED score #{len(scores)}", "source": "simulation"})

        fol = navd.get("follower") or {}
        path = fol.get("path")
        sel_c = next((c for c in (navd.get("candidates") or []) if c.get("selected")), None)
        cross = navd.get("crossing") or {}
        cont = next((o for o in (cross.get("options") or []) if o.get("name") == "continue"), None)
        kept = [c.get("rejected") for c in (navd.get("candidates") or [])
                if str(c.get("rejected") or "").startswith("hysteresis")]
        row: Dict[str, Any] = {
            "t": round(rel(t), 3), "cycle": snap["cycle"],
            "rover": [round(plant.x, 4), round(plant.y, 4), round(plant.theta, 4),
                      round(math.hypot(plant.vx, plant.vy), 4), round(plant.omega, 4),
                      round(plant.vx * math.cos(plant.theta) + plant.vy * math.sin(plant.theta), 4)],
            "pub": [published.get("left_x", 0.0), published.get("left_y", 0.0), published.get("right_x", 0.0),
                    published.get("heartbeat"), bool(published.get("enabled"))],
            "req": [round(v, 4) if isinstance(v, (int, float)) else v for v in
                    ((snap["command"].get("requested") or {}).get(k2) for k2 in ("vx", "vy", "omega"))],
            "applied": [out.left_x, out.left_y, out.right_x, out.applied_heartbeat, out.gate],
            "ack": (snap["command"].get("ack") or {}).get("status"),
            "ack_hb": (snap["command"].get("ack") or {}).get("echoed_heartbeat"),
            "stop": mot.get("stop_reason") or "", "hard": bool(mot.get("hard_stop")),
            "inhibit": bool(mot.get("translation_inhibited")),
            "reason": (mot.get("reason") or "")[:160],
            "sel": navd.get("selected"),
            "sel_xy": [round(sel_c["x"], 3), round(sel_c["y"], 3)] if sel_c and sel_c.get("x") is not None else None,
            "kept": kept[0] if kept else None,
            "cross_robot": (cont or {}).get("robot_id"),
            "obs_sig": obs_sig[0],
            "ack_match": (snap["command"].get("ack") or {}).get("matches_published"),
            "plan": (navd.get("plan") or {}).get("plan_id"),
            "replan": navd.get("replan_reason") or "", "phase": fol.get("phase"),
            "cross": (navd.get("crossing") or {}).get("chosen"),
            "cross_why": (navd.get("crossing") or {}).get("why"),
            "cap": (navd.get("crossing") or {}).get("speed_cap_mps"),
            "terrain": (navd.get("terrain") or {}).get("cap_mps") if navd.get("terrain") else None,
            "pose_valid": bool(snap["pose"].get("valid")),
            "routine": state, "holding": holding["has"], "fuel_left": len(fuel), "scores": len(scores),
            "actors": {n: [round(v, 4) for v in s4] for n, s4 in actor_truth(t).items()},
            "view": dict(vis_log),
            "tracks": [[tr["id"], round(tr["x"], 3), round(tr["y"], 3), round(tr["vx"], 3), round(tr["vy"], 3),
                        bool(tr["velocity_valid"]), round(t - (tr.get("last_seen") or t), 3), tr["freshness"],
                        bool(tr.get("confirmed", True))]
                       for tr in snap["tracks"] if tr["kind"] == "robot"],
            "fuel_tracks": sum(1 for tr in snap["tracks"] if tr["kind"] != "robot"),
            "plan_ms": (round(wall_plan[-1], 3) if wall_plan else None) if deterministic_planning else navd.get("planning_ms"),
            "deadline_missed": (bool(wall_plan) and wall_plan[-1] > deadline_ms) if deterministic_planning
            else bool(navd.get("deadline_missed")),
            "cands": [[c.get("key"), round(c.get("desirability") or 0.0, 3), c.get("rejected") or "",
                       bool(c.get("selected"))] for c in (navd.get("candidates") or [])][:8],
        }
        if loc:
            pr = snap["pose"]
            rc = pr.get("recovery") or {}
            row["loc"] = {
                "est": [pr.get("x"), pr.get("y"), pr.get("theta")],
                "odom_only": rc.get("odometry_only"),
                "state": rc.get("state"), "reason": (rc.get("reason") or "")[:140],
                "epoch": pr.get("pose_epoch", 0), "resets": rc.get("resets", 0),
                "false_alarms": rc.get("false_alarms", 0), "invalid": pr.get("invalid_reason") or "",
                "dups": rc.get("duplicate_frames", 0),
            }
        if sub_clear is not None:
            row["sub_clear"] = list(sub_clear)
        if navd.get("unseen_guard"):
            row["guard"] = navd["unseen_guard"]
        if navd.get("hold_guard"):
            row["hold_guard"] = navd["hold_guard"]
        if path != prev_path:
            row["path"] = path
            prev_path = path
        timeline.append(row)

        finished = False
        if routine is not None:
            finished = len(scores) >= max_scores or routine.status.state == "FAILED" \
                or (routine.finished and not fuel)
            if routine.finished and routine.status.state == DONE and not finished:
                routine = Routine(RoutineConfig(), app.navigator, app.geometry, possession, actuate, simulated=True)
        else:
            finished = mot.get("stop_reason") == "arrived"
        if finished and done_at is None:
            done_at = rel(t)
        if done_at is not None and rel(t) > done_at + 1.0:
            break
        t += DT
    app.stop()
    stats = app.navigator.stats()
    raw = {
        "case": sc.case, "family": sc.family, "seed": seed, "impl": impl_label,
        "crossing_mode": cfg.navigation.crossing_mode, "impl_root": app.header["scenario"]["impl_root"],
        "dt": DT, "substeps": substeps, "overrides": overrides or {}, "deterministic_planning": deterministic_planning, "duration_s": sc.duration_s, "done_at": done_at,
        "outcome": ("done" if done_at is not None else "timeout"),
        "routine_failed": bool(routine is not None and routine.status.state == "FAILED"),
        "pickups": pickups, "scores": scores, "events": events,
        "own_radius_m": cfg.navigation.own_robot_radius_m,
        "nav": {k2: getattr(cfg.navigation, k2) for k2 in (
            "max_speed_mps", "max_accel_mps2", "max_decel_mps2", "max_omega_radps", "crossing_margin_m",
            "safety_margin_m", "diff_turn_in_place_rad", "drive_profile", "planning_deadline_s")},
        "hfov_rad": hfov, "cam_range_m": CAM_RANGE_M,
        "loc": ({"shove": loc.get("shove"), "shove_t0": lsim["shove_t0"], "shove_done": lsim["shove_done"],
                 "first_usable": lsim["first_usable"], "frames": lsim["frames"],
                 "usable_frames": lsim["usable_frames"], "believed": loc.get("believed"),
                 "tag_rejections": dict(getattr(app.estimator, "tag_rejections", {})),
                 "aggregate_rejections": dict(app.apriltags.rejections),
                 "recovery": (app.estimator.recovery.as_dict() if hasattr(app.estimator, "recovery") else {}),
                 "resets": list(app.pose_resets) if hasattr(app, "pose_resets") else [],
                 "goal": list(sc.task.get("pose") or []),
                 "expect_reset": sc.expect.get("expect_reset")} if loc else None),
        "actors": {a.name: {"radius_m": a.radius_m, "role": a.role, "a_max": a.a_max} for a in sc.actors},
        "field": sc.field, "task": sc.task, "start": list(sc.start),
        "planning": ({k2: stats.get(k2) for k2 in ("planning_cycles", "cycle_plan_ms_p50", "cycle_plan_ms_p95",
                                                   "cycle_plan_ms_max", "deadline_misses", "crossing_switches")}
                     if not deterministic_planning else _wall_stats(wall_plan, deadline_ms, stats)),
        "wall_s": round(time.perf_counter() - wall0, 2),
        "timeline": timeline,
    }
    with open(os.path.join(out_dir, "raw.json"), "w", encoding="utf-8") as fh:
        json.dump(raw, fh, separators=(",", ":"), default=str)
    return raw


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--impl-root", default=None)
    ap.add_argument("--impl-label", default="current")
    ap.add_argument("--crossing-mode", default=None)
    ap.add_argument("--substeps", type=int, default=1, help="physics sub-steps per control cycle")
    ap.add_argument("--wallclock-planning", action="store_true",
                    help="let the planner's wall-clock deadline cut searches (load-dependent; default off)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                    help="config override, e.g. navigation.unseen_guard_policy='\"stop_look\"'")
    a = ap.parse_args()
    ov = {}
    for kv in a.set:
        k, _, v = kv.partition("=")
        try:
            ov[k] = json.loads(v)
        except ValueError:
            ov[k] = v
    raw = run(a.case, a.seed, a.out, a.impl_root, a.impl_label, a.crossing_mode, a.substeps, ov,
              deterministic_planning=not a.wallclock_planning)
    print(json.dumps({"case": raw["case"], "outcome": raw["outcome"], "done_at": raw["done_at"],
                      "wall_s": raw["wall_s"], "cycles": len(raw["timeline"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
