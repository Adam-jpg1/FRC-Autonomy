#!/usr/bin/env python3
"""Offline robot tracking and prediction benchmark (simulation only).

Scripted robots move on the field.  The simulated colour camera(s) turn the
ground truth into detection boxes (noise, misses, occlusion, latency).  The
REAL ranging, footprint, field projection and world-model code turn those
boxes into tracks.  Ground truth is used only to score the result.

    python scripts/sim/tracking_bench.py                       # default table
    python scripts/sim/tracking_bench.py --seeds 1 2 3 4 5 --json out.json
    python scripts/sim/tracking_bench.py --layouts front rear:120

What this measures: the tracker's behaviour for the synthetic detector's error
model.  It does NOT measure the real camera, the real detector or localisation
(our own pose is taken as exact here so tracker error is isolated).

Prediction coverage uses the predictor's uncertainty radius plus the
nonnegative footprint radius surplus. Legacy uses crossing uncertainty growth.
The historical cv_* output keys mean ordinary (including curved) motion.
Abrupt forecasts overlap the affected actor's scripted acceleration interval.
Only matched tracks at most 250 ms old contribute to forecast errors.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from frc_perception.app import PerceptionApp, visible_field_fields  # noqa: E402
from frc_perception.config import mirrored_rear_camera, load_config  # noqa: E402
from frc_perception.geometry import robot_to_field  # noqa: E402
from frc_perception.nt_io import SimulatedNT  # noqa: E402
from frc_perception.prediction import predict  # noqa: E402
from frc_perception.sim_camera import SimTruth, detections_for  # noqa: E402
from frc_perception.types import FieldObservation  # noqa: E402

HORIZONS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
MODELS = ("legacy", "cv", "ctrv")
DT = 1.0 / 30.0
MATCH_M = 1.2  # a track within this of a true centre is "that robot"
Pose = Tuple[float, float, float]
Motion = Callable[[float], Pose]


# --------------------------------------------------------------- motion scripts

def straight(x0, y0, heading, speed) -> Motion:
    c, s = math.cos(heading), math.sin(heading)
    return lambda t: (x0 + c * speed * t, y0 + s * speed * t, heading)


def parked(x, y, h) -> Motion:
    return lambda t: (x, y, h)


def profile(x0, y0, heading, segments) -> Motion:
    """Piecewise-constant acceleration along one line: [(duration, accel)], v0 first."""
    v0, rest = segments[0], segments[1:]
    c, s = math.cos(heading), math.sin(heading)

    def at(t):
        d, v, left = 0.0, v0, t
        for dur, acc in rest:
            step = min(left, dur)
            d += v * step + 0.5 * acc * step * step
            v += acc * step
            left -= step
            if left <= 0:
                break
        if left > 0:
            d += v * left
        return (x0 + c * d, y0 + s * d, heading)
    return at


def arc(cx, cy, radius, speed, phase0) -> Motion:
    w = speed / radius
    return lambda t: (cx + radius * math.cos(phase0 + w * t), cy + radius * math.sin(phase0 + w * t),
                      phase0 + w * t + math.pi / 2)


def ours_fixed(x, y, h) -> Motion:
    return lambda t: (x, y, h)


def ours_spin(x, y, h0, rate) -> Motion:
    return lambda t: (x, y, h0 + rate * t)


def _abrupt(maneuvers, actor, start, horizon):
    return any(i == actor and start < end and start + horizon > onset
               for i, onset, end in maneuvers)


# Scenario values end with (actor index, onset, end) acceleration intervals.
def scenarios():
    return {
        # Clear, predictable motion in front of a front camera.
        "cross_cv": (ours_fixed(4.0, 4.0, 0.0), [(straight(7.0, 1.5, math.pi / 2, 1.5), True)], 4.0, ()),
        "approach_cv": (ours_fixed(4.0, 4.0, 0.0), [(straight(9.5, 4.3, math.pi, 1.2), True)], 4.0, ()),
        "arc": (ours_fixed(4.0, 4.0, 0.0), [(arc(7.5, 4.0, 1.5, 1.5, -math.pi / 2), False)], 5.0, ()),
        # Abrupt: reversal and hard braking (4.5 m/s^2 class decelerations).
        "reverse": (ours_fixed(4.0, 4.0, 0.0),
                    [(profile(7.0, 2.0, math.pi / 2, [2.0, (1.5, 0.0), (0.9, -4.44), (2.0, 0.0)]), True)],
                    4.0, ((0, 1.5, 2.4),)),
        "brake": (ours_fixed(4.0, 4.0, 0.0),
                  [(profile(7.0, 1.6, math.pi / 2, [2.5, (1.2, 0.0), (0.6, -4.17), (3.0, 0.0)]), True)],
                  4.0, ((0, 1.2, 1.8),)),
        # Stationary robot while we rotate (stability / projection timing).
        "parked_turn": (ours_spin(4.0, 4.0, -0.4, 0.8), [(parked(6.5, 4.0, 0.3), True)], 1.0, ()),
        # The Phase 1 parked-blocker start: 0.44 m edge gap, we turn away.
        "close_parked_turn": (ours_spin(6.0, 3.8, 0.0, 1.0), [(parked(7.3, 3.8, 0.0), True)], 2.5, ()),
        # A robot driving past our side: front -> blind -> rear camera.
        "handoff": (ours_fixed(6.0, 4.0, 0.0), [(straight(9.0, 5.6, math.pi, 1.5), False)], 6.0, ()),
        # Two robots cross close together (identity / merge).
        "close_pair": (ours_fixed(3.5, 4.0, 0.0),
                       [(straight(7.0, 1.6, math.pi / 2, 1.4), True),
                        (straight(7.9, 6.4, -math.pi / 2, 1.4), False)], 4.0, ()),
        # One robot passes behind a parked one (temporary occlusion).
        "occlusion": (ours_fixed(4.0, 4.0, 0.0),
                      [(parked(6.0, 4.0, 0.0), True), (straight(8.0, 2.0, math.pi / 2, 1.3), False)],
                      3.5, ()),
        # Five surrounding robots, mixed motion.
        "five": (ours_spin(8.2, 4.0, 0.0, 0.5),
                 [(straight(11.0, 1.5, math.pi / 2, 1.2), True), (parked(10.0, 5.5, 0.4), True),
                  (arc(8.2, 4.0, 2.6, 1.3, 0.0), False), (straight(5.0, 6.5, -0.2, 1.0), False),
                  (profile(6.0, 2.0, 0.3, [1.5, (1.0, 0.0), (0.7, -4.3), (3.0, 0.0)]), True)],
                 6.0, ((4, 1.0, 1.7),)),
    }


# --------------------------------------------------------------------- config

OVERRIDES: List[str] = []


def _apply_overrides(cfg) -> None:
    for item in OVERRIDES:
        key, _, raw = item.partition("=")
        *path, leaf = key.split(".")
        obj = cfg
        for part in path:
            obj = getattr(obj, part)
        old = getattr(obj, leaf)
        setattr(obj, leaf, type(old)(raw) if old is not None else float(raw))


def make_config(center: str, layout: str):
    cfg = load_config("frc_7447")
    _apply_overrides(cfg)
    cfg.ranging.robot_center_model = center
    sc = cfg.sim_camera
    if center in ("footprint", "box_fit"):
        cfg.ranging.other_robot_half_side_m = sc.robot_bumper_size_m / 2
        cfg.ranging.robot_bumper_top_m = sc.bumper_top_m
        for key in ("robot", "bumper_blue", "bumper_red"):
            cfg.ranging.class_contact_height_m[key] = sc.bumper_bottom_m
    front = next(c for c in cfg.cameras if c.enabled and c.use_for_objects)
    cams = []
    name, _, fov = layout.partition(":")
    fov_deg = float(fov) if fov else front.horizontal_fov_deg
    front = replace(front, backend="sim", horizontal_fov_deg=fov_deg)
    cams.append(front)
    if name == "rear":
        # Mirror of the front mount (placeholder geometry, like the front one).
        cams.append(mirrored_rear_camera(front))
    cfg.cameras = cams
    return cfg


# ----------------------------------------------------------------------- run

def run(name: str, center: str, layout: str, seed: int) -> dict:
    ours, others, duration, maneuvers = scenarios()[name]
    cfg = make_config(center, layout)
    app = PerceptionApp(cfg, nt=SimulatedNT())
    world = app.world
    sc = cfg.sim_camera
    rng = np.random.default_rng(seed)
    class_names = list(cfg.detector.class_names)
    cams = cfg.cameras
    n_steps = int(duration / DT)
    pending: List[Tuple[float, List[FieldObservation]]] = []
    centre_err, vel_err, vel_err_cv = [], [], []
    pred: Dict[Tuple[str, float], List[Tuple[float, bool, bool]]] = {(m, h): [] for m in MODELS for h in HORIZONS}
    ids: Dict[int, set] = {i: set() for i in range(len(others))}
    dup_cycles = 0
    false_cycles = 0
    cycles = 0
    first_seen: Dict[int, float] = {}
    correction: Dict[float, Optional[float]] = {m: None for _, m, _ in maneuvers}
    frame = 0
    sigma_rate = cfg.navigation.crossing_uncertainty_mps
    sigma_cap = cfg.navigation.crossing_max_uncertainty_m
    true_radius = sc.robot_bumper_size_m / 2 * math.sqrt(2)

    def truth_at(t):
        return [m(t) for m, _ in others]

    for k in range(n_steps):
        t = k * DT
        pose = ours(t)
        robots = tuple((x, y, h, red) for (x, y, h), (_, red) in zip(truth_at(t), others))
        truth = SimTruth(pose=pose, fuel=(), robots=robots, time=t)
        frame += 1
        batch: List[FieldObservation] = []
        for cam in cams:
            dets = detections_for(truth, cam, sc, class_names, rng, frame, t)
            for obs in app._range_detections(dets, cam):
                px, py = robot_to_field(obs.x_robot_m, obs.y_robot_m, *pose)

                class _P:  # exact own pose at exposure (localisation isolated)
                    x, y, theta = pose
                batch.append(FieldObservation(
                    camera_id=obs.camera_id, timestamp=t, class_name=obs.class_name, role=obs.role,
                    confidence=obs.confidence, x_field_m=px, y_field_m=py, range_m=obs.range_m,
                    quality=obs.quality, frame_sequence=frame, alliance_hint=obs.alliance_hint,
                    projected_with_pose=pose, **visible_field_fields(obs, _P)))
        latency = max(0.0, rng.normal(sc.latency_mean_s, sc.latency_jitter_s))
        pending.append((t + latency, batch))
        ready = [b for when, b in pending if when <= t]
        pending = [(w, b) for w, b in pending if w > t]
        world.update([o for b in ready for o in b], t)

        # ------------------------------------------------------------ scoring
        tracks = [tr for tr in world.robots(t) if t - tr.last_seen <= 0.25]
        truths = truth_at(t)
        cycles += 1
        matched_tracks = set()
        # Each track belongs to its nearest true robot (within MATCH_M); a true
        # robot owning two or more tracks is a duplicate.
        owner: Dict[int, List] = {i: [] for i in range(len(truths))}
        for tr in tracks:
            d, i = min(((math.hypot(tr.x - x, tr.y - y), i) for i, (x, y, _h) in enumerate(truths)),
                       default=(math.inf, -1))
            if d <= MATCH_M:
                owner[i].append(tr)
        for i, (tx, ty, _h) in enumerate(truths):
            near = owner[i]
            if len(near) > 1:
                dup_cycles += 1
            if not near:
                continue
            tr = min(near, key=lambda r: math.hypot(r.x - tx, r.y - ty))
            matched_tracks.add(tr.track_id)
            ids[i].add(tr.track_id)
            first_seen.setdefault(i, t)
            stale = t - tr.last_seen
            # Track position refers to last_seen; compare with truth then.
            sx, sy, _ = others[i][0](tr.last_seen)
            centre_err.append(math.hypot(tr.x - sx, tr.y - sy))
            if tr.velocity_valid:
                d = 1e-3
                ax, ay, _ = others[i][0](tr.last_seen + d)
                tvx, tvy = (ax - sx) / d, (ay - sy) / d
                ev = math.hypot(tr.vx - tvx, tr.vy - tvy)
                vel_err.append(ev)
                in_maneuver = _abrupt(maneuvers, i, tr.last_seen, d)
                if not in_maneuver:
                    vel_err_cv.append(ev)
                for actor, m, _ in maneuvers:
                    if i == actor and tr.last_seen > m + 0.05 and correction[m] is None and ev < 0.5:
                        correction[m] = t - m
            for h in HORIZONS:
                if t + h > duration:
                    continue
                gx, gy, _ = others[i][0](t + h)
                lead = stale + h
                abrupt = _abrupt(maneuvers, i, t, h)
                size_gap = max(0.0, (tr.radius_m or true_radius) - true_radius)
                for model in MODELS:
                    if model == "legacy":
                        vx, vy = (tr.vx, tr.vy) if tr.velocity_valid else (0.0, 0.0)
                        fx, fy = tr.x + vx * lead, tr.y + vy * lead
                        radius = min(sigma_cap, sigma_rate * lead)
                    else:
                        p = predict(tr, t + h, replace(cfg.prediction, model=model))
                        fx, fy, radius = p.x, p.y, p.radius_m
                    err = math.hypot(fx - gx, fy - gy)
                    pred[(model, h)].append((err, err <= radius + size_gap + 1e-9, abrupt))
        false_cycles += sum(1 for tr in tracks if tr.track_id not in matched_tracks and
                            all(math.hypot(tr.x - x, tr.y - y) > MATCH_M for x, y, _ in truths))

    def q(v, p):
        if not v:
            return None
        s = sorted(v)
        return round(s[min(len(s) - 1, int(p * (len(s) - 1) + 0.5))], 3)

    out = {
        "scenario": name, "center": center, "layout": layout, "seed": seed, "cycles": cycles,
        "centre_p50": q(centre_err, .5), "centre_p95": q(centre_err, .95), "centre_n": len(centre_err),
        "vel_p50": q(vel_err, .5), "vel_cv_p50": q(vel_err_cv, .5), "vel_n": len(vel_err),
        "ids_per_robot": {str(i): len(v) for i, v in ids.items()},
        "duplicate_cycles": dup_cycles, "false_track_cycles": false_cycles,
        "correction_s": {str(m): (round(v, 3) if v is not None else None) for m, v in correction.items()},
        "first_seen_s": {str(i): round(v, 3) for i, v in first_seen.items()},
        "prediction": {},
    }
    for (model, h), rows in pred.items():
        cv = [e for e, _, a in rows if not a]
        ab = [e for e, _, a in rows if a]
        out["prediction"].setdefault(model, {})[str(h)] = {
            "n": len(rows), "ordinary_n": len(cv), "abrupt_n": len(ab),
            "cv_p50": q(cv, .5), "cv_p95": q(cv, .95), "abrupt_p50": q(ab, .5),
            "abrupt_p95": q(ab, .95),
            "covered": round(sum(c for _, c, _ in rows) / len(rows), 3) if rows else None,
        }
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenarios", nargs="+", default=list(scenarios()))
    p.add_argument("--centers", nargs="+", default=["near_face", "footprint"],
                   help="near_face, footprint, box_fit")
    p.add_argument("--layouts", nargs="+", default=["front"],
                   help="front, rear, front:120, rear:150 (camera set : HFOV deg)")
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--json")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.FIELD=VALUE",
                   help="config override, e.g. world_model.velocity_hold_s=0")
    a = p.parse_args(argv)
    OVERRIDES[:] = a.set
    rows = [run(s, c, l, seed) for s in a.scenarios for c in a.centers for l in a.layouts for seed in a.seeds]
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    print(summary(rows))
    return 0


def _med(values):
    v = [x for x in values if x is not None]
    return round(statistics.median(v), 3) if v else None


def summary(rows: List[dict]) -> str:
    keys = sorted({(r["scenario"], r["center"], r["layout"]) for r in rows})
    lines = ["| scenario | centre model | cameras | centre p50 | centre p95 | vel p50 (cv) | "
             "ids/robot | dup cycles |", "|---|---|---|---|---|---|---|---|"]
    for k in keys:
        g = [r for r in rows if (r["scenario"], r["center"], r["layout"]) == k]
        ids = max(max(r["ids_per_robot"].values(), default=0) for r in g)
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            *k, _med([r["centre_p50"] for r in g]), _med([r["centre_p95"] for r in g]),
            _med([r["vel_cv_p50"] for r in g]), ids, sum(r["duplicate_cycles"] for r in g)))
    lines += ["", prediction_table(rows)]
    return "\n".join(lines)


def prediction_table(rows: List[dict], horizons=tuple(map(str, HORIZONS))) -> str:
    """Pooled over scenarios: median of per-run medians, and coverage."""
    out = ["| centre model | cameras | predictor | " + " | ".join(
        f"{h} s p50 ordinary / abrupt / covered" for h in horizons) + " |",
        "|---|---|---|" + "---|" * len(horizons)]
    for center, layout in sorted({(r["center"], r["layout"]) for r in rows}):
        g = [r for r in rows if r["center"] == center and r["layout"] == layout]
        for model in MODELS:
            cells = []
            for h in horizons:
                p = [r["prediction"][model][h] for r in g]
                cells.append("{} / {} / {}".format(_med([x["cv_p50"] for x in p]),
                                                   _med([x["abrupt_p50"] for x in p]),
                                                   _med([x["covered"] for x in p])))
            out.append(f"| {center} | {layout} | {model} | " + " | ".join(cells) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    raise SystemExit(main())
