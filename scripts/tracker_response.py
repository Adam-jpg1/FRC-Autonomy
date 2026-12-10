#!/usr/bin/env python3
"""How fast does the robot tracker follow another robot that brakes or reverses?

Runs the REAL ``WorldModel`` on synthetic field observations (no camera, no
detector) with both velocity estimators and prints before/after numbers:

    python scripts/tracker_response.py              # table, 200 noisy trials
    python scripts/tracker_response.py --trials 50  # quicker
    python scripts/tracker_response.py --json out.json

Every number here is from SIMULATED observations with Gaussian position
noise of a chosen size.  It says how the estimator behaves for that noise;
it says nothing about how noisy the real camera is.  Measure that first
(``WorldModelConfig.measurement_noise_robot_m``) and rerun with
``--noise <measured>``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frc_perception.config import CLASS_BUMPER_RED, WorldModelConfig  # noqa: E402
from frc_perception.types import FieldObservation, ObjectRole  # noqa: E402
from frc_perception.world_model import WorldModel  # noqa: E402

RATE_HZ = 20.0
DT = 1.0 / RATE_HZ
EVENT_T = 1.5  # maneuver starts here (s)
END_T = 3.0


def profile_reversal(v0: float, v1: float, decel: Optional[float]):
    """1-D velocity profile: v0 until EVENT_T, then to v1 at ``decel`` (None = instant)."""

    def v(t: float) -> float:
        if t < EVENT_T:
            return v0
        if decel is None:
            return v1
        dv = decel * (t - EVENT_T)
        return max(v1, v0 - dv) if v1 < v0 else min(v1, v0 + dv)

    return v


def integrate(vfun: Callable[[float], float], t: float, x0: float = 2.0, step: float = 0.001) -> float:
    x, s = x0, 0.0
    while s < t - 1e-12:
        h = min(step, t - s)
        x += 0.5 * (vfun(s) + vfun(s + h)) * h
        s += h
    return x


@dataclass
class Trace:
    t: List[float]
    true_v: List[float]
    est_v: List[float]
    valid: List[bool]
    maneuver: List[bool]


def run_1d(vfun, cfg: WorldModelConfig, noise: float, rng: random.Random) -> Trace:
    model = WorldModel(cfg)
    out = Trace([], [], [], [], [])
    x = 2.0
    t = 0.0
    prev = 0.0
    while t <= END_T + 1e-9:
        x = integrate(vfun, t) if t == 0.0 else x + _seg(vfun, prev, t)
        ox = x + rng.gauss(0.0, noise) if noise else x
        oy = 4.0 + (rng.gauss(0.0, noise) if noise else 0.0)
        obs = FieldObservation("cam0", t, CLASS_BUMPER_RED, ObjectRole.OPPONENT, 0.85, ox, oy, 3.0)
        model.update([obs], t)
        track = model.all_tracks[0] if model.all_tracks else None
        out.t.append(t)
        out.true_v.append(vfun(t))
        out.est_v.append(track.vx if track and track.velocity_valid else math.nan)
        out.valid.append(bool(track and track.velocity_valid))
        out.maneuver.append(bool(track and track.maneuver))
        prev = t
        t = round(t + DT, 6)
    return out


def _seg(vfun, a: float, b: float, step: float = 0.001) -> float:
    x, s = 0.0, a
    while s < b - 1e-12:
        h = min(step, b - s)
        x += 0.5 * (vfun(s) + vfun(s + h)) * h
        s += h
    return x


def metrics(tr: Trace, v0: float, v_final: float) -> Dict[str, float]:
    """Delays measured from EVENT_T.

    * ``sign_delay_s``: first time the estimate no longer points the old way
      (for a brake: first time it is below half the old speed).
    * ``settle_delay_s``: first time it is within 0.5 m/s of the truth and
      stays within 0.5 m/s for the rest of the trial.
    * ``rms_err_1s``: RMS velocity error over the first second after EVENT_T.
    * ``at_200ms``: the estimate 0.20 s after EVENT_T.
    """
    sign_delay = math.nan
    settle = math.nan
    errs = []
    at200 = true200 = math.nan
    for i, t in enumerate(tr.t):
        if t < EVENT_T - 1e-9:
            continue
        e = tr.est_v[i]
        if abs(t - (EVENT_T + 0.2)) < 1e-6:
            at200 = e
            true200 = tr.true_v[i]
        if t <= EVENT_T + 1.0 + 1e-9 and not math.isnan(e):
            errs.append(e - tr.true_v[i])
        crossed = (e <= 0.0) if v_final < 0 else (e <= 0.5 * v0)
        if math.isnan(sign_delay) and crossed:
            sign_delay = t - EVENT_T
    for i, t in enumerate(tr.t):
        if t < EVENT_T - 1e-9:
            continue
        if all(abs(tr.est_v[j] - tr.true_v[j]) <= 0.5 for j in range(i, len(tr.t))):
            settle = t - EVENT_T
            break
    rms = math.sqrt(sum(e * e for e in errs) / len(errs)) if errs else math.nan
    return {"sign_delay_s": sign_delay, "settle_delay_s": settle, "rms_err_1s": rms, "at_200ms": at200, "true_at_200ms": true200}


def steady_stats(tr: Trace, v_true: float) -> Dict[str, float]:
    errs = [e - v_true for e, t in zip(tr.est_v, tr.t) if t >= 0.7 and not math.isnan(e)]
    false_man = sum(1 for m, t in zip(tr.maneuver, tr.t) if t >= 0.7 and m)
    return {"rms_err": math.sqrt(sum(e * e for e in errs) / len(errs)),
            "max_abs_err": max(abs(e) for e in errs),
            "maneuver_flags": false_man, "updates": len(errs)}


def crossing_trial(cfg: WorldModelConfig, noise: float, rng: random.Random, gap: float, kind: str):
    """Two robots, seen by ONE camera, passing ``gap`` apart centre to centre.

    Returns (id_swaps, most tracks at once).  A swap is the track nearest a
    true robot changing ID; more than two tracks means a duplicate.
    """
    model = WorldModel(cfg)
    owner: Dict[int, int] = {}
    swaps = 0
    max_tracks = 0
    t = 0.0
    while t <= 3.0 + 1e-9:
        if kind == "perpendicular":
            # A drives +x, B drives +y; closest approach (centre to centre)
            # is exactly ``gap`` at t = 1.5 s.
            a = (2.0 + 1.5 * t, 4.0)
            off = gap / math.sqrt(2.0)
            b = (4.25 + off, 4.0 + off + 1.5 * (t - 1.5))
        else:  # opposite directions in neighbouring lanes
            a = (2.0 + 1.5 * t, 4.0)
            b = (8.0 - 1.5 * t, 4.0 + gap)
        obs = []
        for (x, y) in (a, b):
            obs.append(FieldObservation("cam0", t, CLASS_BUMPER_RED, ObjectRole.OPPONENT,
                                        0.85, x + rng.gauss(0, noise), y + rng.gauss(0, noise), 3.0))
        model.update(obs, t)
        tracks = model.all_tracks
        max_tracks = max(max_tracks, len(tracks))
        for truth, (x, y) in enumerate((a, b)):
            near = min(tracks, key=lambda tr: math.hypot(tr.x - x, tr.y - y))
            if math.hypot(near.x - x, near.y - y) > 0.6:
                continue
            prev = owner.get(truth)
            if prev is not None and prev != near.track_id:
                swaps += 1
            owner[truth] = near.track_id
        t = round(t + DT, 6)
    return swaps, max_tracks


def summarize(values: Sequence[float]) -> Dict[str, float]:
    vals = sorted(v for v in values if not math.isnan(v))
    if not vals:
        return {"median": math.nan, "p90": math.nan, "n": 0}
    return {"median": statistics.median(vals), "p90": vals[min(len(vals) - 1, int(0.9 * len(vals)))],
            "n": len(vals), "never": len(values) - len(vals)}


def evaluate(trials: int, noise: float, seed: int = 7, config_noise: Optional[float] = None) -> Dict[str, object]:
    assumed = config_noise if config_noise is not None else max(noise, 0.02)
    base = WorldModelConfig(min_hits_to_confirm=1, measurement_noise_robot_m=assumed)
    # "before" is the previous configuration in full: fixed-window velocity
    # AND the old same-camera robot merge radius (= the cross-camera 0.90 m).
    estimators = {"before (fixed window)": replace(base, velocity_estimator="window",
                                                   merge_distance_robot_same_camera_m=None),
                  "after (adaptive)": replace(base, velocity_estimator="adaptive")}
    maneuvers = {
        "reversal +2 -> -2, instant": (2.0, -2.0, None),
        "reversal +2 -> -2 at 8 m/s^2": (2.0, -2.0, 8.0),
        "brake 2 -> 0 at 6 m/s^2": (2.0, 0.0, 6.0),
        "brake 2 -> 0 at 3 m/s^2": (2.0, 0.0, 3.0),
    }
    result: Dict[str, object] = {"noise_m": noise, "assumed_noise_m": assumed, "trials": trials,
                                 "rate_hz": RATE_HZ}
    for name, cfg in estimators.items():
        rows = {}
        for mname, (v0, v1, decel) in maneuvers.items():
            vfun = profile_reversal(v0, v1, decel)
            clean = metrics(run_1d(vfun, cfg, 0.0, random.Random(seed)), v0, v1)
            noisy = [metrics(run_1d(vfun, cfg, noise, random.Random(seed + k)), v0, v1) for k in range(trials)]
            rows[mname] = {"clean": clean,
                           "noisy": {key: summarize([m[key] for m in noisy]) for key in noisy[0]}}
        steady = {}
        for label, v in (("stationary", 0.0), ("steady 2.0 m/s", 2.0)):
            runs = [steady_stats(run_1d(lambda t, v=v: v, cfg, noise, random.Random(seed + k)), v)
                    for k in range(trials)]
            steady[label] = {"rms_err_median": statistics.median(r["rms_err"] for r in runs),
                             "max_abs_err_p90": sorted(r["max_abs_err"] for r in runs)[int(0.9 * len(runs))],
                             "maneuver_flag_rate": sum(r["maneuver_flags"] for r in runs)
                             / max(1, sum(r["updates"] for r in runs))}
        crossing = {}
        for kind, gap in (("perpendicular", 0.9), ("perpendicular", 0.8),
                          ("opposite lanes", 0.9), ("opposite lanes", 0.8)):
            outs = [crossing_trial(cfg, noise, random.Random(seed + k), gap, kind) for k in range(trials)]
            crossing[f"{kind}, {gap} m apart"] = {
                "trials_with_id_swap": sum(1 for s, _ in outs if s), "trials": len(outs),
                "max_tracks": max(m for _, m in outs)}
        result[name] = {"maneuvers": rows, "steady": steady, "crossing": crossing}
    return result


def _f(v: float, unit: str = "") -> str:
    return "never" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:+.2f}{unit}" if unit == "v" else f"{v:.2f}{unit}"


def print_table(res: Dict[str, object]) -> None:
    names = [k for k in res if k.startswith(("before", "after"))]
    print(f"SIMULATED observations, {res['rate_hz']:.0f} Hz, noise sigma {res['noise_m']} m per axis "
          f"(tracker configured for {res['assumed_noise_m']} m), "
          f"{res['trials']} noisy trials (median / p90).  Camera noise is UNVERIFIED.")
    print()
    print("| maneuver | estimator | clean: estimate at +0.20 s (truth) | clean: direction change | clean: settled (±0.5 m/s) "
          "| noisy: direction change | noisy: settled | noisy: RMS error, 1 s |")
    print("|---|---|---|---|---|---|---|---|")
    for m in res[names[0]]["maneuvers"]:
        for n in names:
            r = res[n]["maneuvers"][m]
            c, z = r["clean"], r["noisy"]
            print(f"| {m} | {n} | {c['at_200ms']:+.2f} ({c['true_at_200ms']:+.2f}) m/s | {_f(c['sign_delay_s'], ' s')} | "
                  f"{_f(c['settle_delay_s'], ' s')} | {_f(z['sign_delay_s']['median'])} / {_f(z['sign_delay_s']['p90'], ' s')} | "
                  f"{_f(z['settle_delay_s']['median'])} / {_f(z['settle_delay_s']['p90'], ' s')} | "
                  f"{_f(z['rms_err_1s']['median'])} / {_f(z['rms_err_1s']['p90'], ' m/s')} |")
    print()
    print("| steady case | estimator | RMS velocity error (median) | worst error (p90 of trials) | false maneuver flags |")
    print("|---|---|---|---|---|")
    for case in res[names[0]]["steady"]:
        for n in names:
            s = res[n]["steady"][case]
            print(f"| {case} | {n} | {s['rms_err_median']:.3f} m/s | {s['max_abs_err_p90']:.3f} m/s | "
                  f"{100 * s['maneuver_flag_rate']:.2f} % of updates |")
    print()
    print("| two robots | estimator | trials with an ID swap | most tracks at once |")
    print("|---|---|---|---|")
    for case in res[names[0]]["crossing"]:
        for n in names:
            c = res[n]["crossing"][case]
            print(f"| {case} | {n} | {c['trials_with_id_swap']} / {c['trials']} | {c['max_tracks']} |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--noise", type=float, default=0.05, help="simulated per-axis position noise, m")
    ap.add_argument("--config-noise", type=float, default=None,
                    help="noise the TRACKER assumes (default: the simulated noise) -- test a mis-set value")
    ap.add_argument("--json", help="also write the full result here")
    args = ap.parse_args(argv)
    res = evaluate(args.trials, args.noise, config_noise=args.config_noise)
    print_table(res)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
