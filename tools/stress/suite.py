"""FRC autonomy stress-test suite: generate everything and open the gallery.

    python -m tools.stress.suite                      # gallery + regression/held-out seeds, then open
    python -m tools.stress.suite --full               # ... plus behaviour/geometry sweeps
    python -m tools.stress.suite --case 'three_futures:reverses' --seed 1 --open   # rerun one exact case
    python -m tools.stress.suite --record-baseline    # write benchmarks/stress_baseline_a5251f2.json

Implementations compared (identical actor scripts, identical counter-based
noise; each rover only sees what is visible from its OWN pose):

* ``current``        -- this checkout
* ``timed@a5251f2``  -- the reviewed commit a5251f2 (timed crossing), from a git worktree
* ``swept@a5251f2``  -- a5251f2 with ``crossing_mode = "swept"`` (the older behaviour)

Everything is SIMULATION with synthetic maps and synthetic detections.
Nothing here measures camera accuracy or Jetson timing, and a requested or
published command is not evidence that a rover moved.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import webbrowser
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from tools.stress import scenarios as SC  # noqa: E402
from tools.stress.evaluate import evaluate  # noqa: E402

BASELINE_SHA = "a5251f2"
BASELINE_ROOT = os.environ.get("STRESS_BASELINE_ROOT",
                               os.path.join(os.path.dirname(ROOT), f"frc-baseline-{BASELINE_SHA}"))
#: B: the commit this round of work started from (compared on the same seeds).
PREV_SHA = "0993e0c"
PREV_ROOT = os.environ.get("STRESS_PREV_ROOT", os.path.join(os.path.dirname(ROOT), f"frc-{PREV_SHA}"))
#: The previous round's B, kept for its isolation proof (not run by default).
ISO_SHA = "5d1924c"
ISO_ROOT = os.environ.get("STRESS_ISO_ROOT", os.path.join(os.path.dirname(ROOT), f"frc-{ISO_SHA}"))
IMPLS = {
    "current": {"root": None, "mode": None},
    f"current@{PREV_SHA}": {"root": PREV_ROOT, "mode": None},
    f"current@{ISO_SHA}": {"root": ISO_ROOT, "mode": None},
    f"timed@{BASELINE_SHA}": {"root": BASELINE_ROOT, "mode": None},
    f"swept@{BASELINE_SHA}": {"root": BASELINE_ROOT, "mode": "swept"},
    # this checkout with ONLY the lost-robot response switched back to the 5d1924c
    # stop-and-look; used to prove B -> C differs in that behaviour alone.
    "stop_look@current": {"root": None, "mode": None, "set": {"navigation.unseen_guard_policy": "stop_look"}},
}
DEFAULT_IMPLS = ["current", f"current@{PREV_SHA}", f"timed@{BASELINE_SHA}", f"swept@{BASELINE_SHA}"]
BASE = f"timed@{BASELINE_SHA}"
PREV = f"current@{PREV_SHA}"
#: A / B / C of the hesitation study.
ABC = {"A": BASE, "B": PREV, "C": "current"}
#: runs whose minimum clearance is within this of zero are re-run with finer physics
FINE_DT_BAND_M = 0.02
FINE_SUBSTEPS = 10
BASELINE_JSON = os.path.join(ROOT, "benchmarks", f"stress_baseline_{BASELINE_SHA}.json")


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def ensure_baseline() -> None:
    for root, sha in ((BASELINE_ROOT, BASELINE_SHA), (PREV_ROOT, PREV_SHA), (ISO_ROOT, ISO_SHA)):
        if os.path.isdir(os.path.join(root, "frc_perception")):
            continue
        print(f"creating a read-only worktree of {sha} at {root}")
        subprocess.run(["git", "-C", ROOT, "worktree", "add", "--detach", root, sha], check=True)


def run_dir(out: str, impl: str, case: str, seed: int) -> str:
    return os.path.join(out, "runs", slug(impl), f"{slug(case)}@s{seed}")


def job(args: Tuple) -> Dict[str, Any]:
    """Worker: run the engine in a subprocess (so each implementation imports
    its own frc_perception), then evaluate with THIS checkout's evaluator."""
    impl, case, seed, out, reuse = args[:5]
    substeps = args[5] if len(args) > 5 else 1
    wallclock = bool(args[6]) if len(args) > 6 else False
    d = run_dir(out, impl, case, seed) + ("" if substeps == 1 else f"_sub{substeps}") + ("_wall" if wallclock else "")
    spec = IMPLS[impl]
    if reuse and os.path.exists(os.path.join(d, "raw.json")):
        cmd = None  # re-score the existing run instead of simulating it again
    else:
        cmd = []
    if cmd is not None:
        cmd = [sys.executable, "-m", "tools.stress.engine", "--case", case, "--seed", str(seed), "--out", d,
               "--impl-label", impl]
        if spec["root"]:
            cmd += ["--impl-root", spec["root"]]
        if spec["mode"]:
            cmd += ["--crossing-mode", spec["mode"]]
        for k, v in (spec.get("set") or {}).items():
            cmd += ["--set", f"{k}={json.dumps(v)}"]
        if substeps != 1:
            cmd += ["--substeps", str(substeps)]
        if wallclock:
            cmd += ["--wallclock-planning"]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if cmd is not None and p.returncode != 0:
        return {"case": case, "seed": seed, "impl": impl, "outcome": "crashed", "error": p.stderr[-2000:], "dir": d,
                "passed": False, "checks": [{"check": "engine ran", "passed": False, "detail": p.stderr[-300:]}]}
    with open(os.path.join(d, "raw.json"), encoding="utf-8") as fh:
        raw = json.load(fh)
    ev = evaluate(raw)
    ev["dir"] = d
    with open(os.path.join(d, "eval.json"), "w", encoding="utf-8") as fh:
        json.dump(ev, fh, indent=1, default=str)
    return ev


def run_many(items: List[Tuple[str, str, int]], out: str, jobs: int, reuse: bool = False) -> List[Dict[str, Any]]:
    res: List[Dict[str, Any]] = []
    t0 = time.time()
    with ProcessPoolExecutor(jobs) as ex:
        for k, ev in enumerate(ex.map(job, [(i, c, s, out, reuse) for i, c, s in items])):
            res.append(ev)
            if (k + 1) % 10 == 0 or k + 1 == len(items):
                print(f"  {k + 1}/{len(items)} runs ({time.time() - t0:.0f} s)", flush=True)
    return res


# ---------------------------------------------------------------------------- physics sensitivity
def fine_dt(evs: List[Dict[str, Any]], out: str, jobs: int) -> int:
    """Re-run every run whose minimum clearance is within FINE_DT_BAND_M of zero
    with FINE_SUBSTEPS physics sub-steps per control cycle.  The original result
    stays the reported one; the fine result is attached as ``fine_dt``."""
    sel = [e for e in evs if e.get("outcome") != "crashed" and e.get("min_clearance_m") is not None
           and abs(e["min_clearance_m"]) <= FINE_DT_BAND_M]
    if not sel:
        return 0
    print(f"re-running {len(sel)} marginal runs with {FINE_SUBSTEPS} physics sub-steps ...")
    with ProcessPoolExecutor(jobs) as ex:
        fine = list(ex.map(job, [(e["impl"], e["case"], e["seed"], out, False, FINE_SUBSTEPS) for e in sel]))
    for e, f in zip(sel, fine):
        e["fine_dt"] = {"substeps": FINE_SUBSTEPS, "dt_s": round(0.02 / FINE_SUBSTEPS, 4),
                        "min_clearance_m": f.get("min_clearance_m"), "contacts": f.get("contacts"),
                        "min_clearance_substep_m": f.get("min_clearance_substep_m"),
                        "changed": (bool(f.get("contacts")) != bool(e.get("contacts"))), "dir": f.get("dir")}
    return len(sel)


def fingerprint(ev: Dict[str, Any]) -> str:
    import hashlib
    tl = json.load(open(os.path.join(ev["dir"], "raw.json")))["timeline"]
    return hashlib.sha1(repr([(r["t"], [round(v, 4) for v in r["rover"][:3]], r["pub"][:3], r["stop"]) for r in tl])
                        .encode()).hexdigest()[:16]


def prove_isolation(evs: List[Dict[str, Any]], out: str, jobs: int) -> Dict[str, Any]:
    """B (5d1924c) vs this checkout with ONLY unseen_guard_policy = stop_look:
    identical trajectories and commands prove that B -> C differs in the
    lost-robot response alone (tracker, noise, terrain, planner unchanged)."""
    items = [("stop_look@current", c, s) for c in FOCUS for s in SC.REGRESSION_SEEDS]
    cl = {(e["case"], e["seed"]): e for e in run_many(items, out, jobs)}
    by = {(e["case"], e["seed"]): e for e in evs if e["impl"] == f"current@{ISO_SHA}"}
    rows = []
    for (c, s_), e in sorted(cl.items()):
        b = by.get((c, s_))
        if not b or e.get("outcome") == "crashed" or b.get("outcome") == "crashed":
            continue
        rows.append({"case": c, "seed": s_, "identical": fingerprint(e) == fingerprint(b)})
    return {"rows": rows, "all_identical": all(r["identical"] for r in rows) and bool(rows)}


# ---------------------------------------------------------------------------- paired A / B / C
def time_to_score(e: Dict[str, Any]) -> Optional[float]:
    if e.get("outcome") != "done":
        return None
    return e.get("t_first_score_s") if e.get("t_first_score_s") is not None else e.get("done_at_s")


def paired_metrics(e: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not e or e.get("outcome") == "crashed":
        return None
    return {"contacts": e.get("contacts"), "robot_contacts": ((e.get("scorecard") or {}).get("physical") or {}).get("robot_contacts"),
            "struck_while_stopped": ((e.get("scorecard") or {}).get("physical") or {}).get("struck_while_stopped"),
            "time_to_score_s": time_to_score(e), "timeout": e.get("outcome") == "timeout",
            "unnecessary_looks": e.get("unnecessary_looks_hindsight"), "looks": e.get("look_maneuvers"),
            "stopped_after_feasible_s": e.get("stopped_after_feasible_s"), "min_clearance_m": e.get("min_clearance_m"),
            "route_switches": e.get("route_switches"), "deadline_misses": (e.get("planning") or {}).get("deadline_misses"),
            "fine_dt_min_clearance_m": (e.get("fine_dt") or {}).get("min_clearance_m")}


def worse(a: Dict[str, Any], b: Dict[str, Any]) -> List[str]:
    """How run ``b`` is worse than run ``a`` (same case and seed)."""
    w = []
    if (b["contacts"] or 0) > (a["contacts"] or 0):
        w.append(f"contacts {a['contacts']} -> {b['contacts']}")
    if b["timeout"] and not a["timeout"]:
        w.append("timed out")
    if a["time_to_score_s"] is not None and b["time_to_score_s"] is not None and b["time_to_score_s"] > a["time_to_score_s"] + 0.5:
        w.append(f"time to score {a['time_to_score_s']:.1f} -> {b['time_to_score_s']:.1f} s")
    ca, cb = a["min_clearance_m"], b["min_clearance_m"]
    if ca is not None and cb is not None and cb < ca - 0.05 and cb < 0.30:
        w.append(f"min clearance {ca:.2f} -> {cb:.2f} m")
    if (b["unnecessary_looks"] or 0) > (a["unnecessary_looks"] or 0):
        w.append(f"unnecessary looks {a['unnecessary_looks']} -> {b['unnecessary_looks']}")
    if (b["stopped_after_feasible_s"] or 0) > (a["stopped_after_feasible_s"] or 0) + 0.5:
        w.append(f"stopped after feasible {a['stopped_after_feasible_s']:.1f} -> {b['stopped_after_feasible_s']:.1f} s")
    return w


def paired(evs: List[Dict[str, Any]]) -> Dict[str, Any]:
    by = {(e["impl"], e["case"], e["seed"]): e for e in evs}
    keys = sorted({(e["case"], e["seed"], e.get("split")) for e in evs if e["impl"] == "current"})
    rows = []
    for case, seed, split in keys:
        m = {k: paired_metrics(by.get((impl, case, seed))) for k, impl in ABC.items()}
        if m["B"] is None or m["C"] is None:
            continue
        # A (a5251f2) is optional: a round that compares only against B still pairs.
        rows.append({"case": case, "seed": seed, "split": split, **m,
                     "C_worse_than_B": worse(m["B"], m["C"]),
                     "C_worse_than_A": worse(m["A"], m["C"]) if m["A"] else None,
                     "C_better_than_B": worse(m["C"], m["B"])})
    def summ(sel):
        out = {"pairs": len(sel)}
        for k in ("A", "B", "C"):
            if any(r[k] is None for r in sel):
                out[k] = None
                continue
            ts = [r[k]["time_to_score_s"] for r in sel if r[k]["time_to_score_s"] is not None]
            out[k] = {"contacts": sum(r[k]["contacts"] or 0 for r in sel),
                      "runs_with_contact": sum(1 for r in sel if r[k]["contacts"]),
                      "timeouts": sum(1 for r in sel if r[k]["timeout"]),
                      "score_time_samples": len(ts), "median_time_to_score_s": _r(median(ts)) if ts else None,
                      "unnecessary_looks": sum(r[k]["unnecessary_looks"] or 0 for r in sel),
                      "looks": sum(r[k]["looks"] or 0 for r in sel),
                      "stopped_after_feasible_s": _r(sum(r[k]["stopped_after_feasible_s"] or 0 for r in sel)),
                      "worst_clearance_m": _r(min((r[k]["min_clearance_m"] for r in sel if r[k]["min_clearance_m"] is not None), default=None)),
                      "route_switches": sum(r[k]["route_switches"] or 0 for r in sel),
                      "deadline_misses": sum(r[k]["deadline_misses"] or 0 for r in sel)}
        both = [(r["B"]["time_to_score_s"], r["C"]["time_to_score_s"]) for r in sel
                if r["B"]["time_to_score_s"] is not None and r["C"]["time_to_score_s"] is not None]
        out["C_minus_B_time_to_score_s"] = {"samples": len(both), "median": _r(median([c - b for b, c in both])) if both else None}
        both = [(r["A"]["time_to_score_s"], r["C"]["time_to_score_s"]) for r in sel
                if r["A"] and r["A"]["time_to_score_s"] is not None and r["C"]["time_to_score_s"] is not None]
        out["C_minus_A_time_to_score_s"] = {"samples": len(both), "median": _r(median([c - b for b, c in both])) if both else None}
        out["C_worse_than_B"] = sum(1 for r in sel if r["C_worse_than_B"])
        out["C_better_than_B"] = sum(1 for r in sel if r["C_better_than_B"])
        out["C_worse_than_A"] = sum(1 for r in sel if r["C_worse_than_A"]) if out.get("A") else None
        return out
    splits = sorted({r["split"] for r in rows})
    return {"rows": rows, "summary": {sp: summ([r for r in rows if r["split"] == sp]) for sp in splits},
            "definitions": {"A": ABC["A"], "B": ABC["B"], "C": ABC["C"],
                            "worse": "contacts up; timeout; time to score +0.5 s; min clearance down > 0.05 m to below 0.30 m; "
                                     "more unnecessary looks; stopped-after-feasible +0.5 s",
                            "unnecessary look": "a stop-to-look whose 'continue along the current path' rollout, checked "
                                                "against the TRUE robot motion, keeps >= 0.10 m (hindsight)",
                            "stopped after feasible": "time from the first instant a route existed around the robots' TRUE "
                                                      "positions until the rover moved (hindsight)"}}


# ---------------------------------------------------------------------------- three futures
def divergence(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """First cycle whose OBSERVATIONS differ and first whose COMMAND differs."""
    ra = json.load(open(os.path.join(a["dir"], "raw.json")))["timeline"]
    rb = json.load(open(os.path.join(b["dir"], "raw.json")))["timeline"]
    obs = cmd = None
    for x, y in zip(ra, rb):
        if obs is None and x["obs_sig"] != y["obs_sig"]:
            obs = x["t"]
        if cmd is None and (x["pub"][:3] != y["pub"][:3] or x["stop"] != y["stop"] or x["cross"] != y["cross"]):
            cmd = x["t"]
        if obs is not None and cmd is not None:
            break
    return {"first_obs_diff_t": obs, "first_cmd_diff_t": cmd,
            "identical_until_evidence": cmd is None or (obs is not None and cmd >= obs)}


# ---------------------------------------------------------------------------- replays, thumbnails
def build_replay(ev: Dict[str, Any], extra_events: Optional[List[Dict[str, Any]]] = None) -> Optional[str]:
    from tools.inspector.build import build_replay_html
    d = ev["dir"]
    if ev.get("outcome") == "crashed":
        return None
    events = list(ev.get("events", [])) + list(extra_events or [])
    events.sort(key=lambda e: e["t"])
    summary = {k: ev.get(k) for k in ("case", "seed", "impl", "outcome", "contacts", "min_clearance_m", "stopped_s",
                                      "passed", "done_at_s")}
    html_path = os.path.join(d, "replay.html")
    build_replay_html(os.path.join(d, "decisions"), html_path,
                      extra_header={"stress": {"events": events, "summary": summary,
                                               "note": "Events are annotations: 'decision' = from the record, "
                                                       "'evaluation' = from SIMULATED ground truth (never seen by "
                                                       "the rover), 'simulation' = simulated intake/scorer."}})
    return html_path


def thumb_time(ev: Dict[str, Any]) -> float:
    pri = ["contact", "id_swap", "merge", "false_velocity", "first_cmd_diff", "maneuver", "target_switch",
           "route_switch", "stop", "closest", "pickup"]
    for k in pri:
        e = next((e for e in ev.get("events", []) if e["kind"] == k), None)
        if e:
            return max(0.0, e["t"] - (0.3 if k == "contact" else 0.0))
    return (ev.get("done_at_s") or 4.0) / 2


def thumbnails(items: List[Tuple[str, str, float]]) -> None:
    if not items or not shutil.which("node"):
        return
    spec = os.path.join(os.path.dirname(items[0][1]), "..", "thumbs.json")
    spec = os.path.abspath(spec)
    with open(spec, "w") as fh:
        json.dump([{"html": h, "png": p, "t": t} for h, p, t in items], fh)
    subprocess.run(["node", os.path.join(HERE, "thumbs.js"), spec], cwd=ROOT, check=False)


# ---------------------------------------------------------------------------- aggregation
METRIC_KEYS = ["contacts", "min_clearance_m", "done_at_s", "stopped_s", "longest_avoidable_stop_s",
               "route_switches", "target_switches", "id_swaps", "merges", "false_velocity", "pickups", "scores"]


def aggregate(evs: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [e for e in evs if e.get("outcome") != "crashed"]
    def vals(k):
        return [e[k] for e in ok if e.get(k) is not None]
    out: Dict[str, Any] = {"runs": len(evs), "crashed": len(evs) - len(ok),
                           "timeouts": sum(1 for e in ok if e["outcome"] == "timeout"),
                           "failed_checks": sum(1 for e in ok if not e["passed"]),
                           "contacts": sum(vals("contacts")), "runs_with_contact": sum(1 for e in ok if e["contacts"]),
                           "min_clearance_m": min(vals("min_clearance_m") or [None] if vals("min_clearance_m") else [None]),
                           "median_min_clearance_m": _r(median(vals("min_clearance_m"))) if vals("min_clearance_m") else None,
                           "stopped_s": _r(sum(vals("stopped_s"))),
                           "route_switches": sum(vals("route_switches")), "target_switches": sum(vals("target_switches")),
                           "id_swaps": sum(vals("id_swaps")), "merges": sum(vals("merges")),
                           "false_velocity": sum(vals("false_velocity")),
                           "pickups": sum(vals("pickups")), "scores": sum(vals("scores")),
                           "median_time_to_done_s": _r(median(vals("done_at_s"))) if vals("done_at_s") else None}
    cls: Dict[str, float] = {}
    cause: Dict[str, float] = {}
    for e in ok:
        for k, v in (e.get("stop_class_s") or {}).items():
            cls[k] = _r(cls.get(k, 0.0) + (v or 0.0))
        for k, v in (e.get("stopped_by_cause_s") or {}).items():
            cause[k] = _r(cause.get(k, 0.0) + (v or 0.0))
    out["stop_class_s"] = cls
    cc: Dict[str, int] = {}
    for e in ok:
        for d in e.get("contact_details") or []:
            cc[d["class"]] = cc.get(d["class"], 0) + 1
    out["contacts_by_class"] = cc
    out["stopped_by_cause_s"] = cause
    pe: Dict[str, List[float]] = {}
    for e in ok:
        for h, d in (e.get("pred_err_m") or {}).items():
            if d.get("median") is not None:
                pe.setdefault(h, []).append(d["median"])
    out["pred_err_median_of_run_medians_m"] = {h: _r(median(v)) for h, v in pe.items()}
    t1p = vals("t_first_pickup_s")
    t1s = vals("t_first_score_s")
    out["median_t_first_pickup_s"] = _r(median(t1p)) if t1p else None
    out["median_t_first_score_s"] = _r(median(t1s)) if t1s else None
    misses = [((e.get("planning") or {}).get("deadline_misses") or 0) for e in ok]
    cycles = [((e.get("planning") or {}).get("planning_cycles") or 0) for e in ok]
    p95 = [((e.get("planning") or {}).get("cycle_plan_ms_p95") or 0) for e in ok]
    mx = [((e.get("planning") or {}).get("cycle_plan_ms_max") or 0) for e in ok]
    out["planning"] = {"deadline_misses": sum(misses), "planning_cycles": sum(cycles),
                       "worst_p95_ms": _r(max(p95)) if p95 else None, "max_ms": _r(max(mx)) if mx else None}
    return out


def _r(v, n=3):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(v, n)


# ---------------------------------------------------------------------------- pages
def rel(path: str, start: str) -> str:
    return os.path.relpath(path, start).replace(os.sep, "/")


def write_compare(out: str, case: str, seed: int, left: Dict[str, Any], right: Dict[str, Any],
                  name: str = "", jump: Optional[List[Dict[str, Any]]] = None) -> str:
    with open(os.path.join(HERE, "compare.html"), encoding="utf-8") as fh:
        page = fh.read()
    cdir = os.path.join(out, "compare")
    os.makedirs(cdir, exist_ok=True)
    sc = SC.build(case, seed)
    cfg = {"title": sc.title, "case": case, "seed": seed, "description": sc.description,
           "left": {"label": left["impl"], "role": left.get("role"), "src": rel(os.path.join(left["dir"], "replay.html"), cdir),
                    "events": left.get("events", []), "end": left.get("done_at_s")},
           "right": {"label": right["impl"], "role": right.get("role"), "src": rel(os.path.join(right["dir"], "replay.html"), cdir),
                     "events": right.get("events", []), "end": right.get("done_at_s")},
           "jumps": jump or []}
    data = json.dumps(cfg).replace("</", "<\\/")
    page = page.replace('<script id="cfg" type="application/json">null</script>',
                        f'<script id="cfg" type="application/json">{data}</script>')
    path = os.path.join(cdir, f"{slug(case)}@s{seed}{('_' + slug(name)) if name else ''}.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(page)
    return path


def rerun_cmd(case: str, seed: int, impl: str = "current") -> str:
    return f"python -m tools.stress.suite --case '{case}' --seed {seed}" + ("" if impl == "current" else f" --impl '{impl}'") + " --open"


def shove_table(runs: Dict[str, Optional[Dict[str, Any]]]) -> str:
    """Localization numbers for one shove case (SIMULATED truth, evaluation only)."""
    E = html.escape
    rows = []
    for name, ev in runs.items():
        L = (ev or {}).get("localization")
        if not L:
            continue
        resets = L.get("resets") or []
        rows.append(
            f"<tr><td>{E(name)}</td><td>{_fmt(L.get('peak_position_error_m'))} m / {_fmt(L.get('peak_heading_error_deg'), 1)}°</td>"
            f"<td>{_fmt(L.get('recovery_s_from_first_usable'))} / {_fmt(L.get('settled_s_from_first_usable'))}</td>"
            f"<td>{_fmt(L.get('inhibited_s'))} s · max axis {_fmt(L.get('max_published_axis_while_recovering'), 3)}</td>"
            f"<td>{len(resets)}{' · <b class=bad>' + str(L['false_resets']) + ' false</b>' if L.get('false_resets') else ''}</td>"
            f"<td>{_fmt(L.get('final_error_m'))} m · truth {_fmt(L.get('truth_to_goal_m'))} m from goal</td></tr>")
    if not rows:
        return ""
    return ("<table class=loc><tr><th>SIMULATED</th><th>peak pose error</th><th>corrected / settled (s after first "
            "usable tag frame)</th><th>drive inhibited</th><th>resets</th><th>final</th></tr>" + "".join(rows) + "</table>")


def gallery_page(out: str, results: Dict[str, Any]) -> str:
    E = html.escape
    cards = []
    for g in results["gallery"]:
        cur, base, sw, prev = (g["runs"].get("current"), g["runs"].get(BASE), g["runs"].get(f"swept@{BASELINE_SHA}"),
                               g["runs"].get(PREV))
        def link(ev, label, view="drive"):
            if not ev or not ev.get("replay"):
                return ""
            return f'<a class="btn" href="{E(rel(ev["replay"], out))}#view={view}">{label}</a>'
        def stat(ev):
            """Three independent results: physical outcome / observability / planner response."""
            if not ev:
                return "<td>–</td>" * 6
            if ev.get("outcome") == "crashed":
                return "<td colspan=6 class=bad>crashed</td>"
            sc = ev.get("scorecard") or {}
            ph, ob, rs = sc.get("physical") or {}, sc.get("observability") or {}, sc.get("response") or {}
            res = "<span class=ok>pass</span>" if ev["passed"] else "<span class=bad>FAIL</span>"
            cls = "bad" if ph.get("result") == "CONTACT" else "warn" if ph.get("result") == "near miss" else "ok"
            phys = (f"<span class={cls}>{E(str(ph.get('result')))}</span> {_fmt(ph.get('min_clearance_m'))} m"
                    f"<span class=muted> @ {_fmt(ph.get('min_clearance_t'), 1)} s</span>")
            if ph.get("contacts"):
                phys += f"<br><b class=bad>{ph['contacts']} contact(s)</b>"
                if ph.get("struck_while_stopped"):
                    phys += f" <span class=bad>· {ph['struck_while_stopped']} struck while we were stopped</span>"
            fd = ev.get("fine_dt")
            if fd:
                phys += (f"<br><span class=muted>dt {fd['dt_s']} s re-run: {_fmt(fd.get('min_clearance_m'), 3)} m"
                         f"{' · CONTACT CHANGES' if fd.get('changed') else ''}</span>")
            obs = E(str(ob.get("result", "–")).replace("_", " "))
            resp = E(str(rs.get("result", "–")))
            t = ev.get("done_at_s")
            stp = (f"{_fmt(ev['stopped_s'])}<span class=muted> / {_fmt((ev.get('stop_class_s') or {}).get('avoidable'))}"
                   f" / {_fmt(ev.get('stopped_after_feasible_s'))}</span>")
            return (f"<td>{res}</td><td>{phys}</td><td>{obs}</td><td>{resp}</td><td>{stp}</td>"
                    f"<td>{_fmt(t) if t is not None else '<span class=bad>timeout</span>'}</td>")
        fails = "".join(f"<li class=bad>{E(c['check'])}: {E(str(c['detail']))}</li>"
                        for c in (cur or {}).get("checks", []) if not c["passed"])
        extra = ""
        if g.get("divergence"):
            extra += "<div class=div>" + "".join(
                f"<div>vs <b>{E(k)}</b>: first different observation {_fmt(v['first_obs_diff_t'])} s, first different "
                f"command {_fmt(v['first_cmd_diff_t'])} s — "
                + ("<span class=ok>identical until the evidence diverged</span>" if v["identical_until_evidence"]
                   else "<span class=bad>command changed before the evidence did</span>") + "</div>"
                for k, v in g["divergence"].items()) + "</div>"
        if g.get("terrain_plot"):
            extra += g["terrain_plot"]
        if g["family"] == "shove":
            extra += shove_table({"C current": cur, f"B {PREV}": prev, f"A {BASE}": base})
        thumb = g.get("thumb")
        cmp_link = f'<a class="btn primary" href="{E(rel(g["compare"], out))}">Compare with {E(BASE)}</a>' if g.get("compare") else ""
        if g.get("compare_prev"):
            cmp_link += f' <a class="btn" href="{E(rel(g["compare_prev"], out))}#why=1">Before / after ({E(PREV)} → current)</a>'
        cards.append(f"""
<div class="card {'failcard' if cur and not cur.get('passed') else ''}" id="{E(slug(g['case']))}">
  <a href="{E(rel(cur['replay'], out)) if cur and cur.get('replay') else '#'}"><img src="{E(rel(thumb, out)) if thumb else ''}" alt="thumbnail from the actual replay" loading="lazy"></a>
  <div class="body">
    <div class="fam">{E(g['family'])} · seed {g['seed']}</div>
    <h3>{E(g['title'])}</h3>
    <p>{E(g['description'])}</p>
    <table><tr><th></th><th>checks</th><th>physical outcome</th><th>observability</th><th>planner response</th><th>stopped / avoidable / after feasible (s)</th><th>done at (s)</th></tr>
      <tr><td>C current</td>{stat(cur)}</tr><tr><td>B {E(PREV)}</td>{stat(prev)}</tr><tr><td>A {E(BASE)}</td>{stat(base)}</tr><tr><td class=muted>swept@{BASELINE_SHA}</td>{stat(sw)}</tr></table>
    {'<ul>' + fails + '</ul>' if fails else ''}
    {extra}
    <div class="btns">{link(cur, 'Drive')} {link(cur, 'Field', 'field')} {cmp_link} {link(sw, 'Swept replay')}</div>
    <div class="cmd"><code>{E(rerun_cmd(g['case'], g['seed']))}</code><button class="copy">Copy</button></div>
  </div>
</div>""")
    hl = []
    for h in results.get("highlights", []):
        ev = h.get("run")
        if not ev:
            hl.append(f"<div class=hl><b>{E(h['title'])}</b><div class=muted>{E(h.get('none', 'none'))}</div></div>")
            continue
        href = rel(ev["replay"], out) + f"#t={h.get('t', 0):.2f}" if ev.get("replay") else "#"
        hl.append(f"""<div class=hl><b>{E(h['title'])}</b><div>{E(h['text'])}</div>
          <div class=muted>{E(ev['case'])} · seed {ev['seed']} · {E(ev['impl'])}</div>
          <div class=btns><a class="btn primary" href="{E(href)}">Open at that moment</a></div>
          <div class=cmd><code>{E(rerun_cmd(ev['case'], ev['seed'], ev['impl']))}</code><button class=copy>Copy</button></div></div>""")
    fsec = []
    for f in results.get("focus", []):
        ab = f.get("abc") or {}
        def cell(k):
            m = ab.get(k)
            if not m:
                return "<td>–</td>"
            tt = m["time_to_score_s"]
            return (f"<td>{'<b class=bad>CONTACT</b> ' if m['contacts'] else ''}{_fmt(m['min_clearance_m'])} m · "
                    f"{_fmt(tt, 1) + ' s' if tt is not None else '<span class=bad>no score</span>'} · looks {m['looks']}"
                    f" ({m['unnecessary_looks']} unnecessary) · after-feasible {_fmt(m['stopped_after_feasible_s'], 1)} s</td>")
        links = ""
        if f.get("before_after"):
            links += f'<a class="btn primary" href="{E(rel(f["before_after"], out))}#why=1&t={(f.get("why_t") or 0):.2f}">Before / after: why still stopped?</a>'
        if f.get("a_vs_b"):
            links += f' <a class="btn" href="{E(rel(f["a_vs_b"], out))}#t={max(0.0, (f.get("a_vs_b_first_diff_t") or 0) - 0.3):.2f}">A vs B: first divergent decision ({_fmt(f.get("a_vs_b_first_diff_t"))} s)</a>'
        fsec.append(f"<tr><td><b>{E(f['case'])}</b> · seed {f['seed']}</td>{cell('A')}{cell('B')}{cell('C')}<td>{links}</td></tr>")
    pr = results.get("paired") or {}
    prow = []
    for sp, a in (pr.get("summary") or {}).items():
        for k in ("A", "B", "C"):
            x = a[k]
            if x is None:
                prow.append(f"<tr><td>{E(sp)}</td><td>{k} {E(ABC[k])}</td><td colspan=9 class=muted>not run this round</td></tr>")
                continue
            prow.append(f"<tr><td>{E(sp)}</td><td>{k} {E(ABC[k])}</td><td>{a['pairs']}</td><td>{x['contacts']} ({x['runs_with_contact']} runs)</td>"
                        f"<td>{x['timeouts']}</td><td>{_fmt(x['median_time_to_score_s'])} <span class=muted>n={x['score_time_samples']}</span></td>"
                        f"<td>{x['looks']} / {x['unnecessary_looks']}</td><td>{_fmt(x['stopped_after_feasible_s'], 1)}</td>"
                        f"<td>{_fmt(x['worst_clearance_m'])}</td><td>{x['route_switches']}</td><td>{x['deadline_misses']}</td></tr>")
        prow.append(f"<tr><td colspan=11 class=muted>{E(sp)}: C − B time to score median {_fmt(a['C_minus_B_time_to_score_s']['median'])} s "
                    f"(n={a['C_minus_B_time_to_score_s']['samples']}); C − A {_fmt(a['C_minus_A_time_to_score_s']['median'])} s "
                    f"(n={a['C_minus_A_time_to_score_s']['samples']}); C worse than B in {a['C_worse_than_B']} pairs, better in {a['C_better_than_B']}; "
                    f"C worse than A in {_fmt(a['C_worse_than_A']) if a.get('A') else 'not run'}</td></tr>")
    wrows = "".join(f"<tr><td>{E(r['split'])}</td><td>{E(r['case'])}</td><td>{r['seed']}</td><td class=bad>{E('; '.join(r['C_worse_than_B']) or '–')}</td>"
                    f"<td class=bad>{E('; '.join(r['C_worse_than_A'] or []) or '–')}</td></tr>"
                    for r in pr.get("rows", []) if r["C_worse_than_B"] or r["C_worse_than_A"])
    summ = results["summary"]
    rows = []
    for impl in IMPLS:
        for split in ("regression", "heldout", "sweeps"):
            a = summ.get(impl, {}).get(split)
            if not a:
                continue
            rows.append(f"<tr><td>{E(impl)}</td><td>{split}</td><td>{a['runs']}</td><td>{a['failed_checks']}</td>"
                        f"<td>{a['timeouts']}</td><td>{a['runs_with_contact']}</td><td>{_fmt(a['min_clearance_m'])}</td>"
                        f"<td>{_fmt(a['stopped_s'])}</td><td>{_fmt(a['stop_class_s'].get('avoidable'))}</td>"
                        f"<td>{_fmt(a['stop_class_s'].get('necessary'))}</td><td>{_fmt(a['stop_class_s'].get('unclassified'))}</td>"
                        f"<td>{a['route_switches']}</td><td>{a['target_switches']}</td><td>{a['id_swaps']}</td><td>{a['merges']}</td>"
                        f"<td>{a['scores']}</td><td>{_fmt(a['median_time_to_done_s'])}</td>"
                        f"<td>{E(str(a['pred_err_median_of_run_medians_m']))}</td>"
                        f"<td>{a['planning']['deadline_misses']}/{a['planning']['planning_cycles']}</td></tr>")
    meta = results["meta"]
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>FRC autonomy stress tests (SIMULATION)</title>
<style>
body{{margin:0;font:14px/1.45 -apple-system,Segoe UI,Roboto,sans-serif;background:#fbfaf7;color:#22262c}}
header{{padding:18px 28px;background:#fff;border-bottom:1px solid #e1e4e8}} h1{{margin:0 0 4px;font-size:21px}}
.badge{{display:inline-block;border-radius:7px;padding:2px 8px;font-size:11.5px;font-weight:600;background:#f3ecfb;color:#6b3fa0;margin-right:6px}}
main{{padding:18px 28px}} h2{{font-size:16px;margin:22px 0 10px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(430px,1fr));gap:16px}}
.card{{background:#fff;border:1px solid #e1e4e8;border-radius:12px;overflow:hidden}} .card.failcard{{border-color:#e8b4ae}}
.card img{{width:100%;aspect-ratio:16/9;object-fit:cover;background:#f2f1ed;display:block;border-bottom:1px solid #eee}}
.body{{padding:12px 14px}} .fam{{font-size:11.5px;color:#6b727c;text-transform:uppercase;letter-spacing:.4px}}
h3{{margin:2px 0 4px;font-size:15px}} p{{margin:0 0 8px;color:#3d434c;font-size:13px}}
table{{border-collapse:collapse;font-size:12px;margin:6px 0;width:100%}} td,th{{padding:3px 6px;border-bottom:1px solid #eef0f2;text-align:left;font-variant-numeric:tabular-nums}}
th{{color:#6b727c;font-weight:500}} .ok{{color:#1f7a45}} .bad{{color:#c0392b}} .warn{{color:#b86e00}} .muted{{color:#8a919a}}
.btn{{display:inline-block;padding:5px 10px;border:1px solid #d5d9de;border-radius:8px;background:#fff;color:#22262c;text-decoration:none;font-size:12.5px;margin:2px 4px 2px 0;cursor:pointer}}
.btn.primary{{background:#22262c;color:#fff;border-color:#22262c}}
.cmd{{display:flex;gap:6px;align-items:center;margin-top:6px}} .cmd code{{flex:1;font-size:11.5px;background:#f4f5f7;padding:4px 6px;border-radius:6px;overflow-x:auto;white-space:nowrap}}
.copy{{font-size:11.5px;padding:3px 8px;border:1px solid #d5d9de;border-radius:6px;background:#fff;cursor:pointer}}
.hls{{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:12px}} .hl{{background:#fff;border:1px solid #e1e4e8;border-radius:12px;padding:12px 14px}}
.div{{font-size:12px;background:#f7f8fa;border-radius:8px;padding:6px 8px;margin:6px 0}}
ul{{margin:4px 0 4px 18px;padding:0;font-size:12px}} .wide td,.wide th{{font-size:12px;white-space:nowrap}}
.note{{font-size:12.5px;color:#5d646e;max-width:1100px}}
</style></head><body>
<header><h1>FRC autonomy stress tests</h1>
<span class=badge>SIMULATION</span><span class=badge>SYNTHETIC MAPS</span><span class=badge>SYNTHETIC DETECTIONS</span>
<div class=note>The production tracker, target selector, planner, crossing check, follower and controller drive a simulated rover.
Other robots follow fixed scripts; each rover sees only what its own camera could see from its own pose (70° view, 6 m, occlusion, seeded noise).
None of this measures camera accuracy or Jetson timing, and a published command is not evidence of motion.
Generated {E(meta['generated'])} on {E(meta['platform'])} · current = {E(meta['current_rev'])} · baseline = {BASELINE_SHA}.</div></header>
<main>
<h2>Start here</h2><div class=hls>{''.join(hl)}</div>
<h2>Gallery (seed {SC.REGRESSION_SEEDS[0]})</h2><div class=grid>{''.join(cards)}</div>
<h2>Hesitation study: A = {E(BASE)}, B = {E(PREV)}, C = current</h2>
<div class=note>Same actor scripts and seeds. B is the commit this round started from; C is this checkout, which changes
shove recovery, the response to lost and parked robots, and traffic checks while turning or holding (docs/CHANGES.md).
B and C therefore differ in more than one behaviour. Each cell: min clearance · time to score · stop-to-look maneuvers (unnecessary in hindsight) ·
time still stopped after a route was physically open (hindsight).</div>
<table class=wide><tr><th>case</th><th>A</th><th>B</th><th>C</th><th></th></tr>{''.join(fsec)}</table>
{"" if not results.get('isolation') else f"""<div class=note>Isolation check (5d1924c vs this checkout with only the lost-robot response switched back), {len(results['isolation'].get('rows', []))} runs:
{'<b class=ok>identical cycle for cycle</b>' if results['isolation'].get('all_identical') else '<b class=bad>NOT identical: see results.json isolation</b>'}</div>"""}
<h2>Paired by case and seed (A / B / C)</h2>
<div class=note>{E(str((pr.get('definitions') or {}).get('worse', '')))}. Unnecessary look: {E(str((pr.get('definitions') or {}).get('unnecessary look', '')))}.
Final seeds {SC.FINAL_SEEDS} are reserved and appear here only when the suite is run with --final.</div>
<table class=wide><tr><th>split</th><th>implementation</th><th>pairs</th><th>contacts</th><th>timeouts</th><th>median time to score</th><th>looks / unnecessary</th>
<th>stopped after feasible</th><th>worst clearance</th><th>route switches</th><th>deadline misses</th></tr>{''.join(prow)}</table>
<h3>Every pair where C is worse</h3>
<table class=wide><tr><th>split</th><th>case</th><th>seed</th><th>C worse than B</th><th>C worse than A</th></tr>{wrows or '<tr><td colspan=5>none</td></tr>'}</table>
<h2>Totals by implementation</h2>
<div class=note>regression seeds {SC.REGRESSION_SEEDS}, held-out seeds {SC.HELDOUT_SEEDS} (never used for tuning), sweeps: behaviour/geometry
variations. Times in seconds. Stops are split into <b>avoidable</b> / <b>necessary</b> / <b>unclassified</b> as defined in docs/STRESS_TESTS.md.
Prediction error = median over runs of each run's median error at 0.5 / 1 / 2 s.</div>
<table class=wide><tr><th>implementation</th><th>split</th><th>runs</th><th>failed</th><th>timeouts</th><th>runs w/ contact</th><th>worst clearance</th>
<th>stopped</th><th>avoidable</th><th>necessary</th><th>unclassified</th><th>route sw</th><th>target sw</th><th>ID swaps</th><th>merges</th><th>scores</th>
<th>median done</th><th>prediction error</th><th>deadline misses / cycles</th></tr>{''.join(rows)}</table>
</main>
<script>
for (const b of document.querySelectorAll(".copy")) b.onclick = async () => {{
  const code = b.previousElementSibling, text = code.textContent;
  try {{ await navigator.clipboard.writeText(text); b.textContent = "Copied"; }}
  catch (e) {{ const r = document.createRange(); r.selectNodeContents(code); const s = getSelection(); s.removeAllRanges(); s.addRange(r); b.textContent = "Selected: press Ctrl+C"; }}
  setTimeout(() => b.textContent = "Copy", 2500);
}};
</script></body></html>"""
    path = os.path.join(out, "index.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(page)
    return path


def _fmt(v, d=2):
    if v is None:
        return "–"
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return str(v)
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return html.escape(str(v))


def terrain_svg(evs: Dict[str, Dict[str, Any]]) -> str:
    """Commanded (requested) and simulated measured speed vs the rover front's distance from the ramp."""
    W, H, pad = 420, 170, 30
    series = []
    colors = {"current": "#2f6fed", BASE: "#8a919a"}
    for impl, ev in evs.items():
        t = (ev or {}).get("terrain")
        if not t or t["route"] != "bump":
            continue
        pts = [(p[0], p[1], p[2]) for p in t["plot_front_from_ramp_req_meas_cap"] if -3.0 <= p[0] <= 2.5]
        series.append((impl, pts))
    if not series:
        return "<div class=div>Route did not cross the bump (flat route or no route).</div>"
    def X(d):
        return pad + (d + 3.0) / 5.5 * (W - 2 * pad)
    def Y(v):
        return H - pad + 4 - (v or 0) / 0.9 * (H - 2 * pad)
    parts = [f'<svg width="{W}" height="{H}" style="background:#fff;border:1px solid #eee;border-radius:8px">']
    for x0, x1 in ((0.0, 0.8),):
        parts.append(f'<rect x="{X(x0):.1f}" y="{pad - 10}" width="{X(x1 + 0.7) - X(x0):.1f}" height="{H - 2 * pad + 14}" fill="#fff3e0"/>')
    parts.append(f'<text x="{X(0) + 2:.1f}" y="{pad - 14}" font-size="10" fill="#b86e00">front on ramp … rear clears</text>')
    for v in (0.2, 0.4, 0.6, 0.8):
        parts.append(f'<line x1="{pad}" x2="{W - pad}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#eef0f2"/><text x="4" y="{Y(v) + 3:.1f}" font-size="9" fill="#8a919a">{v}</text>')
    for impl, pts in series:
        c = colors.get(impl, "#444")
        parts.append('<polyline fill="none" stroke="%s" stroke-width="1.6" stroke-dasharray="4 3" points="%s"/>'
                     % (c, " ".join(f"{X(d):.1f},{Y(r):.1f}" for d, r, m in pts if r is not None)))
        parts.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>'
                     % (c, " ".join(f"{X(d):.1f},{Y(m):.1f}" for d, r, m in pts)))
    parts.append(f'<text x="{pad}" y="{H - 6}" font-size="10" fill="#6b727c">front distance from ramp (m) → · dashed: commanded, solid: simulated measured · blue current, grey {BASE}</text></svg>')
    return "<div>" + "".join(parts) + "</div>"


# ---------------------------------------------------------------------------- main flows
FOCUS = ["shove:skid_large", "trap:top_opens", "turn_traffic:approach", "parked_lost:toward", "parked_lost:stays",
         "wait:slow_leader", "trap:bottom_opens", "three_futures:reverses", "three_futures:clears"]


def gallery_flow(out: str, impls: List[str], jobs: int, full: bool, reuse: bool = False,
                 final: bool = False) -> Dict[str, Any]:
    gseed = SC.REGRESSION_SEEDS[0]
    gcases = [c for c, _ in SC.gallery_cases()]
    items: List[Tuple[str, str, int]] = []
    splits: Dict[Tuple[str, str, int], str] = {}
    for impl in impls:
        for case in gcases:
            for seed in SC.REGRESSION_SEEDS:
                items.append((impl, case, seed)); splits[(impl, case, seed)] = "regression"
            for seed in SC.HELDOUT_SEEDS:
                items.append((impl, case, seed)); splits[(impl, case, seed)] = "heldout"
        if final:
            for case in gcases:
                for seed in SC.FINAL_SEEDS:
                    items.append((impl, case, seed)); splits[(impl, case, seed)] = "final"
        if full:
            for case in SC.sweep_cases():
                for seed in SC.REGRESSION_SEEDS + SC.HELDOUT_SEEDS:
                    if (impl, case, seed) not in splits:
                        items.append((impl, case, seed)); splits[(impl, case, seed)] = "sweeps"
    print(f"running {len(items)} simulated runs on {jobs} workers ...")
    evs = run_many(items, out, jobs, reuse)
    by = {(e["impl"], e["case"], e["seed"]): e for e in evs}
    for e in evs:
        e["split"] = splits[(e["impl"], e["case"], e["seed"])]
    n_fine = fine_dt(evs, out, jobs)
    # The previous round's proof (5d1924c vs this checkout with stop_look) only holds for
    # the checkout it was made on; run it only when that implementation is asked for.
    isolation = prove_isolation(evs, out, jobs) if f"current@{ISO_SHA}" in impls else None

    # gallery replays + three-futures divergence
    gallery = []
    replays: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
    for case in gcases:
        sc = SC.build(case, gseed)
        g = {"case": case, "seed": gseed, "family": sc.family, "title": sc.title, "description": sc.description, "runs": {}}
        extra: Dict[str, List[Dict[str, Any]]] = {}
        futures = {"three_futures": ("clears", "brakes", "reverses"),
                   "parked_lost": ("stays", "toward", "away")}.get(sc.family)
        if futures:
            g["divergence"] = {}
            for other in futures:
                oc = f"{sc.family}:{other}"
                if oc == case or ("current", oc, gseed) not in by:
                    continue
                d = divergence(by[("current", case, gseed)], by[("current", oc, gseed)])
                g["divergence"][other] = d
                for impl in impls:
                    if (impl, oc, gseed) in by:
                        dd = divergence(by[(impl, case, gseed)], by[(impl, oc, gseed)])
                        for k, kind in (("first_obs_diff_t", "first_obs_diff"), ("first_cmd_diff_t", "first_cmd_diff")):
                            if dd[k] is not None:
                                extra.setdefault(impl, []).append({"t": dd[k], "kind": kind, "source": "evaluation",
                                                                   "label": f"{kind.replace('_', ' ')} vs '{other}'"})
        for impl in impls:
            ev = by.get((impl, case, gseed))
            if ev:
                g["runs"][impl] = ev
                if impl in ("current", BASE, PREV) or not ev.get("passed", True):
                    replays.append((ev, extra.get(impl, [])))
        gallery.append(g)
    print(f"building {len(replays)} replays ...")
    with ThreadPoolExecutor(jobs) as ex:
        for ev, path in zip([r[0] for r in replays], ex.map(lambda r: build_replay(*r), replays)):
            ev["replay"] = path
    for g in gallery:
        cur, base, prev = g["runs"].get("current"), g["runs"].get(BASE), g["runs"].get(PREV)
        if cur and base and cur.get("replay") and base.get("replay"):
            g["compare"] = write_compare(out, g["case"], g["seed"], base, cur)
        if cur and prev and cur.get("replay") and prev.get("replay"):
            d = divergence(prev, cur)
            jumps = [{"t": d["first_cmd_diff_t"], "label": "first different decision (B vs C)"}] if d["first_cmd_diff_t"] is not None else []
            jumps += [{"t": e["t"], "label": f"{lab}: {e['label']}"} for lab, ev_ in (("before", prev), ("after", cur))
                      for e in ev_.get("events", []) if e["kind"] == "why_stopped"]
            prev_c = dict(prev, impl=f"B = {PREV}", role="before"); cur_c = dict(cur, impl="C = current", role="after")
            g["compare_prev"] = write_compare(out, g["case"], g["seed"], dict(prev_c), dict(cur_c), "before_after",
                                              sorted(jumps, key=lambda j: j["t"]))
            g["divergence_prev"] = d
        if g["family"] == "terrain":
            g["terrain_plot"] = terrain_svg({k: v for k, v in g["runs"].items() if k in ("current", BASE)})

    # A vs B: where B first departed from A, and the focus before/after links
    focus = []
    for case in FOCUS:
        g = next((x for x in gallery if x["case"] == case), None)
        if not g:
            continue
        a, b, c = g["runs"].get(BASE), g["runs"].get(PREV), g["runs"].get("current")
        item = {"case": case, "seed": g["seed"], "title": g["title"]}
        if a and b and a.get("replay") and b.get("replay"):
            d = divergence(a, b)
            item["a_vs_b"] = write_compare(out, case, g["seed"], dict(a, impl=f"A = {BASE}", role="A"),
                                           dict(b, impl=f"B = {PREV}", role="B"), "A_vs_B",
                                           [{"t": d["first_cmd_diff_t"], "label": "first different decision (A vs B)"}]
                                           if d["first_cmd_diff_t"] is not None else [])
            item["a_vs_b_first_diff_t"] = d["first_cmd_diff_t"]
        if g.get("compare_prev"):
            item["before_after"] = g["compare_prev"]
            item["b_vs_c_first_diff_t"] = g["divergence_prev"]["first_cmd_diff_t"]
            whys = [e["t"] for e in (b or {}).get("events", []) if e["kind"] == "why_stopped"]
            item["why_t"] = whys[0] if whys else item["b_vs_c_first_diff_t"]
        item["abc"] = {k: paired_metrics(g["runs"].get(v)) for k, v in ABC.items()}
        focus.append(item)

    # highlights over every run (with a replay built on demand)
    def worst(pred_key, sel):
        cands = [e for e in evs if e.get("outcome") != "crashed" and sel(e) is not None]
        return max(cands, key=sel) if cands else None
    hl = []
    w = worst("clear", lambda e: -e["min_clearance_m"] if e.get("min_clearance_m") is not None else None)
    if w:
        hl.append({"title": "Worst clearance", "run": w, "t": max(0.0, (w.get("min_clearance_t") or 0) - 1.0),
                   "text": f"{w['min_clearance_m']:.2f} m edge to edge" + (" (CONTACT)" if w["min_clearance_m"] <= 0 else "")})
    a = worst("avoid", lambda e: e.get("longest_avoidable_stop_s") or None)
    if a and a.get("longest_avoidable_stop_s"):
        ep = max(a.get("stop_episodes") or [{"avoidable_s": 0, "start": 0}], key=lambda x: x.get("avoidable_s") or 0)
        hl.append({"title": "Longest avoidable stop", "run": a, "t": ep.get("start", 0),
                   "text": f"{a['longest_avoidable_stop_s']:.1f} s avoidable within a {ep.get('duration_s', 0):.1f} s "
                           f"'{ep.get('cause')}' stop"})
    else:
        hl.append({"title": "Longest avoidable stop", "none": "no avoidable stop found"})
    reg = []
    for (impl, case, seed), e in by.items():
        if impl != "current":
            continue
        b = by.get((BASE, case, seed))
        if not b or e.get("outcome") == "crashed" or b.get("outcome") == "crashed":
            continue
        te = e.get("t_first_score_s") if e.get("t_first_score_s") is not None else e.get("done_at_s")
        tb = b.get("t_first_score_s") if b.get("t_first_score_s") is not None else b.get("done_at_s")
        if te is None and tb is not None:
            reg.append((math.inf, e, b))
        elif te is not None and tb is not None:
            reg.append((te - tb, e, b))
    reg.sort(key=lambda x: -x[0])
    if reg and reg[0][0] > 0:
        d, e, b = reg[0]
        hl.append({"title": f"Largest time-to-score regression vs {BASE}", "run": e, "t": 0.0,
                   "text": ("current timed out; baseline finished" if d == math.inf else
                            f"current {d:+.2f} s slower to score/finish than {BASE}")})
    else:
        hl.append({"title": f"Largest time-to-score regression vs {BASE}", "none": "current is never slower"})
    for h in hl:
        ev = h.get("run")
        if ev and not ev.get("replay"):
            ev["replay"] = build_replay(ev)

    # thumbnails from the actual replays
    th = []
    for g in gallery:
        cur = g["runs"].get("current")
        if cur and cur.get("replay"):
            png = os.path.join(out, "thumbs", f"{slug(g['case'])}@s{g['seed']}.png")
            os.makedirs(os.path.dirname(png), exist_ok=True)
            g["thumb"] = png
            th.append((cur["replay"], png, thumb_time(cur)))
    print(f"rendering {len(th)} thumbnails in Chromium ...")
    thumbnails(th)

    summary: Dict[str, Any] = {}
    for impl in impls:
        summary[impl] = {}
        for split in ("regression", "heldout", "sweeps"):
            sel = [e for e in evs if e["impl"] == impl and e["split"] == split]
            if sel:
                summary[impl][split] = aggregate(sel)
    rev = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "frc_perception"],
                                capture_output=True, text=True).stdout.strip())
    results = {"meta": {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "platform": f"{platform.machine()}, "
                        f"{os.cpu_count()} CPUs, Python {platform.python_version()}",
                        "current_rev": rev + (" + uncommitted changes" if dirty else ""), "baseline": BASELINE_SHA,
                        "regression_seeds": SC.REGRESSION_SEEDS, "heldout_seeds": SC.HELDOUT_SEEDS},
               "gallery": gallery, "highlights": hl, "summary": summary, "focus": focus,
               "paired": paired(evs), "fine_dt_reruns": n_fine, "isolation": isolation,
               "runs": [{k: v for k, v in e.items() if k not in ("events",)} for e in evs]}
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1, default=str)
    with open(os.path.join(out, "paired.json"), "w", encoding="utf-8") as fh:
        json.dump(results["paired"], fh, indent=1, default=str)
    page = gallery_page(out, results)
    print(f"gallery: {page}")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "stress_output"))
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2))))
    ap.add_argument("--impls", default=",".join(DEFAULT_IMPLS))
    ap.add_argument("--full", action="store_true", help="also run the behaviour/geometry sweeps")
    ap.add_argument("--final", action="store_true",
                    help="ALSO run the reserved final seeds %s (use once, after tuning)" % (SC.FINAL_SEEDS,))
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--reuse-runs", action="store_true",
                    help="re-score existing raw.json runs instead of simulating again (rebuilds replays/gallery only)")
    ap.add_argument("--open", action="store_true", help="(single case) open the replay")
    ap.add_argument("--case")
    ap.add_argument("--seed", type=int, default=SC.REGRESSION_SEEDS[0])
    ap.add_argument("--impl", default="current")
    ap.add_argument("--record-baseline", action="store_true")
    ap.add_argument("--timing", action="store_true",
                    help="separate REAL-CLOCK planning pass (this checkout, gallery cases, regression seed 1): "
                         "planning time and deadline misses on THIS machine -- not the Jetson")
    ap.add_argument("--reevaluate-baseline", action="store_true",
                    help="re-score the recorded a5251f2 runs (raw.json kept under OUT/baseline_record) with "
                         "this checkout's evaluator; the runs themselves are not repeated")
    a = ap.parse_args()
    impls = [i for i in a.impls.split(",") if i]
    if any(IMPLS[i]["root"] for i in impls) or a.record_baseline or a.impl != "current":
        ensure_baseline()
    if a.case:
        ev = job((a.impl, a.case, a.seed, a.out, False))
        ev["replay"] = build_replay(ev)
        print(json.dumps({k: ev.get(k) for k in ("case", "seed", "impl", "outcome", "passed", "contacts",
                                                 "min_clearance_m", "stopped_s", "done_at_s")}, default=str))
        for c in ev.get("checks", []):
            print(("  PASS  " if c["passed"] else "  FAIL  ") + c["check"] + f"  [{c['detail']}]")
        print("replay:", ev["replay"])
        if a.open and ev["replay"]:
            webbrowser.open("file://" + os.path.abspath(ev["replay"]))
        return 0
    if a.timing:
        timing_pass(a.out, a.jobs)
        return 0
    if a.reevaluate_baseline:
        # The dedicated --record-baseline runs if present; otherwise the identical a5251f2 runs a
        # full suite run produced (same code, same seeds, deterministic engine).
        roots = [os.path.join(a.out, "baseline_record", "runs")]
        if not os.path.isdir(roots[0]):
            roots = [os.path.join(a.out, "runs", d) for d in ("timed_a5251f2", "swept_a5251f2")]
        raws = [os.path.join(dp, "raw.json") for root in roots for dp, _dn, fn in os.walk(root) if "raw.json" in fn]
        with ProcessPoolExecutor(a.jobs) as ex:
            evs = list(ex.map(_reeval, raws))
        write_baseline_json(evs)
        print("re-scored", len(evs), "baseline runs ->", BASELINE_JSON)
        return 0
    if a.record_baseline:
        items = [(impl, c, s) for impl in (BASE, f"swept@{BASELINE_SHA}") for c, _ in SC.gallery_cases()
                 for s in SC.REGRESSION_SEEDS + SC.HELDOUT_SEEDS]
        items += [(impl, c, s) for impl in (BASE, f"swept@{BASELINE_SHA}") for c in SC.sweep_cases()
                  for s in SC.REGRESSION_SEEDS + SC.HELDOUT_SEEDS
                  if c not in dict(SC.gallery_cases())]
        evs = run_many(items, os.path.join(a.out, "baseline_record"), a.jobs)
        write_baseline_json(evs)
        print("wrote", BASELINE_JSON, len(evs), "runs")
        return 0
    os.makedirs(a.out, exist_ok=True)
    gallery_flow(a.out, impls, a.jobs, a.full, a.reuse_runs, a.final)
    if not a.no_open:
        webbrowser.open("file://" + os.path.join(os.path.abspath(a.out), "index.html"))
    return 0


def timing_pass(out: str, jobs: int) -> Dict[str, Any]:
    """Planning time measured with the REAL clock (the decision runs on
    frozen clocks are deterministic and say nothing about speed).  Runs one
    at a time per worker; the numbers are for this machine, not a Jetson."""
    import platform
    cases = [c for c, _ in SC.gallery_cases()]
    jobs = max(1, min(jobs, 2))   # fewer workers: less CPU contention in the measurement
    with ProcessPoolExecutor(jobs) as ex:
        evs = list(ex.map(job, [("current", c, SC.REGRESSION_SEEDS[0], os.path.join(out, "timing"), False, 1, True)
                                for c in cases]))
    rows, all_ms, misses, cycles = [], [], 0, 0
    for e in evs:
        if e.get("outcome") == "crashed":
            rows.append({"case": e["case"], "crashed": True})
            continue
        raw = json.load(open(os.path.join(e["dir"], "raw.json")))
        p = raw.get("planning") or {}
        rows.append({"case": e["case"], "p50_ms": p.get("cycle_plan_ms_p50"), "p95_ms": p.get("cycle_plan_ms_p95"),
                     "max_ms": p.get("cycle_plan_ms_max"), "planning_cycles": p.get("planning_cycles"),
                     "deadline_misses": p.get("deadline_misses"), "deadline_s": p.get("deadline_s")})
        misses += p.get("deadline_misses") or 0
        cycles += p.get("planning_cycles") or 0
        if p.get("cycle_plan_ms_max") is not None:
            all_ms.append(p["cycle_plan_ms_max"])
    res = {"label": "REAL-CLOCK planning pass on the machine that ran this suite (NOT a Jetson; UNVERIFIED for "
                    "the robot)", "platform": {"machine": platform.machine(), "cpus": os.cpu_count(),
                                                "python": platform.python_version(), "workers": jobs},
           "seed": SC.REGRESSION_SEEDS[0], "cases": rows, "planning_cycles": cycles, "deadline_misses": misses,
           "worst_cycle_ms": max(all_ms) if all_ms else None}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "timing.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(f"timing: {cycles} planning cycles, {misses} deadline misses, worst {res['worst_cycle_ms']} ms "
          f"({res['platform']}) -> {os.path.join(out, 'timing.json')}")
    return res


def _reeval(raw_path: str) -> Dict[str, Any]:
    with open(raw_path, encoding="utf-8") as fh:
        ev = evaluate(json.load(fh))
    ev["dir"] = os.path.dirname(raw_path)
    return ev


def write_baseline_json(evs: List[Dict[str, Any]]) -> None:
    if True:
        os.makedirs(os.path.dirname(BASELINE_JSON), exist_ok=True)
        keep = ["case", "seed", "impl", "outcome", "passed", "contacts", "contact_details", "min_clearance_m", "done_at_s", "stopped_s",
                "stop_class_s", "stopped_by_cause_s", "longest_avoidable_stop_s", "route_switches", "target_switches",
                "id_swaps", "merges", "false_velocity", "pickups", "scores", "t_first_pickup_s", "t_first_score_s",
                "pred_err_m", "planning", "checks", "blind_side", "trap", "sporadic", "degraded"]
        with open(BASELINE_JSON, "w", encoding="utf-8") as fh:
            json.dump({"baseline": BASELINE_SHA, "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "platform": f"{platform.machine()}, {os.cpu_count()} CPUs, Python {platform.python_version()}",
                       "note": ("SIMULATION metrics of the a5251f2 code. The runs were recorded BEFORE any behaviour "
                                "change in this suite; the metrics are (re-)scored by tools/stress/evaluate.py."),
                       "runs": sorted(({k: e.get(k) for k in keep} for e in evs),
                                      key=lambda r: (r["impl"], r["case"], r["seed"]))},
                      fh, indent=1, default=str)


if __name__ == "__main__":
    sys.exit(main())
