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
IMPLS = {
    "current": {"root": None, "mode": None},
    f"timed@{BASELINE_SHA}": {"root": BASELINE_ROOT, "mode": None},
    f"swept@{BASELINE_SHA}": {"root": BASELINE_ROOT, "mode": "swept"},
}
BASE = f"timed@{BASELINE_SHA}"
BASELINE_JSON = os.path.join(ROOT, "benchmarks", f"stress_baseline_{BASELINE_SHA}.json")


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def ensure_baseline() -> None:
    if os.path.isdir(os.path.join(BASELINE_ROOT, "frc_perception")):
        return
    print(f"creating a read-only worktree of {BASELINE_SHA} at {BASELINE_ROOT}")
    subprocess.run(["git", "-C", ROOT, "worktree", "add", "--detach", BASELINE_ROOT, BASELINE_SHA], check=True)


def run_dir(out: str, impl: str, case: str, seed: int) -> str:
    return os.path.join(out, "runs", slug(impl), f"{slug(case)}@s{seed}")


def job(args: Tuple[str, str, int, str, bool]) -> Dict[str, Any]:
    """Worker: run the engine in a subprocess (so each implementation imports
    its own frc_perception), then evaluate with THIS checkout's evaluator."""
    impl, case, seed, out, reuse = args
    d = run_dir(out, impl, case, seed)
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


def write_compare(out: str, case: str, seed: int, left: Dict[str, Any], right: Dict[str, Any]) -> str:
    with open(os.path.join(HERE, "compare.html"), encoding="utf-8") as fh:
        page = fh.read()
    cdir = os.path.join(out, "compare")
    os.makedirs(cdir, exist_ok=True)
    sc = SC.build(case, seed)
    cfg = {"title": sc.title, "case": case, "seed": seed, "description": sc.description,
           "left": {"label": left["impl"], "src": rel(os.path.join(left["dir"], "replay.html"), cdir),
                    "events": left.get("events", []), "end": left.get("done_at_s")},
           "right": {"label": right["impl"], "src": rel(os.path.join(right["dir"], "replay.html"), cdir),
                     "events": right.get("events", []), "end": right.get("done_at_s")}}
    data = json.dumps(cfg).replace("</", "<\\/")
    page = page.replace('<script id="cfg" type="application/json">null</script>',
                        f'<script id="cfg" type="application/json">{data}</script>')
    path = os.path.join(cdir, f"{slug(case)}@s{seed}.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(page)
    return path


def rerun_cmd(case: str, seed: int, impl: str = "current") -> str:
    return f"python -m tools.stress.suite --case '{case}' --seed {seed}" + ("" if impl == "current" else f" --impl '{impl}'") + " --open"


def gallery_page(out: str, results: Dict[str, Any]) -> str:
    E = html.escape
    cards = []
    for g in results["gallery"]:
        cur, base, sw = g["runs"].get("current"), g["runs"].get(BASE), g["runs"].get(f"swept@{BASELINE_SHA}")
        def link(ev, label, view="drive"):
            if not ev or not ev.get("replay"):
                return ""
            return f'<a class="btn" href="{E(rel(ev["replay"], out))}#view={view}">{label}</a>'
        def stat(ev):
            if not ev:
                return "<td>–</td>" * 5
            if ev.get("outcome") == "crashed":
                return "<td colspan=5 class=bad>crashed</td>"
            res = "<span class=ok>pass</span>" if ev["passed"] else "<span class=bad>FAIL</span>"
            t = ev.get("done_at_s")
            return (f"<td>{res}</td><td>{'' if ev['contacts'] == 0 else '<b class=bad>' + str(ev['contacts']) + '</b>'}"
                    f"{'0' if ev['contacts'] == 0 else ''}</td><td>{_fmt(ev['min_clearance_m'])}</td>"
                    f"<td>{_fmt(ev['stopped_s'])}<span class=muted> / {_fmt((ev.get('stop_class_s') or {}).get('avoidable'))}</span></td>"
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
        thumb = g.get("thumb")
        cmp_link = f'<a class="btn primary" href="{E(rel(g["compare"], out))}">Compare with {E(BASE)}</a>' if g.get("compare") else ""
        cards.append(f"""
<div class="card {'failcard' if cur and not cur.get('passed') else ''}" id="{E(slug(g['case']))}">
  <a href="{E(rel(cur['replay'], out)) if cur and cur.get('replay') else '#'}"><img src="{E(rel(thumb, out)) if thumb else ''}" alt="thumbnail from the actual replay" loading="lazy"></a>
  <div class="body">
    <div class="fam">{E(g['family'])} · seed {g['seed']}</div>
    <h3>{E(g['title'])}</h3>
    <p>{E(g['description'])}</p>
    <table><tr><th></th><th>result</th><th>contacts</th><th>min clear (m)</th><th>stopped / avoidable (s)</th><th>done at (s)</th></tr>
      <tr><td>current</td>{stat(cur)}</tr><tr><td>{E(BASE)}</td>{stat(base)}</tr><tr><td class=muted>swept@{BASELINE_SHA}</td>{stat(sw)}</tr></table>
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
th{{color:#6b727c;font-weight:500}} .ok{{color:#1f7a45}} .bad{{color:#c0392b}} .muted{{color:#8a919a}}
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
def gallery_flow(out: str, impls: List[str], jobs: int, full: bool, reuse: bool = False) -> Dict[str, Any]:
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

    # gallery replays + three-futures divergence
    gallery = []
    replays: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
    for case in gcases:
        sc = SC.build(case, gseed)
        g = {"case": case, "seed": gseed, "family": sc.family, "title": sc.title, "description": sc.description, "runs": {}}
        extra: Dict[str, List[Dict[str, Any]]] = {}
        if sc.family == "three_futures":
            g["divergence"] = {}
            for other in ("clears", "brakes", "reverses"):
                oc = f"three_futures:{other}"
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
                if impl in ("current", BASE) or not ev.get("passed", True):
                    replays.append((ev, extra.get(impl, [])))
        gallery.append(g)
    print(f"building {len(replays)} replays ...")
    with ThreadPoolExecutor(jobs) as ex:
        for ev, path in zip([r[0] for r in replays], ex.map(lambda r: build_replay(*r), replays)):
            ev["replay"] = path
    for g in gallery:
        cur, base = g["runs"].get("current"), g["runs"].get(BASE)
        if cur and base and cur.get("replay") and base.get("replay"):
            g["compare"] = write_compare(out, g["case"], g["seed"], base, cur)
        if g["family"] == "terrain":
            g["terrain_plot"] = terrain_svg({k: v for k, v in g["runs"].items() if k in ("current", BASE)})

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
               "gallery": gallery, "highlights": hl, "summary": summary,
               "runs": [{k: v for k, v in e.items() if k not in ("events",)} for e in evs]}
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1, default=str)
    page = gallery_page(out, results)
    print(f"gallery: {page}")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "stress_output"))
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2))))
    ap.add_argument("--impls", default=",".join(IMPLS))
    ap.add_argument("--full", action="store_true", help="also run the behaviour/geometry sweeps")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--reuse-runs", action="store_true",
                    help="re-score existing raw.json runs instead of simulating again (rebuilds replays/gallery only)")
    ap.add_argument("--open", action="store_true", help="(single case) open the replay")
    ap.add_argument("--case")
    ap.add_argument("--seed", type=int, default=SC.REGRESSION_SEEDS[0])
    ap.add_argument("--impl", default="current")
    ap.add_argument("--record-baseline", action="store_true")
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
    gallery_flow(a.out, impls, a.jobs, a.full, a.reuse_runs)
    if not a.no_open:
        webbrowser.open("file://" + os.path.join(os.path.abspath(a.out), "index.html"))
    return 0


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
