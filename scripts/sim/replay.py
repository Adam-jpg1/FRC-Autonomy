"""Join desktop telemetry to the inspector after control has stopped."""
import argparse
import base64
import bisect
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.inspector.build import load_run, write_replay


def groups(values, n):
    return [values[i:i+n] for i in range(0, len(values)-n+1, n)]


def sampled(rows):
    # Legacy and explicitly unlogged trials have no shared clock. Never
    # substitute an endpoint or claim these samples are planner decisions.
    snaps = []
    for i, r in enumerate(rows):
        p = r.get("estimate")
        pose = dict(valid=bool(p))
        if p:
            pose.update(x=p[0], y=p[1], theta=p[2], source="NT")
        snaps.append(dict(schema="frc-decision/2", run_id="sampled", cycle=i, t=r["t"],
                          pose=pose, navigation={}, tracks=[], sampled=True))
    return dict(header=dict(schema="frc-decision-header/1", run_id="sampled",
                            own_robot=dict(radius_m=.601, drive_profile="holonomic")), snapshots=snaps)


def _attach_fixture_reference(folder, run, rows):
    """Execution fixtures: the intended trajectory r(t) is the Jetson's plan.

    Each sampled cycle gets the next 1.5 s of r(t), sampled on the same
    physics-tick clock the fixture used, as the path the follower tracked.
    Never applied to collection runs (they record their own follower path).
    """
    fixture, command = folder / "fixture.jsonl", folder / "command.json"
    if not fixture.exists() or not command.exists():
        return
    argv = json.loads(command.read_text())
    case = argv[argv.index("--motion") + 1] if "--motion" in argv else ""
    if not case.startswith("traj:"):
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import trajectory_fixtures as T
    case = case[5:]
    with fixture.open() as stream:
        origin = json.loads(next(stream))["origin"]
    run["header"]["execution"] = argv[argv.index("--execution") + 1] if "--execution" in argv else "endpoint"
    run["header"]["fixture"] = dict(case=case, origin_tick=origin, duration_s=T.duration(case))
    if not all(s.get("sampled") for s in run["snapshots"]):
        return
    for s, r in zip(run["snapshots"], rows):
        if not isinstance(r.get("ticks"), int):
            continue
        t0 = .004 * (r["ticks"] - origin)
        if t0 < 0 or t0 > T.duration(case):
            continue
        path = [list(T.pose(case, t0 + k * .05)[:2]) for k in range(31)]
        s["navigation"]["follower"] = dict(path=path, source="fixture r(t)", t=t0)


def execution_of(folder):
    """The execution architecture a trial ran with (command.json --execution)."""
    command = folder / "command.json"
    try:
        argv = json.loads(command.read_text())
    except (OSError, ValueError):
        return "unknown"
    return argv[argv.index("--execution") + 1] if "--execution" in argv else "endpoint"


def annotate(path):
    trial = json.loads(path.read_text())
    rows = trial["rows"]
    start = trial["metrics"].get("start_monotonic_s")
    logs = path.parent / "decisions"
    if not rows:
        raise ValueError("No physics samples")
    if start is not None and (any(logs.glob("decisions-*.jsonl")) or any(logs.glob("decisions-*.jsonl.gz"))):
        run = load_run(str(logs))
        run["snapshots"] = [s for s in run["snapshots"] if 0 <= s["t"]-start <= rows[-1]["t"]]
        if not run["snapshots"]:
            raise ValueError("No decision timestamps overlap physics")
    else:
        run, start = sampled(rows), 0
    times = [r["t"] for r in rows]
    ticks = [r.get("ticks") for r in rows]
    if all(isinstance(v, int) for v in ticks) and ticks[-1] > ticks[0] and all(
            b >= a for a, b in zip(ticks, ticks[1:])):
        run["header"]["clock_samples"] = [[t, .004*(tick-ticks[0])] for t,tick in zip(times,ticks)]
    # Join one command to its own proposal by decision ID. Never use the latest
    # heartbeat for a request left in the NT delivery queue.
    stages = {a[0]:a for r in rows for a in r.get("stages",[]) if len(a)>=10}
    last_event = None
    fuel, events = [], []
    for i, r in enumerate(rows):
        if r.get("references"):
            request = r["references"][-1]
            r["executed_reference"] = request
            r["issued_motion"] = stages.get(request[0])
        if r["fuel"] is not None:
            fuel = groups(r["fuel"], 3)
        r["pieces"] = fuel
        for lifecycle in r.get("lifecycle", []):
            last_event = lifecycle
            labels = ["", "First command", "Replaced", "Retry", "Arrived", "Ended short", "Interrupted", "New after completion", "In-place correction"]
            events.append(dict(t=r["t"], kind="command", label=labels[int(lifecycle[2])]))
        if last_event:
            r["last_event"] = last_event
        if i:
            prev = rows[i-1]
            dt = r["t"] - prev["t"]
            if 0 < dt < .1 and r["speeds"] and prev["speeds"]:
                r["body_speed_derivative"] = [(b-a)/dt for a,b in zip(prev["speeds"],r["speeds"])]
            for key in ("collected", "mode", "state", "intake", "valid"):
                if r[key] != prev[key]:
                    events.append(dict(t=r["t"], kind=key, label=f"{key} · {r[key]}"))
    for s in run["snapshots"]:
        t = s["t"] - start
        j = bisect.bisect_right(times, t)-1
        if j < 0 or t-times[j] > .1:
            continue
        r = rows[j]
        s["physics"] = {k:v for k,v in r.items() if k not in ("pieces","fuel","robots","truth")}
        s["physics"]["sample_age_s"] = t-times[j]
        s["sim"] = dict(routine="MapleSim", rover=r["truth"], fuel=r["pieces"],
                        robots=groups(r["robots"],4))
        reason = s["navigation"].get("replan_reason")
        if reason and reason != "no_plan":
            events.append(dict(t=t, kind="replan", label=str(reason)))
    # Contact incidents from simulation truth: EVALUATION ONLY (hindsight).
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from contact_metrics import contact_incidents
    for inc in contact_incidents(rows):
        events.append(dict(t=inc["t_start"], kind="contact",
                           label=(f"contact ({inc['class'].replace('_', ' ')}, {inc['initiator']}) "
                                  f"{inc['duration_s']:.1f} s, {inc['severity']} · truth, evaluation only")))
    run["header"]["execution"] = execution_of(path.parent)
    _attach_fixture_reference(path.parent, run, rows)
    events.sort(key=lambda e:e["t"])
    trial["metrics"]["recorded_cycles"] = sum(not s.get("sampled") for s in run["snapshots"])
    trial["metrics"]["cycle_gaps"] = sum(max(0,b["cycle"]-a["cycle"]-1)
        for a,b in zip(run["snapshots"],run["snapshots"][1:]))
    run["header"].update(physics=True, origin=start, stress=dict(events=events))
    return run, trial["metrics"], events


def compare(before, after, *, portable=False, physics=False, labels=("Reviewed", "Current")):
    def pane(folder, label):
        path = folder / "replay.html"
        data = dict(label=label, events=json.loads((folder/"events.json").read_text()))
        if physics:
            rows = json.loads((folder/"trial.json").read_text())["rows"]
            ticks = [r["ticks"] for r in rows]
            if ticks[-1] <= ticks[0] or any(b<a for a,b in zip(ticks,ticks[1:])):
                raise ValueError("Comparison requires a monotonic physics clock")
            data["clock"] = [[r["t"],.004*(r["ticks"]-ticks[0])] for r in rows]
            data["end"] = data["clock"][-1][1]
            data["role"] = folder.name
        if portable:
            data["html64"] = base64.b64encode(path.read_bytes()).decode("ascii")
        else:
            data["src"] = os.path.relpath(path, after)
        return data
    a,b = [json.loads((f/"trial.json").read_text())["metrics"] for f in (before,after)]
    for key in ("seed", "fixture", "camera_seed", "start", "actors", "station", "sensor", "stimulus"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Comparison requires matching {key}")
    cfg = dict(title="REBUILT · "+a["fixture"], seed=a["seed"], description="MapleSim seconds" if physics else "Elapsed from assist request",
               left=pane(before,labels[0]),right=pane(after,labels[1]))
    page = (ROOT/"tools/stress/compare.html").read_text()
    marker = '<script id="cfg" type="application/json">'
    name = "portable.html" if portable else "comparison.html"
    (after/name).write_text(page.replace(marker+"null",marker+json.dumps(cfg).replace("</","<\\/")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trial",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--compare",type=Path)
    parser.add_argument("--portable", action="store_true", help="also embed both replays in portable.html")
    parser.add_argument("--physics-compare", action="store_true")
    parser.add_argument("--labels", default="Reviewed,Current", help="pane names: BEFORE,AFTER")
    args = parser.parse_args()
    if args.portable and not args.compare:
        parser.error("--portable requires --compare")
    run, metrics, events = annotate(args.trial)
    write_replay(run, str(args.out), len(run["snapshots"]))
    for name,data in (("metrics",metrics),("events",events)):
        (args.out.parent/(name+".json")).write_text(json.dumps(data,indent=2))
    if args.compare:
        labels = tuple(args.labels.split(",", 1))
        compare(args.compare,args.out.parent,physics=args.physics_compare,labels=labels)
        if args.portable:
            compare(args.compare, args.out.parent, portable=True,physics=args.physics_compare,labels=labels)


if __name__ == "__main__":
    main()
