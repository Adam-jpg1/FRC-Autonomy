"""Offline analysis. Robot predictions matched to sampled actor truth only here."""
from pathlib import Path
import argparse
import bisect
import collections
import json
import math
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from frc_perception.swerve import module_peak
from frc_perception.collection import CollectionConfig
from collection_report import report
from summarize import distribution

HORIZONS = (.1, .25, .5, 1., 1.5, 2.)


def nearest(times, stamp):
    j = bisect.bisect_left(times, stamp)
    if j and (j == len(times) or stamp-times[j-1] < times[j]-stamp):
        j -= 1
    return j if j < len(times) and abs(times[j]-stamp) <= .06 else None


def prediction(rows, observations):
    """Gated nearest-center association at issue time, same actor index thereafter."""
    times = [row["t"] for row in rows]
    def positions(i):
        xy = rows[i]["robots"]
        return list(zip(xy[0::4], xy[1::4]))
    errors = collections.defaultdict(list)
    ids = {}
    switches = matches = total = 0
    track_changes = {}
    changes = 0
    for stamp, tracks in observations:
        j = nearest(times, stamp)
        if j is None:
            continue
        actors = positions(j)
        used = set()
        for t in sorted(tracks, key=lambda x: x["age_s"]):
            total += 1
            x, y = t["x"], t["y"]
            vx, vy = (t["vx"], t["vy"]) if t["velocity_valid"] else (0.,0.)
            age = min(t["age_s"], .75)
            x, y = x+vx*age, y+vy*age
            dist, k = min(((math.dist(pos, (x,y)), i) for i,pos in enumerate(actors)
                           if i not in used), default=(math.inf,None))
            if dist > 1.25:
                continue
            used.add(k)
            matches += 1
            switches += int(ids.get(t["id"], k) != k)
            ids[t["id"]] = k
            changes += int(track_changes.get(k,t["id"]) != t["id"])
            track_changes[k] = t["id"]
            errors["now"].append(dist)
            for h in HORIZONS:
                n = nearest(times, stamp+h)
                if n is None or k >= len(positions(n)):
                    continue
                end = positions(n)[k]
                errors[f"cv_{h}"].append(math.dist(end,(x+h*vx,y+h*vy)))
                errors[f"hold_{h}"].append(math.dist(end,(x,y)))
                if h == .1 and times[n] > times[j]:
                    actual = [(b-a)/(times[n]-times[j]) for a,b in zip(actors[k],end)]
                    errors["velocity_mps"].append(math.dist(actual,(vx,vy)))
    return dict(total=total, matches=matches, track_actor_switches=switches,
                actor_track_changes=changes,
                errors={k:dict(n=len(v),mean=statistics.mean(v),**distribution(v))
                        for k,v in errors.items()})


def analyze(folder):
    result = report(folder)
    raw = json.loads((folder/'trial.json').read_text())
    rows = raw['rows']
    if not rows or not result.get("seconds"):
        return result
    m = raw['metrics']
    duration = result["seconds"]
    cfg = CollectionConfig()
    time = collections.Counter()
    peaks, lateral, front, clearance = [], [], [], []
    events = []
    for r in rows:
        events.extend(r.get('lifecycle',[]))
        for x,y in zip(r['robots'][::4],r['robots'][1::4]):
            clearance.append(math.dist(r['truth'][:2],(x,y))-.43*math.sqrt(2)-math.hypot(.42,.43))
    for a,b in zip(rows,rows[1:]):
        dt = .004*(b["ticks"]-a["ticks"])
        if not b["speeds"] or not 0 < dt <= .2:
            continue
        vx,vy,w = b['speeds']
        moving = math.hypot(vx,vy) >= .1
        speed = module_peak(cfg,vx,vy,w)
        peaks.append(speed)
        lateral.append(abs(vy))
        front.append(vy+w*cfg.front)
        for label, active in (
            ("diagonal",abs(vy)>.25 and abs(vx)>.25),
            ("lateral",abs(vy)>.25 and abs(vx)<=.25),
            ("rotate_moving",moving and abs(w)>.25),
            ("spin",not moving and abs(w)>.25),
            ("near_module_limit",speed>.98*cfg.module_limit),
            ("bypass","Lateral bypass" in b["reason"]),
            ("inside_margin","start_in_collision" in b["reason"])):
            time[label] += dt*active
    requests = [q for row in rows for q in row.get("java_requests",[]) if len(q) == 6]
    if requests:
        result["request_summary"] = dict(
            samples=len(requests),
            veto=sum(q[5]>0 for q in requests),
            stopped_by_cap=sum(q[3]==0 and math.hypot(q[1],q[2])>.1 and not q[5] for q in requests),
            requested_mps=distribution([math.hypot(q[1],q[2]) for q in requests]),
            accepted_mps=distribution([math.hypot(q[1],q[2])*q[4] for q in requests]))
    starts = [e for e in events if e[2] in (1,2,3,7)]
    codes = collections.Counter(int(e[2]) for e in events)
    timings = collections.defaultdict(list)
    observed = []
    first = None
    previews = independent = bypass = 0
    for f in sorted((folder/'decisions').glob('*.jsonl')):
        for line in f.open():
            snap = json.loads(line)
            t = snap.get('t',0)-m['start_monotonic_s']
            if not 0<=t<=rows[-1]["t"]:
                continue
            tracks = snap.get("tracks",[])
            if first is None and any(k["kind"]!="robot" for k in tracks):
                first = t
            robots = [k for k in tracks if k["kind"]=="robot" and k["age_s"]<=.5]
            if robots:
                observed.append((t,robots))
            bypass += int((snap["navigation"].get("selected") or "").startswith("bypass:"))
            selected = ((snap['navigation'].get('collection') or {}).get('selected') or {})
            if 'travel_heading' in selected:
                previews += 1
                independent += int(abs(math.remainder(selected["heading"]-selected["travel_heading"], math.tau))>.035)
            for k,v in snap.get('timing',{}).items():
                if k.endswith('_ms') and isinstance(v,(float,int)):
                    timings[k].append(v)
    result.update(body_seconds=dict(time), lateral_abs=distribution(lateral),
                  lateral_mean=statistics.mean(lateral) if lateral else None,
                  lip_vy=distribution(front), module_demand=distribution(peaks),
                  min_disc_gap=min(clearance, default=None), first_track_host=first,
                  bypass_cycles=bypass, independent_cycles=independent, proposal_cycles=previews,
                  process_ms={k:distribution(v) for k,v in timings.items()},
                  lifecycle=dict(codes), start_rate=len(starts)/duration if starts else None,
                  path_starts=sum(e[-1]==0 for e in starts), short_starts=sum(e[-1]==1 for e in starts),
                  init_us=distribution([e[5] for e in starts]), prediction=prediction(rows,observed),
                  pieces_per_minute=result['collected']*60/duration)
    samples = folder/'resources.jsonl'
    if samples.exists():
        series = [json.loads(l) for l in samples.open()]
        if len(series)>1:
            result['rss_MiB']=distribution([i['rss_bytes']/2**20 for i in series])
            result['cpu_core_pct']=distribution([100*(b['cpu_s']-a['cpu_s'])/(b['t']-a['t'])
                for a,b in zip(series,series[1:]) if b['t']>a['t']])
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders',type=Path,nargs='+')
    print(json.dumps([analyze(f) for f in p.parse_args().folders], allow_nan=False))
