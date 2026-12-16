# Evaluation-only analysis script (Phase 3 report 3.4 / 3.6). Reads simulation truth.
"""EVALUATION ONLY: is a goal_blocked candidate actually near a real robot?
Joins decision snapshots (cycle) to trial rows (heartbeat)."""
import json, glob, sys, collections, math
d = sys.argv[1]; need = float(sys.argv[2]); trad = float(sys.argv[3])  # need: our radius+margin; trad: true robot radius
res = collections.Counter(); dist = collections.defaultdict(list)
for tf in glob.glob(d + '/live-*/*/trial.json'):
    rows = {r.get('heartbeat'): r for r in json.load(open(tf))['rows'] if r.get('heartbeat') is not None}
    for f in glob.glob(tf.replace('trial.json', 'decisions/*.jsonl')):
        for line in open(f):
            s = json.loads(line); nav = s.get('navigation') or {}
            cands = nav.get('candidates')
            if not cands or nav.get('selected'): continue
            r = rows.get(s.get('cycle'))
            if not r or not r.get('robots'): continue
            rb = r['robots']; truth = [(rb[i], rb[i+1]) for i in range(0, len(rb), 4)]
            obs = nav.get('obstacles') or []
            for c in cands:
                if not (c.get('rejected') or '').endswith('goal_blocked'): continue
                cx, cy = float(c['x']), float(c['y'])
                cov = {o['kind'] for o in obs if math.hypot(o['x']-cx, o['y']-cy) - o['radius_m'] < need}
                cls = 'observed' if 'observed' in cov else ('stale/predicted only' if cov else 'static/none')
                g = min(math.hypot(x-cx, y-cy) for x, y in truth) - trad
                real = g < need
                res[(cls, real)] += 1; dist[cls].append(g)
for k, v in sorted(res.items()): print(k, v)
for k, v in dist.items():
    v.sort(); print(k, 'true gap p10/p50/p90', round(v[len(v)//10],2), round(v[len(v)//2],2), round(v[9*len(v)//10],2))
