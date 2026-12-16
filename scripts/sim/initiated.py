# Evaluation-only analysis script (Phase 3 report 3.4 / 3.6). Reads simulation truth.
"""EVALUATION ONLY: list contacts we started, with our speed, theirs, and the
Jetson's view (track of that robot, proposal) at the nearest decision cycle."""
import json, glob, sys, math
sys.path.insert(0, __import__('os').path.dirname(__file__))
from contact_metrics import _groups, box_clearance, OWN_HALF, OTHER_HALF
tf = glob.glob(sys.argv[1] + '/motion-*/trial.json')[0]
rows = [r for r in json.load(open(tf))['rows'] if r.get('truth')]
snaps = {}
for f in glob.glob(tf.replace('trial.json', 'decisions/*.jsonl')):
    for line in open(f):
        s = json.loads(line); snaps[s.get('cycle')] = s
state = {}; prev = None; n = 0
for r in rows:
    x, y, h = r['truth'][:3]
    for i, (rx, ry, rh, _) in enumerate(_groups(r.get('robots') or [], 4)):
        c = box_clearance(x, y, h, OWN_HALF, rx, ry, rh, OTHER_HALF)
        was = state.get(i, False)
        if c < 0 and not was and prev:
            dt = r['t'] - prev['t']; pr = _groups(prev.get('robots') or [], 4)
            nx, ny = rx - x, ry - y; d = math.hypot(nx, ny) or 1; nx, ny = nx / d, ny / d
            ours = ((x - prev['truth'][0]) * nx + (y - prev['truth'][1]) * ny) / dt
            theirs = -((rx - pr[i][0]) * nx + (ry - pr[i][1]) * ny) / dt
            tv = (math.hypot(rx - pr[i][0], ry - pr[i][1]) / dt)
            if ours > theirs:
                n += 1
                s = snaps.get(r.get('heartbeat')) or {}
                trs = [t for t in s.get('tracks', []) if t.get('kind') == 'robot']
                near = min(trs, key=lambda t: math.hypot(t['x'] - rx, t['y'] - ry)) if trs else None
                prop = ((s.get('navigation') or {}).get('proposal') or {})
                print('t=%.1f ours %.2f theirs %.2f truth_speed %.2f | track %s' % (r['t'], ours, theirs, tv,
                      None if not near else (near['id'], round(math.hypot(near['x']-rx, near['y']-ry), 2), round(near['vx'], 2), round(near['vy'], 2), near.get('freshness'), round(near.get('age_s', 0), 2))),
                      '|', str(prop.get('reason'))[:90])
        state[i] = c < 0
    prev = r
print('initiated', n)
