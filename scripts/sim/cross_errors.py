"""Score a single-actor inspector replay offline. Usage: cross_errors.py cross.html

Host seconds throughout. Truth positions are interpolated at sample receipt
times corrected for the replay join age. Transport delay remains. Velocities
are 100 ms centered differences. Each observed track update counts once.
Recorded predictions are scored separately per decision including stale tracks.
"""
import bisect
import json
import math
import sys
from pathlib import Path


def stats(errors):
    values = sorted(errors)
    return dict(n=len(values), **{
        label: values[round(q*(len(values)-1))] if values else None
        for label, q in [('p50', .5), ('p95', .95), ('max', 1)]})


def evaluate(rows):
    truth = {}
    for row in rows:
        if 'physics' not in row:
            continue
        actors = row['sim']['robots']
        if len(actors) != 1:
            raise ValueError('Requires exactly one simulated actor')
        t = row['t'] - row['physics']['sample_age_s']
        truth[t] = actors[0][:2]
    if len(truth) < 2:
        raise ValueError('Missing truth samples')
    times = sorted(truth)

    def at(t):
        if t in truth:
            return truth[t]
        i = bisect.bisect_left(times, t)
        if i == 0 or i == len(times):
            return None
        a, b = times[i-1:i+1]
        if b-a > .1:
            return None
        return [x+(y-x)*(t-a)/(b-a) for x, y in zip(truth[a], truth[b])]

    seen = set()
    position, observed, velocity = [], [], []
    forecasts = {'recent': {}, 'older': {}}
    for row in rows:
        for tr in row['tracks']:
            if tr['kind'] != 'robot':
                continue
            for h, x, y, _ in tr['uncertainty']:
                future = at(row['t']+h)
                if future is not None:
                    group = forecasts['recent' if tr['age_s'] <= .25 else 'older']
                    group.setdefault(str(h), []).append(math.dist((x, y), future))
            t = tr['last_seen']
            key = tr['id'], t
            center = at(t)
            if key in seen or center is None:
                continue
            seen.add(key)
            position.append(math.dist((tr['x'], tr['y']), center))
            point = tr.get('observed_x'), tr.get('observed_y')
            if None not in point:
                observed.append(math.dist(point, center))
            a, b = at(t-.05), at(t+.05)
            if tr['velocity_valid'] and a and b:
                velocity.append(math.dist((tr['vx'], tr['vy']),
                                          [(y-x)/.1 for x, y in zip(a, b)]))
    return dict(observation_m=stats(observed), filtered_m=stats(position),
                velocity_mps=stats(velocity), recorded_forecast_m={
                    k: {h: stats(v) for h, v in group.items()}
                    for k, group in forecasts.items()})


if __name__ == '__main__':
    page = Path(sys.argv[1]).read_text(encoding='utf-8')
    data = page.split('<script id="embedded" type="application/json">', 1)[1]
    print(json.dumps(evaluate(json.loads(data.split('</script>', 1)[0])['snapshots']), indent=2))
