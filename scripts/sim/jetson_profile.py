"""Read-only local process profiling for an existing perception process.

Usage: python scripts/sim/jetson_profile.py PID result.json --decisions LOG_DIR
This starts no NT client, robot control or camera. No power settings are changed.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from summarize import distribution


def capture(pid, seconds, interval):
    path = Path('/proc') / str(pid)
    hz = os.sysconf('SC_CLK_TCK')
    samples = []
    stats = None
    power = None
    if shutil.which('nvpmodel'):
        p = subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True, timeout=5)
        power = p.stdout if not p.returncode else None
    with tempfile.TemporaryFile(mode='w+') as log:
        if shutil.which('tegrastats'):
            stats = subprocess.Popen(['tegrastats', '--interval', str(round(interval*1000))],
                                     stdout=log, stderr=subprocess.DEVNULL)
        try:
            start = due = time.monotonic()
            while due-start <= seconds:
                time.sleep(max(0., due-time.monotonic()))
                now = time.monotonic()
                try:
                    fields = (path/'stat').read_text().rsplit(')',1)[1].split()
                    rss = int((path/'statm').read_text().split()[1])
                except FileNotFoundError:
                    if samples:
                        break
                    raise
                samples.append(dict(t=now, cpu_s=(int(fields[11])+int(fields[12]))/hz,
                                    rss_MiB=rss*os.sysconf('SC_PAGE_SIZE')/2**20,
                                    sampler_late_ms=(now-due)*1000))
                due += interval
                if due < now:
                    due = now + interval
        finally:
            if stats:
                stats.terminate()
                stats.wait(timeout=5)
        log.seek(0)
        return dict(samples=samples, power_mode=power, tegrastats=log.read().splitlines(),
                    cpu_core_pct=distribution([100*(b['cpu_s']-a['cpu_s'])/(b['t']-a['t'])
                        for a,b in zip(samples,samples[1:]) if b['t']>a['t']]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pid', type=int)
    parser.add_argument('out', type=Path)
    parser.add_argument('--seconds', type=float, default=60.)
    parser.add_argument('--interval', type=float, default=.25)
    parser.add_argument('--decisions', type=Path)
    args = parser.parse_args()
    if not .05 <= args.interval <= args.seconds <= 3600:
        parser.error('require 0.05 <= interval <= seconds <= 3600')
    data = capture(args.pid, args.seconds, args.interval)
    if args.decisions:
        start, end = data['samples'][0]['t'], data['samples'][-1]['t']
        stamps, timings = [], {}
        for path in args.decisions.glob('decisions-*.jsonl'):
            with path.open() as f:
                for line in f:
                    if not line.endswith('\n'):
                        continue
                    row = json.loads(line)
                    if start <= row.get('t',-1) <= end:
                        stamps.append(row['t'])
                        for k,v in row.get('timing',{}).items():
                            if k.endswith('_ms') and isinstance(v, (int,float)):
                                timings.setdefault(k,[]).append(v)
        stamps.sort()
        data['timings_ms'] = {k:distribution(v) for k,v in timings.items()}
        data['decision_interval_ms'] = distribution([1000*(b-a) for a,b in zip(stamps,stamps[1:])])
    with args.out.open('x') as f:
        json.dump(data, f, allow_nan=False)


if __name__ == '__main__':
    main()
