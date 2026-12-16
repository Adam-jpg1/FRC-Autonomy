"""Split the visibility-capped frames of live trials into start-from-rest and later frames.

Usage: visibility_cap_split.py TRIAL_DIR [TRIAL_DIR ...]  (each with replay.html).
Counts replay frames in which the unseen-space speed cap lowered the sent motion,
the leading block from rest, and later frames whose travel was >35 deg off the nose.
"""
import re,sys,json,math
print('trial frames capped startup_block later outside_fov')
for d in sys.argv[1:]:
    h=open(d+'/replay.html').read()
    parts=h.split('"proposal":')[:-1]
    flags=[];side=0
    for p in parts:
        tail=p[-3000:]
        k=tail.rfind('"visibility":{"cap_mps"'); j=tail.rfind('"motion":')
        lim = k>j and k>=0
        if lim:
            v=json.loads(re.match(r'"visibility":(\{[^{}]*\})',tail[k:]).group(1))
            a=abs(float(re.search(r'\(([-+0-9]+) deg',v['reason']).group(1)))
            side+= a>35
        flags.append(lim)
    start=0
    while start<len(flags) and flags[start]: start+=1
    print(d.split('/')[-2], len(flags), sum(flags), start, sum(flags)-start, side)
