"""Offline feasibility screen for velocity and short-segment interfaces.

No publishers. Only recorded decision-time field velocities are extrapolated.
These are necessary conditions and mismatch measurements, never pickup estimates.
"""

import argparse
import math
from pathlib import Path

from execution_report import distribution, read


def screen(trial):
    by_beat = {
        v[0]: v for row in trial["rows"] for v in row.get("stages", []) if len(v) >= 10
    }
    accepted = {a[0] for row in trial["rows"] for a in row.get("references", [])}
    valid = sorted(
        (v for k, v in by_beat.items() if k in accepted and v[7]), key=lambda v: v[1]
    )
    dv, da, tip, err, dyaw = [], [], [], [], []
    horizon = 0.1
    for i, v in enumerate(valid):
        x, y, w = v[4:7]
        tip.append(math.hypot(x, y) + abs(w) * math.hypot(11.25, 11) * 0.0254)
        if i and v[0] == valid[i - 1][0] + 1:
            prev = valid[i - 1]
            dt = v[1] - prev[1]
            if 0 < dt < 0.1:
                dv.append(math.hypot(x - prev[4], y - prev[5]) / dt)
                da.append(abs(w - prev[6]) / dt)
        # Segment of three knots at 0/50/100 ms with current velocity.
        # Compare with integrated subsequent intent only on contiguous decisions.
        dx = dy = dtheta = 0.0
        for a, b in zip(valid[i : i + 6], valid[i + 1 : i + 7]):
            if b[0] != a[0] + 1 or not 0 < b[1] - a[1] < 0.075:
                break
            dt = min(b[1] - v[1], horizon) - (a[1] - v[1])
            dx += dt * a[4]
            dy += dt * a[5]
            dtheta += dt * a[6]
            if b[1] - v[1] >= horizon:
                err.append(math.hypot(dx - x * horizon, dy - y * horizon))
                dyaw.append(math.degrees(abs(dtheta - w * horizon)))
                break
    return dict(
        field_references=len(valid),
        linear_step_mps2=distribution(dv),
        angular_step_radps2=distribution(da),
        over_4_5=sum(a > 4.5 for a in dv),
        over_720_deg=sum(a > math.radians(720) for a in da),
        module_upper_bound_mps=distribution(tip),
        extrapolated_100ms_error_m=distribution(err),
        extrapolated_100ms_error_deg=distribution(dyaw),
    )


if __name__ == "__main__":
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", nargs="+", type=Path)
    print(
        json.dumps({f.name: screen(read(f)) for f in p.parse_args().trials}, indent=2)
    )
