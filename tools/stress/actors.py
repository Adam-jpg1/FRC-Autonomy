"""Scripted ground-truth motion for other robots (SIMULATION; evaluation only).

Nothing here imports the autonomy code.  An actor's whole trajectory is
computed up front from its script, so every implementation under test sees
the SAME robot motion, whatever our rover does.

A script is a list of velocity commands ``(duration_s, vx, vy)``.  The actor
moves toward each commanded velocity with a bounded acceleration
(``a_max``, default 3 m/s^2, roughly what an FRC drivetrain can do on carpet),
so braking, reversals, feints and direction changes are all physically
achievable.  ``("hold", d)`` keeps the current velocity; ``("park", d)``
brakes to zero and waits.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

DT = 0.01


@dataclass
class Actor:
    name: str
    start: Tuple[float, float]
    script: Sequence[tuple] = ()
    radius_m: float = 0.35
    a_max: float = 3.0
    #: ground-truth role, for the evaluation layer only (a mono camera cannot see it)
    role: str = "unknown"
    #: collects fuel pieces it drives over (a teammate or opponent intaking)
    collects_fuel: bool = False
    #: range scale applied to its detections (apparent bumper size error): 1.0 = none
    range_scale: float = 1.0
    t_end: float = 120.0
    _t: List[float] = field(default_factory=list, repr=False)
    _p: List[Tuple[float, float, float, float]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._integrate()

    def _integrate(self) -> None:
        x, y = self.start
        vx = vy = 0.0
        t = 0.0
        self._t, self._p = [0.0], [(x, y, 0.0, 0.0)]
        for cmd in list(self.script) + [("park", self.t_end)]:
            if cmd[0] == "park":
                dur, tvx, tvy = cmd[1], 0.0, 0.0
            elif cmd[0] == "hold":
                dur, tvx, tvy = cmd[1], vx, vy
            else:
                dur, tvx, tvy = cmd
            end = t + dur
            while t < end - 1e-9 and t < self.t_end:
                dvx, dvy = tvx - vx, tvy - vy
                n = math.hypot(dvx, dvy)
                lim = self.a_max * DT
                if n > lim:
                    dvx, dvy = dvx * lim / n, dvy * lim / n
                vx += dvx
                vy += dvy
                x += vx * DT
                y += vy * DT
                t += DT
                self._t.append(t)
                self._p.append((x, y, vx, vy))
            if t >= self.t_end:
                break

    def state(self, t: float) -> Tuple[float, float, float, float]:
        """(x, y, vx, vy) at scenario time t (s since start)."""
        if t <= 0:
            return self._p[0]
        i = bisect_right(self._t, t) - 1
        if i >= len(self._p) - 1:
            return self._p[-1]
        t0, t1 = self._t[i], self._t[i + 1]
        u = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        a, b = self._p[i], self._p[i + 1]
        return tuple(a[k] + (b[k] - a[k]) * u for k in range(4))  # type: ignore[return-value]

    def pos(self, t: float) -> Tuple[float, float]:
        s = self.state(t)
        return s[0], s[1]


def drive_to(points: Sequence[Tuple[float, float]], speed: float, start: Tuple[float, float],
             a_max: float = 3.0, settle: bool = True) -> List[tuple]:
    """Velocity commands that drive through ``points`` at ``speed``.

    Durations ignore the short acceleration ramps (a few cm at these speeds);
    ``settle`` parks at the end.
    """
    out: List[tuple] = []
    x, y = start
    for px, py in points:
        d = math.hypot(px - x, py - y)
        if d < 1e-6:
            continue
        out.append((d / speed, (px - x) / d * speed, (py - y) / d * speed))
        x, y = px, py
    if settle:
        out.append(("park", 0.4))
    return out


def sporadic_script(seed: int, box: Tuple[float, float, float, float], start: Tuple[float, float],
                    duration: float = 40.0, vmax: float = 1.2, a_max: float = 3.0) -> List[tuple]:
    """A seeded erratic driver inside ``box`` = (x0, y0, x1, y1).

    Actions: cruise, hard brake, pause, reversal, feint (a short move one way,
    then the other) and direction change.  Speeds and accelerations stay
    within what a robot can do.  The planner never sees this script: only
    camera-visible observations of the result.
    """
    rng = random.Random(f"sporadic:{seed}")
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    out: List[tuple] = []
    t = 0.0
    x, y = start
    vx = vy = 0.0
    heading = rng.uniform(-math.pi, math.pi)
    while t < duration:
        action = rng.choices(["cruise", "brake", "pause", "reverse", "feint", "turn"],
                             weights=[4, 2, 1.5, 2, 1.5, 2])[0]
        speed = rng.uniform(0.3, vmax)
        if action == "cruise":
            cmd = [(rng.uniform(0.5, 1.5), speed * math.cos(heading), speed * math.sin(heading))]
        elif action == "brake":
            cmd = [(max(0.2, math.hypot(vx, vy) / a_max + 0.05), 0.0, 0.0)]
        elif action == "pause":
            cmd = [(rng.uniform(0.3, 1.0), 0.0, 0.0)]
        elif action == "reverse":
            heading += math.pi
            cmd = [(rng.uniform(0.5, 1.2), speed * math.cos(heading), speed * math.sin(heading))]
        elif action == "feint":
            a = heading + rng.choice([-1, 1]) * math.pi / 2
            cmd = [(0.35, 0.8 * math.cos(a), 0.8 * math.sin(a)),
                   (0.6, 0.8 * math.cos(a + math.pi), 0.8 * math.sin(a + math.pi))]
            heading = a + math.pi
        else:
            heading += rng.choice([-1, 1]) * rng.uniform(math.pi / 3, 2 * math.pi / 3)
            cmd = [(rng.uniform(0.5, 1.2), speed * math.cos(heading), speed * math.sin(heading))]
        for dur, cvx, cvy in cmd:
            # keep inside the box: aim back toward the centre when the move would leave it
            nx, ny = x + cvx * dur, y + cvy * dur
            if not (x0 <= nx <= x1 and y0 <= ny <= y1):
                d = math.hypot(cx - x, cy - y) or 1.0
                s = math.hypot(cvx, cvy)
                cvx, cvy = (cx - x) / d * s, (cy - y) / d * s
                heading = math.atan2(cvy, cvx)
                nx, ny = x + cvx * dur, y + cvy * dur
            out.append((dur, cvx, cvy))
            x, y, vx, vy = nx, ny, cvx, cvy
            t += dur
    return out


def reachable_conflict(actor_state: Tuple[float, float, float, float], points: Sequence[Tuple[float, float, float]],
                       a_max: float, r_sum: float) -> Optional[float]:
    """Earliest time at which an actor that may do ANYTHING with acceleration
    <= ``a_max`` could touch our footprint at the timed positions ``points``
    [(t, x, y)].  Its reachable set after t is inside the disc centred on
    p0 + v0 t with radius a_max t^2 / 2 (a speed cap only shrinks it).
    Returns None when no conflict is reachable.  Evaluation only."""
    x, y, vx, vy = actor_state
    for t, px, py in points:
        if math.hypot(px - (x + vx * t), py - (y + vy * t)) - r_sum <= 0.5 * a_max * t * t:
            return t
    return None
