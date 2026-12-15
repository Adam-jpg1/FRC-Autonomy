"""Time-parameterized holonomic reference trajectories for execution tests.

Pure math (stdlib only). Every case starts at (8, 4, 0) in the blue-origin
field frame, stays inside x 6..10.5 m, y 1..7 m, and respects the robot
code's own envelope (3.5 m/s, 4.5 m/s^2, 540 deg/s). These are execution
stimuli independent of the collection strategy: the same reference r(t)
drives every execution arm, and tracking is scored against r(t).
"""

from __future__ import annotations

import math

START = (8.0, 4.0, 0.0)
_DT = 1e-3


def _ramp(t: float, distance: float, speed: float, accel: float) -> float:
    """Arc length of a trapezoidal profile covering ``distance`` (>= 0)."""
    ta = speed / accel
    da = 0.5 * accel * ta * ta
    if 2 * da > distance:  # triangular
        ta = math.sqrt(distance / accel)
        speed = accel * ta
        da = distance / 2
    cruise = (distance - 2 * da) / speed
    total = 2 * ta + cruise
    if t <= 0:
        return 0.0
    if t < ta:
        return 0.5 * accel * t * t
    if t < ta + cruise:
        return da + speed * (t - ta)
    if t < total:
        r = total - t
        return distance - 0.5 * accel * r * r
    return distance


def _strafe_fast(t):
    s = _ramp(t, 2.5, 2.5, 3.0)
    return 8.0, 4.0 + s, 0.0


def _slalom(t):
    """Continuous lateral correction while moving along +y (peak 3.6 m/s^2)."""
    s = _ramp(t, 2.5, 1.2, 2.0)
    return 8.0 + 0.25 * math.sin(2 * math.pi * s / 2.0), 4.0 + s, 0.0


def _rotate_translate(t):
    s = _ramp(t, 2.5, 2.0, 3.0)
    return 8.0, 4.0 + s, math.pi * s / 2.5


def _corridor(t):
    """Two adjacent parallel passes joined by a 0.5 m radius U-turn, constant heading."""
    leg, radius = 2.0, 0.5
    arc = math.pi * radius
    s = _ramp(t, 2 * leg + arc, 1.3, 3.0)
    if s <= leg:
        return 8.0, 4.0 + s, 0.0
    if s <= leg + arc:
        a = (s - leg) / radius
        return 8.0 + radius - radius * math.cos(a), 4.0 + leg + radius * math.sin(a), 0.0
    return 9.0, 4.0 + leg - (s - leg - arc), 0.0


def _diagonal_fast(t):
    s = _ramp(t, 2.5, 2.5, 3.0)
    return 8.0 + s * math.sqrt(0.5), 4.0 + s * math.sqrt(0.5), 0.0


def _stop_resume(t):
    first = _ramp(t, 1.0, 2.0, 3.0)
    second = _ramp(t - 2.0, 1.0, 2.0, 3.0)
    return 8.0 + first + second, 4.0, 0.0


CASES = {
    "strafe_fast": (_strafe_fast, 3.0),
    "slalom": (_slalom, 4.0),
    "rotate_translate": (_rotate_translate, 3.0),
    "corridor": (_corridor, 5.0),
    "diagonal_fast": (_diagonal_fast, 3.0),
    "stop_resume": (_stop_resume, 4.0),
}


def duration(case: str) -> float:
    return CASES[case][1]


def pose(case: str, t: float):
    fn, total = CASES[case]
    return fn(min(max(t, 0.0), total))


def sample(case: str, t: float):
    """(x, y, theta, vx, vy, omega): reference pose and field velocity at t."""
    x0, y0, h0 = pose(case, t - _DT)
    x1, y1, h1 = pose(case, t + _DT)
    x, y, h = pose(case, t)
    dh = math.atan2(math.sin(h1 - h0), math.cos(h1 - h0))
    return x, y, h, (x1 - x0) / (2 * _DT), (y1 - y0) / (2 * _DT), dh / (2 * _DT)


def follower(case: str, t: float, measured, kp: float = 2.0, k_theta: float = 3.0,
             max_speed: float = 3.5, max_omega: float = math.radians(540)):
    """The Jetson-side intent for the motion arm: feedforward plus correction."""
    x, y, h, vx, vy, w = sample(case, t)
    mx, my, mh = measured
    vx += kp * (x - mx)
    vy += kp * (y - my)
    speed = math.hypot(vx, vy)
    if speed > max_speed:
        vx, vy = vx * max_speed / speed, vy * max_speed / speed
    eh = math.atan2(math.sin(h - mh), math.cos(h - mh))
    w = max(-max_omega, min(max_omega, w + k_theta * eh))
    return vx, vy, w
