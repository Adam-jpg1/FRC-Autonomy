"""Time-aware local motion planner for a holonomic robot (numpy only).

Replaces "stand still" with the most productive safe motion.  Every cycle it
samples field-frame velocity commands (directions x speeds, plus stopping),
rolls each one out from the current velocity under the acceleration limit,
and checks it against every robot track at the SAME future instants:

* Hard safety (mirrors the roboRIO veto, ``RobotTracks.blocked``): driving
  the command for the reaction time and then braking to rest must keep our
  footprint clear of every predicted robot footprint (radius + margin +
  prediction growth) and of mapped structures.  When we already start
  inside someone's margin, a command is allowed only if it never leaves
  less room than stopping would at the same instant -- backing or sliding
  away stays possible, driving deeper never is.
* Score (soft, over the full horizon): progress along a static cost-to-go
  field toward the selected target (true travel distance around
  structures, not a straight line), progress toward the other wanted
  targets, comfort clearance from robots and structures, staying near the
  previous choice (no dithering), and the observed-space speed cap.

The robot only holds when no sampled motion is both safe and at least as
good as holding, and the result says why.  Nothing here reads simulation
truth; inputs are the tracks the perception stack produced.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class RobotState:
    """A tracked robot as the planner sees it (field frame, SI units)."""
    x: float
    y: float
    vx: float
    vy: float
    radius_m: float
    age_s: float = 0.0          # time since the track was last observed
    moving: bool = False        # velocity is trusted (else treated as parked)
    track_id: int = -1


@dataclass
class TacticalLimits:
    max_speed_mps: float
    max_accel_mps2: float
    own_radius_m: float
    react_s: float = 0.2            # roboRIO veto: time before braking starts
    brake_mps2: float = 2.0         # roboRIO veto: assumed deceleration
    hard_margin_m: float = 0.10     # roboRIO veto: margin around our footprint
    #: Room kept (edge to edge, on top of prediction growth) while reacting
    #: and braking.  Never below hard_margin_m.  Defaults to the veto's.
    parked_margin_m: Optional[float] = None
    moving_margin_m: Optional[float] = None
    static_margin_m: float = 0.0
    growth_accel_mps2: float = 0.3  # roboRIO veto: unmodelled robot acceleration
    growth_rate_mps: float = 0.10   # extra uncertainty per second of prediction
    max_prediction_s: float = 2.0
    horizon_s: float = 1.2
    step_s: float = 0.05
    directions: int = 24
    speed_fracs: Tuple[float, ...] = (0.3, 0.55, 0.8, 1.0)
    comfort_robot_m: float = 0.45   # edge-to-edge room we like to keep from robots
    comfort_static_m: float = 0.25  # ... and from structures
    w_progress: float = 1.0
    w_secondary: float = 0.3
    w_comfort: float = 0.6
    w_change: float = 0.15
    w_keep: float = 0.08
    #: Reward for ending with more room when we start inside a robot's or a
    #: structure's margin (getting out is worth doing even without progress).
    w_escape: float = 1.0


@dataclass
class TacticalOption:
    ux: float
    uy: float
    speed: float
    safe: bool
    score: float
    progress_m: float
    min_robot_edge_m: float
    min_static_edge_m: float
    why_unsafe: str = ""
    end_edge_m: float = math.inf     # room at the end of the horizon (robots and structures)

    @property
    def deg(self) -> int:
        return int(round(math.degrees(math.atan2(self.uy, self.ux)))) % 360 if self.speed > 0 else -1


@dataclass
class TacticalChoice:
    vx: float
    vy: float
    speed: float
    option: Optional[TacticalOption]
    hold: bool
    why: str
    options: List[TacticalOption] = field(default_factory=list)
    hold_min_edge_m: float = math.inf


class CostToGo:
    """Travel distance to a goal on the planner grid, around static structures.

    Cells whose static clearance is below the robot radius (walls, mapped
    structures, team navgrid blocks) are impassable.  Computed with a
    vectorised 8-neighbour relaxation; cached per goal cell.
    """

    def __init__(self, static_clearance: np.ndarray, resolution: float, robot_radius: float):
        self.res = float(resolution)
        self.free = np.asarray(static_clearance) >= robot_radius
        self.nx, self.ny = self.free.shape
        self._cache: Dict[Tuple[int, int], np.ndarray] = {}

    def cell(self, x: float, y: float) -> Tuple[int, int]:
        return (int(min(max(x / self.res, 0), self.nx - 1)), int(min(max(y / self.res, 0), self.ny - 1)))

    def coarse(self, factor: int) -> "CostToGo":
        """The same map on a grid ``factor`` times coarser (cell blocked if any part is)."""
        nx, ny = self.nx // factor, self.ny // factor
        free = self.free[:nx * factor, :ny * factor].reshape(nx, factor, ny, factor).all(axis=(1, 3))
        out = CostToGo.__new__(CostToGo)
        out.res, out.free, out.nx, out.ny, out._cache = self.res * factor, free, nx, ny, {}
        return out

    def field(self, gx: float, gy: float, blocked: Optional[np.ndarray] = None) -> np.ndarray:
        key = self.cell(gx, gy)
        if blocked is None:
            got = self._cache.get(key)
            if got is not None:
                return got
        free = self.free if blocked is None else (self.free & ~blocked)
        i, j = key
        if not free[i, j]:
            # The goal itself sits in a blocked cell (fuel against a wall):
            # use the nearest free cell.
            fi, fj = np.nonzero(free)
            if fi.size == 0:
                return np.full(self.free.shape, np.inf)
            k = int(np.argmin((fi - i) ** 2 + (fj - j) ** 2))
            i, j = int(fi[k]), int(fj[k])
        # A permanent one-cell halo prevents wraparound when applying
        # flat contiguous stencil slices. Every pass still uses only the
        # previous costs. Equal-cost neighbours need just one addition.
        stride = self.ny + 2
        d = np.full((self.nx + 2, stride), np.inf)
        d[i + 1, j + 1] = 0.0
        walls = np.ones_like(d, dtype=bool)
        walls[1:-1, 1:-1] = ~free
        walls = walls.ravel()[stride + 1:-stride - 1]
        r, diag = self.res, self.res * math.sqrt(2.0)
        def views(buffer):
            flat = buffer.ravel()
            start = stride + 1
            def shifted(offset):
                index = start + offset
                return flat[index:index + walls.size]
            axial = tuple(shifted(k) for k in (-stride, stride, -1, 1))
            diagonal = tuple(shifted(k) for k in (-stride-1, stride+1, -stride+1, stride-1))
            return buffer, shifted(0), axial, diagonal

        current, following = views(d), views(d.copy())
        temp = np.empty(walls.shape)
        for _ in range(4 * (self.nx + self.ny)):
            _, old, axial, diagonal = current
            dst = following[1]
            for neighbours, out, cost in ((axial, dst, r), (diagonal, temp, diag)):
                a, b, c, e = neighbours
                np.minimum(a, b, out=out)
                np.minimum(out, c, out=out)
                np.minimum(out, e, out=out)
                out += cost
            np.minimum(dst, temp, out=dst)
            np.minimum(dst, old, out=dst)
            dst[walls] = np.inf
            if np.array_equal(dst, old):
                break
            current, following = following, current
        d = current[0][1:-1, 1:-1]
        if blocked is None:
            if len(self._cache) > 32:
                self._cache.clear()
            self._cache[key] = d
        return d

    def disc_mask(self, centres: Sequence[Tuple[float, float, float]]) -> np.ndarray:
        """Cells within radius of any (x, y, r)."""
        m = np.zeros((self.nx, self.ny), bool)
        xs = (np.arange(self.nx) + 0.5) * self.res
        ys = (np.arange(self.ny) + 0.5) * self.res
        for x, y, r in centres:
            i0, i1 = max(0, int((x - r) / self.res)), min(self.nx, int((x + r) / self.res) + 1)
            j0, j1 = max(0, int((y - r) / self.res)), min(self.ny, int((y + r) / self.res) + 1)
            if i0 >= i1 or j0 >= j1:
                continue
            gx, gy = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing="ij")
            m[i0:i1, j0:j1] |= np.hypot(gx - x, gy - y) <= r
        return m

    def at_or_near(self, d: np.ndarray, x, y, reach_m: float = 1.0) -> np.ndarray:
        """Cost-to-go at points; a point in a blocked cell (inside a keep-out
        buffer we may slide along, or a robot's inflated disc) gets the best
        nearby free cell's cost plus the straight distance to it."""
        out = np.array(self.at(d, x, y), dtype=float)
        bad = ~np.isfinite(out)
        if not bad.any():
            return out
        x = np.broadcast_to(np.asarray(x, float), out.shape)
        y = np.broadcast_to(np.asarray(y, float), out.shape)
        r = max(1, int(math.ceil(reach_m / self.res)))
        offs = np.arange(-r, r + 1)
        oi, oj = np.meshgrid(offs, offs, indexing="ij")
        oi, oj = oi.ravel(), oj.ravel()
        for k in np.flatnonzero(bad.ravel()):
            px, py = float(x.ravel()[k]), float(y.ravel()[k])
            ci, cj = int(px / self.res), int(py / self.res)
            ii, jj = ci + oi, cj + oj
            ok = (ii >= 0) & (ii < self.nx) & (jj >= 0) & (jj < self.ny)
            ii, jj = ii[ok], jj[ok]
            vals = d[ii, jj] + np.hypot((ii + 0.5) * self.res - px, (jj + 0.5) * self.res - py)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                out.ravel()[k] = float(vals.min())
        return out

    def at(self, d: np.ndarray, x, y) -> np.ndarray:
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        i = np.clip((x / self.res).astype(int), 0, self.nx - 1)
        j = np.clip((y / self.res).astype(int), 0, self.ny - 1)
        return d[i, j]


def _profile(v0: Tuple[float, float], vt: np.ndarray, accel: float, times: np.ndarray):
    """Positions (relative) and velocities following a constant-accel ramp
    from v0 to each target velocity vt (N x 2) at the given times (T,)."""
    v0 = np.asarray(v0, float)
    dv = vt - v0                                   # N x 2
    mag = np.hypot(dv[:, 0], dv[:, 1])             # N
    ta = mag / max(accel, 1e-6)                    # N
    t = times[None, :]                             # 1 x T
    tr = np.minimum(t, ta[:, None])                # N x T (ramp time used)
    unit = np.where(mag[:, None] > 1e-9, dv / np.maximum(mag[:, None], 1e-9), 0.0)  # N x 2
    a = accel
    # position = v0 t + 0.5 a tr^2 u + (t - tr) * a ta u  (after the ramp, moving at vt)
    s = 0.5 * a * tr * tr + (t - tr) * a * ta[:, None]
    px = v0[0] * t + unit[:, 0:1] * s
    py = v0[1] * t + unit[:, 1:2] * s
    return px, py


def _react_then_brake(v0: Tuple[float, float], vt: np.ndarray, accel: float, react: float,
                      brake: float, times: np.ndarray):
    """Relative positions when the command is followed for ``react`` s and
    then the robot brakes to rest at ``brake`` (the veto's assumption)."""
    px_r, py_r = _profile(v0, vt, accel, np.minimum(times, react))
    # Velocity reached at the end of the reaction time.
    v0 = np.asarray(v0, float)
    dv = vt - v0
    mag = np.hypot(dv[:, 0], dv[:, 1])
    k = np.minimum(1.0, accel * react / np.maximum(mag, 1e-9))
    vr = v0 + dv * k[:, None]                       # N x 2
    sp = np.hypot(vr[:, 0], vr[:, 1])
    u = np.where(sp[:, None] > 1e-9, vr / np.maximum(sp[:, None], 1e-9), 0.0)
    tb = np.maximum(times[None, :] - react, 0.0)
    tstop = sp / max(brake, 1e-6)
    tbc = np.minimum(tb, tstop[:, None])
    d = sp[:, None] * tbc - 0.5 * brake * tbc * tbc
    return px_r + u[:, 0:1] * d, py_r + u[:, 1:2] * d


class TacticalPlanner:
    def __init__(self, limits: TacticalLimits, static_clearance_fn: Callable,
                 cost_to_go: Optional[CostToGo] = None,
                 navgrid_ok: Optional[Callable[[float, float, float, float], bool]] = None,
                 field_size: Optional[Tuple[float, float]] = None):
        self.lim = limits
        self.static_clearance = static_clearance_fn   # (x, y arrays) -> edge distance from our CENTRE
        self.c2g = cost_to_go
        #: Coarse copy re-solved each cycle with robots blocked in, so going
        #: AROUND a robot counts as progress (0.2 m cells keep it to a few ms).
        self.c2g_dyn = cost_to_go.coarse(2) if cost_to_go is not None else None
        self.dynamic_range_m = 5.0
        self.navgrid_ok = navgrid_ok
        self.field_size = field_size
        self._prev: Optional[Tuple[float, float]] = None   # previous chosen field velocity

    def reset(self) -> None:
        self._prev = None

    # -- robot occupancy ----------------------------------------------------
    def _robot_edges(self, x: np.ndarray, y: np.ndarray, times: np.ndarray,
                     robots: Sequence[RobotState], comfort: bool) -> Iterator[np.ndarray]:
        """Yield each track's edge-to-edge clearance (N x T) minus the prediction growth (and,
        for the hard check, minus the margin that robot gets)."""
        lim = self.lim
        for r in robots:
            if comfort:
                margin = 0.0
            else:
                pick = lim.moving_margin_m if r.moving else lim.parked_margin_m
                margin = max(lim.hard_margin_m, pick if pick is not None else lim.hard_margin_m)
            tau = np.minimum(r.age_s + times, lim.max_prediction_s)
            rx = r.x + (r.vx if r.moving else 0.0) * tau
            ry = r.y + (r.vy if r.moving else 0.0) * tau
            a0 = min(r.age_s, lim.max_prediction_s)
            grow = 0.5 * lim.growth_accel_mps2 * np.maximum(tau * tau - a0 * a0, 0.0)
            if r.moving:
                grow = grow + lim.growth_rate_mps * tau
            edge = (np.hypot(x - rx[None, :], y - ry[None, :]) - lim.own_radius_m - r.radius_m
                    - grow[None, :] - margin)
            yield edge

    # -- main ------------------------------------------------------------------
    def choose(self, pose: Tuple[float, float, float], v0: Tuple[float, float],
               robots: Sequence[RobotState], targets: Sequence[Tuple[float, float, float]],
               speed_cap: Optional[Callable[[float], float]] = None) -> TacticalChoice:
        """Pick the command for this cycle.

        ``targets``: (x, y, weight); the first is the primary goal (cost-to-go),
        the rest add straight-line progress.  ``speed_cap(direction_rad)`` is the
        observed-space cap for that travel direction (None = no cap).
        """
        lim = self.lim
        px0, py0, _ = pose
        vmax = lim.max_speed_mps
        n_dir = max(4, int(lim.directions))
        angs = 2.0 * math.pi * np.arange(n_dir) / n_dir
        # Also try straight down the cost-to-go gradient toward the primary target.
        cmd = [(0.0, 0.0, 0.0)]
        for ang in angs:
            ux, uy = math.cos(ang), math.sin(ang)
            cap = vmax if speed_cap is None else max(0.0, min(vmax, float(speed_cap(ang))))
            seen = set()
            for f in lim.speed_fracs:
                s = min(vmax * f, cap)
                if s < 0.05 or round(s, 3) in seen:
                    continue
                seen.add(round(s, 3))
                cmd.append((ux, uy, s))
        U = np.array([(c[0] * c[2], c[1] * c[2]) for c in cmd])           # N x 2 target velocity
        N = len(cmd)

        # ---- hard safety: react then brake, until at rest -------------------
        v0n = math.hypot(*v0)
        tail = lim.react_s + max(vmax, v0n) / max(lim.brake_mps2, 1e-6) + lim.step_s
        ts = np.arange(0.0, tail + 1e-9, lim.step_s)
        sx, sy = _react_then_brake(v0, U, lim.max_accel_mps2, lim.react_s, lim.brake_mps2, ts)
        sx, sy = sx + px0, sy + py0
        # Compare against stopping for each track separately. Taking the
        # nearest obstacle first lets a close rear robot mask a forward hazard.
        rob_ok = np.ones(N, bool)
        hold_rob = np.full(ts.shape, np.inf)
        for edge in self._robot_edges(sx, sy, ts, robots, comfort=False):
            hold = edge[0]  # option 0 = stop now
            np.minimum(hold_rob, hold, out=hold_rob)
            clear = np.all(edge >= 0.0, axis=1)
            no_worse = (np.all(edge >= np.minimum(hold, 0.0) - 0.01, axis=1)
                        & (edge[:, -1] >= hold[-1] - 1e-6))
            rob_ok &= clear | no_worse
        stat_hard = (np.asarray(self.static_clearance(sx.ravel(), sy.ravel())).reshape(sx.shape)
                     - lim.own_radius_m - lim.static_margin_m)
        hold_stat = stat_hard[0]
        safe = np.ones(N, bool)
        why = [""] * N
        stat_ok = np.all(stat_hard >= 0.0, axis=1)
        stat_no_worse = np.all(stat_hard >= np.minimum(hold_stat[None, :], 0.0) - 0.01, axis=1)
        for k in range(1, N):
            if not rob_ok[k]:
                safe[k], why[k] = False, "robot before we could stop"
            elif not (stat_ok[k] or stat_no_worse[k]):
                safe[k], why[k] = False, "structure before we could stop"
        if self.field_size is not None:
            L, W = self.field_size
            r = lim.own_radius_m
            inside = np.all((sx >= r - 0.02) & (sx <= L - r + 0.02) & (sy >= r - 0.02) & (sy <= W - r + 0.02), axis=1)
            for k in range(1, N):
                if safe[k] and not inside[k]:
                    safe[k], why[k] = False, "leaves the field"
        if self.navgrid_ok is not None:
            for k in range(1, N):
                if safe[k] and not self.navgrid_ok(px0, py0, float(sx[k, -1]), float(sy[k, -1])):
                    safe[k], why[k] = False, "team navgrid"

        # ---- score: cruise the command for the horizon -----------------------
        th = np.arange(lim.step_s, lim.horizon_s + 1e-9, lim.step_s)
        hx, hy = _profile(v0, U, lim.max_accel_mps2, th)
        hx, hy = hx + px0, hy + py0
        ex, ey = hx[:, -1], hy[:, -1]
        progress = np.zeros(N)
        if targets:
            gx, gy, gw = targets[0]
            if self.c2g is not None:
                d = None
                near = [r for r in robots if math.hypot(r.x - px0, r.y - py0) <= self.dynamic_range_m]
                if near and self.c2g_dyn is not None:
                    discs = []
                    for r in near:
                        inflate = lim.own_radius_m + r.radius_m + lim.hard_margin_m
                        for tau in ((0.0, 0.5, 1.0) if r.moving else (0.0,)):
                            discs.append((r.x + r.vx * (r.age_s + tau) if r.moving else r.x,
                                          r.y + r.vy * (r.age_s + tau) if r.moving else r.y, inflate))
                    blocked = self.c2g_dyn.disc_mask(discs)
                    # Never block the goal cell itself: fuel next to a robot is still wanted.
                    gi, gj = self.c2g_dyn.cell(gx, gy)
                    blocked[gi, gj] = False
                    dd = self.c2g_dyn.field(gx, gy, blocked)
                    if np.isfinite(dd).any():
                        d, grid = dd, self.c2g_dyn
                discs_now = []
                if d is None:
                    d, grid = self.c2g.field(gx, gy), self.c2g
                else:
                    discs_now = [(r.x, r.y, lim.own_radius_m + r.radius_m + lim.hard_margin_m) for r in near]
                # Fill blocked cells from nearby free ones only on the static
                # map (keep-out buffers we may slide along); on the robot map
                # an end inside a robot's disc keeps its depth penalty below.
                there = grid.at(d, ex, ey) if discs_now else grid.at_or_near(d, ex, ey)
                if discs_now and not np.isfinite(there).all():
                    # Ends still inside a robot's inflated disc: static
                    # distance plus how deep inside they are, so getting out
                    # of the disc counts as progress.
                    stat = self.c2g.at_or_near(self.c2g.field(gx, gy), ex, ey)
                    depth = np.zeros(N)
                    for cx, cy, rad in discs_now:
                        depth = np.maximum(depth, rad - np.hypot(ex - cx, ey - cy))
                    there = np.where(np.isfinite(there), there, stat + 2.0 * depth + 1.0)
                here = float(grid.at_or_near(d, px0, py0)) if not discs_now else float(grid.at(d, px0, py0))
                if not math.isfinite(here):
                    # We start inside a robot's inflated disc (or a blocked
                    # cell): the best "drive to an end, then follow the map"
                    # estimate is an upper bound on the true cost from here.
                    via = there + np.hypot(ex - px0, ey - py0)
                    via = via[np.isfinite(via)]
                    here = float(via.min()) if via.size else math.hypot(gx - px0, gy - py0)
                # An end inside a (predicted) robot or structure is no progress at all.
                there = np.where(np.isfinite(there), there, here + 1.0)
                there[0] = here
                progress = gw * (here - there)
            else:
                progress = gw * (math.hypot(gx - px0, gy - py0) - np.hypot(gx - ex, gy - ey))
        secondary = np.zeros(N)
        for tx, ty, tw in list(targets)[1:3]:
            secondary += tw * (math.hypot(tx - px0, ty - py0) - np.hypot(tx - ex, ty - ey))
        rob_soft = np.full(hx.shape, np.inf)
        for edge in self._robot_edges(hx, hy, th, robots, comfort=True):
            np.minimum(rob_soft, edge, out=rob_soft)
        stat_soft = np.asarray(self.static_clearance(hx.ravel(), hy.ravel())).reshape(hx.shape) - lim.own_radius_m
        deficit_r = np.clip(lim.comfort_robot_m - rob_soft, 0.0, None).mean(axis=1) / max(lim.comfort_robot_m, 1e-6)
        deficit_s = np.clip(lim.comfort_static_m - stat_soft, 0.0, None).mean(axis=1) / max(lim.comfort_static_m, 1e-6)
        scale = max(vmax * lim.horizon_s, 1e-6)
        score = (lim.w_progress * progress / scale + lim.w_secondary * secondary / scale
                 - lim.w_comfort * (deficit_r + 0.5 * deficit_s))
        # Escape: starting inside a margin, room gained by the end of the
        # horizon (capped at the margin) counts for itself.
        here_rob = float(hold_rob[0])
        here_stat = float(stat_hard[0, 0])
        if here_rob < 0.0 or here_stat < 0.0:
            m_r = max(lim.parked_margin_m or lim.hard_margin_m, 1e-3)
            gain = np.zeros(N)
            if robots and here_rob < 0.0:
                end_r = rob_soft[:, -1] - m_r
                gain += np.clip(np.minimum(end_r, 0.0) - min(float(end_r[0]), 0.0), 0.0, None) / m_r
            if here_stat < 0.0:
                m_s = max(lim.static_margin_m, 0.1)
                end_s = stat_soft[:, -1] - lim.static_margin_m
                gain += 0.5 * np.clip(np.minimum(end_s, 0.0) - min(float(end_s[0]), 0.0), 0.0, None) / m_s
            score = score + lim.w_escape * gain
        if self._prev is not None:
            change = np.hypot(U[:, 0] - self._prev[0], U[:, 1] - self._prev[1]) / max(vmax, 1e-6)
            score -= lim.w_change * change
            moving = np.hypot(U[:, 0], U[:, 1]) > 1e-6
            score += lim.w_keep * ((change < 0.15) & moving)

        options = [TacticalOption(cmd[k][0], cmd[k][1], cmd[k][2], bool(safe[k]), float(score[k]),
                                  float(progress[k]),
                                  float(np.min(rob_soft[k])) if robots else math.inf,
                                  float(np.min(stat_soft[k])), why[k],
                                  float(min(rob_soft[k, -1], stat_soft[k, -1]))) for k in range(N)]
        hold_edge = float(np.min(hold_rob)) if robots else math.inf
        cand = [k for k in range(1, N) if safe[k]]
        best = max(cand, key=lambda k: score[k]) if cand else None
        if best is None or score[best] <= score[0] + 1e-6:
            self._prev = (0.0, 0.0)
            if best is None:
                reason = "no safe move: every sampled motion reaches a robot or structure before it could stop"
            else:
                reason = "no motion is better than holding (no progress available)"
            return TacticalChoice(0.0, 0.0, 0.0, options[0], True, reason, options, hold_edge)
        o = options[best]
        self._prev = (float(U[best, 0]), float(U[best, 1]))
        return TacticalChoice(float(U[best, 0]), float(U[best, 1]), o.speed, o, False,
                              f"moving {o.deg} deg at {o.speed:.1f} m/s (progress {o.progress_m:+.2f} m, "
                              f"robot room {o.min_robot_edge_m:.2f} m)", options, hold_edge)
