"""Independent oracle for the f03f2a5 visibility grid, including its stepping order."""
import math
import random

import numpy as np
import pytest

from frc_perception.visibility import CameraCone, VisibilityConfig, VisibilityMap


def _morph(mask, radius, angle, reduction):
    # Evaluate all translated square stencils with known (false) exterior.
    n = math.ceil(radius * math.sqrt(2))
    X, Y = np.mgrid[-n:n + 1, -n:n + 1]
    c, s = math.cos(angle), math.sin(angle)
    stencil = np.maximum(abs(X * c + Y * s), abs(Y * c - X * s)) <= radius + 1e-9
    source = np.pad(mask, n)
    nx, ny = mask.shape
    return reduction([source[i:i + nx, j:j + ny] for i, j in zip(*np.where(stencil))], axis=0)


def _reference_distance(grid, x, y, vx, vy, length, width, heading, now, other):
    cfg = grid.cfg
    direction = math.atan2(vy, vx)
    c, s = abs(math.cos(direction - heading)), abs(math.sin(direction - heading))
    front = length * c + width * s
    across = length * s + width * c + cfg.corridor_margin_m
    cell = cfg.cell_m
    extent = cfg.horizon_m + 1.5 * max(length, width, front) + 2 * other
    i0, j0 = max(0, int((x - extent) / cell)), max(0, int((y - extent) / cell))
    seen = grid.last_seen[i0:int((x + extent) / cell) + 1, j0:int((y + extent) / cell) + 1]
    nx, ny = seen.shape
    dx = ((np.arange(nx) + i0 + .5) * cell - x)[:, None]
    dy = (np.arange(ny) + j0 + .5) * cell - y
    ch, sh = math.cos(heading), math.sin(heading)
    own = (abs(dx * ch + dy * sh) <= length + cell / 2) & (abs(dy * ch - dx * sh) <= width + cell / 2)
    unseen = ~own & (now - seen > cfg.fresh_s)
    occupied = np.zeros_like(unseen)
    for a in (0, math.pi / 8, math.pi / 4, 3 * math.pi / 8):
        hidden = _morph(unseen, other / cell - .5, a, np.all)
        occupied |= _morph(hidden, other / cell, a, np.any)
    step = cell / 2
    offsets = np.linspace(-across, across, max(3, int(2 * across / step) + 1))
    ux, uy = math.cos(direction), math.sin(direction)
    distance = 0.
    # idx*step can round differently and cross an integer cell boundary.
    while distance < cfg.horizon_m:
        along = front + distance + step
        for offset in offsets:
            i = int((x + ux * along - uy * offset) / cell) - i0
            j = int((y + uy * along + ux * offset) / cell) - j0
            if 0 <= i < nx and 0 <= j < ny and occupied[i, j]:
                return distance
        distance += step
    return cfg.horizon_m


@pytest.mark.parametrize("cell", [.075, .1, .125, .2, .25])
def test_candidate_scans_match_uncached_grid(cell):
    rng = random.Random(7447)
    cfg = VisibilityConfig(cell_m=cell)
    grid = VisibilityMap(8.37, 5.23, cfg)
    for k in range(8):
        cfg.horizon_m = rng.choice([1.37, 2., 4.])
        cfg.corridor_margin_m = rng.choice([0., .08])
        x = [0., cell, math.nextafter(cell, 0.), math.nextafter(cell, 1.),
             grid.length_m, 4., rng.uniform(.5, 7.), 4.][k]
        y = rng.choice([0., grid.width_m, 2.5])
        heading = rng.choice([0., math.pi / 2, rng.uniform(-math.pi, math.pi)])
        cameras = [CameraCone(x, y, heading + yaw, rng.uniform(.7, 2.5), .3, 3.)
                   for yaw in [0., -.5, math.pi][:k % 4]]
        grid.observe(cameras, k, [(x + 1., y + .25, .42), (x - 2., y, .5)])
        size = rng.choice([(.42, .43), (.55, .28), (.25, .47)])
        other = rng.choice([.25, .43, .52])
        for vx, vy in [(2., 0.), (0., -1.), (-3., 0.), (0., 3.), (1., -1.),
                       (rng.uniform(-3., 3.), rng.uniform(-3., 3.)), (2., 0.)]:
            args = (x, y, vx, vy, *size, heading, float(k), other)
            ref = _reference_distance(grid, *args)
            actual = grid.speed_cap(*args)
            assert actual.observed_m == ref, args
            a, latency = cfg.brake_mps2, cfg.latency_s
            cap = math.sqrt((a * latency)**2 + 2 * a * max(0., ref - cfg.margin_m)) - a * latency
            assert actual.ceiling_mps == pytest.approx(max(cfg.min_cap_mps, cap))


def test_same_tick_changes_and_inclusive_freshness():
    grid = VisibilityMap(12., 8., VisibilityConfig(fresh_s=1.))
    args = (6., 4., 3., 0., .42, .43, 0.)
    blind = grid.speed_cap(*args, 2.)
    assert blind.limited
    view = CameraCone(6., 4., 0., math.tau, max_range_m=10., capture_time=1.)
    grid.observe([view], 2.)
    assert not grid.speed_cap(*args, 2.).limited
    grid.cfg.fresh_s = math.nextafter(1., 0.)
    assert grid.speed_cap(*args, 2.) == blind
    grid.cfg.fresh_s = 1.
    assert not grid.speed_cap(*args, 2.).limited
    assert grid.speed_cap(*args, math.nextafter(2., 3.)) == blind
    assert not grid.speed_cap(*args, 2.).limited
    grid.clear()
    assert grid.speed_cap(*args, 2.) == blind


def test_axis_aligned_hits_at_cell_boundaries():
    grid = VisibilityMap(12., 8.)
    # Moving the leading edge by one floating-point increment must not
    # silently round an occupied sample onto the clear side of a cell.
    for radius in (1.1, 1.6, 2.1, 3.0):
        grid.clear()
        grid.observe([CameraCone(4., 4., 0., math.tau, max_range_m=radius)], 4.)
        for x in (4., math.nextafter(4., 0.), math.nextafter(4., 5.)):
            args = (x, 4., 3., 0., .4, .4, 0., 4., .4)
            assert grid.speed_cap(*args).observed_m == _reference_distance(grid, *args)


def test_isolated_hidden_centre_survives_dilation():
    # With coarse resolution the stencil can be only its centre. Mark a
    # single unseen cell immediately ahead of the robot.
    grid = VisibilityMap(8., 5., VisibilityConfig(cell_m=.25))
    grid.last_seen[:] = 1.
    grid.last_seen[15, 8] = -np.inf
    args = (3., 2., 3., 0., .4, .4, 0., 1., .16)
    expected = _reference_distance(grid, *args)
    assert expected < .5
    assert grid.speed_cap(*args).observed_m == expected


def test_equivalent_windows_reuse_masks_and_limit_retention():
    grid = VisibilityMap(16., 8.)
    args = (8.02, 4.02, 0., .42, .43, .43, 1.)
    first = grid._possible_robot_mask(*args, 4.)
    grid._possible_robot_mask(*args, 4.4)
    assert grid._possible_robot_mask(*args, 4.001) is first
    for i in range(1, 21):
        grid._possible_robot_mask(*args, 4. + .1 * i)
        assert len(grid._masks) <= 8
    assert np.array_equal(grid._possible_robot_mask(*args, 4.)[0], first[0])
