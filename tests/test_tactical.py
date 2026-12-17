"""Time-aware local planner: never stand still when a safe productive move exists."""
import math

import numpy as np

from frc_perception.tactical import CostToGo, RobotState, TacticalLimits, TacticalPlanner

L, W, RES, OWN = 16.0, 8.0, 0.1, 0.6


def field_clearance(blocks=()):
    """Distance from a point to the walls and to axis-aligned blocks (x0,y0,x1,y1)."""
    def fn(x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        d = np.minimum(np.minimum(x, L - x), np.minimum(y, W - y))
        for x0, y0, x1, y1 in blocks:
            dx = np.maximum(np.maximum(x0 - x, x - x1), 0.0)
            dy = np.maximum(np.maximum(y0 - y, y - y1), 0.0)
            inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            d = np.minimum(d, np.where(inside, -np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y)),
                                       np.hypot(dx, dy)))
        return d
    return fn


def planner(blocks=(), **kw):
    kw.setdefault("parked_margin_m", 0.35)
    kw.setdefault("moving_margin_m", 0.35)
    fn = field_clearance(blocks)
    xs = (np.arange(int(L / RES)) + 0.5) * RES
    ys = (np.arange(int(W / RES)) + 0.5) * RES
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    c2g = CostToGo(fn(gx, gy), RES, OWN)
    lim = TacticalLimits(max_speed_mps=3.0, max_accel_mps2=3.5, own_radius_m=OWN, **kw)
    return TacticalPlanner(lim, fn, c2g, field_size=(L, W))


def simulate(p, pose, targets, robots_fn, seconds=3.0, dt=0.05):
    """Kinematic closed loop with first-order velocity tracking at the accel limit."""
    x, y = pose
    vx = vy = 0.0
    min_edge, held = math.inf, 0
    for k in range(int(seconds / dt)):
        t = k * dt
        robots = robots_fn(t)
        c = p.choose((x, y, 0.0), (vx, vy), robots, targets)
        held += c.hold
        dvx, dvy = c.vx - vx, c.vy - vy
        m = math.hypot(dvx, dvy)
        a = p.lim.max_accel_mps2 * dt
        if m > a:
            dvx, dvy = dvx * a / m, dvy * a / m
        vx, vy = vx + dvx, vy + dvy
        x, y = x + vx * dt, y + vy * dt
        for r in robots_fn(t + dt):
            min_edge = min(min_edge, math.hypot(x - r.x, y - r.y) - OWN - r.radius_m)
    return (x, y), min_edge, held


def test_open_field_drives_straight_to_target_at_speed():
    p = planner()
    c = p.choose((3.0, 4.0, 0.0), (0.0, 0.0), [], [(8.0, 4.0, 1.0)])
    assert not c.hold
    assert c.option.deg in (0, 360)
    assert c.speed >= 2.9


def test_starting_inside_a_parked_robots_margin_backs_or_slides_out_never_toward():
    # The live "parked" case: bumpers ~0.45 m apart, centres 1.3 m.
    p = planner()
    parked = RobotState(7.3, 3.8, 0.0, 0.0, 0.7)
    c = p.choose((6.0, 3.8, 0.0), (0.0, 0.0), [parked], [(9.0, 3.8, 1.0)])
    assert not c.hold, c.why
    assert c.vx <= 0.05, "must not drive toward the parked robot"
    end, min_edge, held = simulate(p, (6.0, 3.8), [(9.0, 3.8, 1.0)], lambda t: [parked], seconds=4.0)
    assert min_edge > 0.0
    # It went around the parked robot and reached the fuel instead of sitting
    # still (holds after arrival are fine).
    assert math.hypot(end[0] - 9.0, end[1] - 3.8) < 0.4, end


def test_crossing_robot_ahead_is_never_driven_into():
    # Robot crossing upward at 1.5 m/s just ahead of us (cross_keep: the old
    # keep-moving layer asked for 2.8 m/s straight at it).
    p = planner()

    def robots(t):
        return [RobotState(7.6, 2.6 + 1.5 * t, 0.0, 1.5, 0.7, moving=True)]

    c = p.choose((6.26, 3.65, 0.0), (0.0, 0.0), robots(0.0), [(10.5, 3.8, 1.0)])
    if not c.hold:
        # Whatever it picks must keep the veto's stopping room.
        assert c.option.safe
        assert not (c.vx > 1.0 and abs(c.vy) < 0.3), "full speed straight at a crossing robot"
    end, min_edge, _ = simulate(p, (6.26, 3.65), [(10.5, 3.8, 1.0)], robots, seconds=3.0)
    assert min_edge > 0.0
    assert end[0] > 7.5, "it should get going once the robot has crossed"


def test_head_on_robot_is_evaded_sideways_instead_of_waiting():
    p = planner()

    def robots(t):
        return [RobotState(9.0 - 1.5 * t, 4.0, -1.5, 0.0, 0.7, moving=True)]

    end, min_edge, held = simulate(p, (4.0, 4.0), [(12.0, 4.0, 1.0)], robots, seconds=4.0)
    assert min_edge > 0.0
    assert held <= 4, "held for most of the encounter instead of evading"
    assert end[0] > 6.0


def test_cost_to_go_goes_around_a_structure():
    # A wall segment between us and the target, open at the top.
    p = planner(blocks=[(7.5, 0.0, 8.0, 6.0)])
    end, _, _ = simulate(p, (6.0, 3.0), [(10.0, 3.0, 1.0)], lambda t: [], seconds=6.0)
    assert end[0] > 8.5, f"stuck behind the wall at {end}"


def test_boxed_in_holds_and_says_why():
    p = planner()
    ring = [RobotState(5.0 + 1.25 * math.cos(a), 4.0 + 1.25 * math.sin(a), 0.0, 0.0, 0.6)
            for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
    c = p.choose((5.0, 4.0, 0.0), (0.0, 0.0), ring, [(10.0, 4.0, 1.0)])
    assert c.hold
    assert "robot" in c.why or "better than holding" in c.why


def test_moving_at_speed_toward_wall_never_selects_a_command_that_cannot_stop():
    p = planner()
    c = p.choose((15.0, 4.0, 0.0), (2.5, 0.0), [], [(15.8, 4.0, 1.0)])
    if not c.hold:
        assert c.option.safe
        assert c.vx < 2.5


def test_unobserved_direction_is_traded_for_a_seen_one_at_speed():
    # Straight ahead is unobserved (capped to 0.3 m/s); 30 deg off it is seen.
    # Crawling blind is slower than angling through observed space.
    p = planner()

    def cap(direction):
        return 0.3 if abs(math.atan2(math.sin(direction), math.cos(direction))) < math.radians(20) else 3.0

    c = p.choose((3.0, 4.0, 0.0), (0.0, 0.0), [], [(9.0, 4.0, 1.0)], speed_cap=cap)
    assert not c.hold
    assert c.speed > 1.0 and c.option.deg not in (0, 360)
