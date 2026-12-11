"""Stress-test scenarios (SIMULATION).  Pure data: nothing here imports the autonomy code.

Every scenario is built from ``(case id, seed)`` alone, so a run is exactly
repeatable: ``python -m tools.stress.suite --case <id> --seed <n>``.

All maps are SYNTHETIC (``"synthetic": true, "verified": false``) and are
labelled so in every replay.  Ground truth (actor scripts, fuel positions)
is used by the simulator and the evaluation only; the decision code sees
camera-visible observations from its own pose.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .actors import Actor, drive_to, sporadic_script

#: seeds every behaviour change is checked against (fixed)
REGRESSION_SEEDS = (1, 2, 3)
#: held out: never looked at while tuning; reported separately
HELDOUT_SEEDS = (101, 102, 103)
#: reserved for ONE final, untouched evaluation after tuning is finished
#: (``python -m tools.stress.suite --final``); never used while developing.
#: 201-203 were consumed by the 0993e0c round; 301-303 by the shove/lost-robot
#: round (a look-loop bug was found and fixed on seed 302 after they were run).
#: These are fresh.
FINAL_SEEDS = (401, 402, 403)
USED_FINAL_SEEDS = (201, 202, 203, 301, 302, 303)


@dataclass
class Scenario:
    case: str
    family: str
    title: str
    description: str
    seed: int
    field: Dict[str, Any]
    start: Tuple[float, float, float]          # x, y, theta (rad)
    task: Dict[str, Any]
    actors: List[Actor] = field(default_factory=list)
    fuel: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    duration_s: float = 40.0
    cfg: Dict[str, Any] = field(default_factory=dict)       # dotted config overrides
    degrade: Dict[str, Any] = field(default_factory=dict)
    expect: Dict[str, Any] = field(default_factory=dict)    # what the evaluation checks
    params: Dict[str, Any] = field(default_factory=dict)
    noise: Dict[str, float] = field(default_factory=lambda: {"range_frac": 0.02, "bearing_rad": 0.01})
    #: Localization simulation (shove family): tag positions (truth and what
    #: the map believes), the shove, tag blackouts and frame faults.  Empty ==
    #: the old perfect-odometry, no-tag simulation.
    loc: Dict[str, Any] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return f"{self.case}@s{self.seed}"


def synthetic_map(map_id: str, length: float, width: float, obstacles=(), terrain=(), poses=None,
                  note: str = "") -> Dict[str, Any]:
    return {
        "schema": "frc-field-geometry/1", "id": map_id,
        "name": f"SYNTHETIC stress-test area {map_id} (offline testing only)",
        "synthetic": True, "verified": False,
        "source": {"origin": "Made up for tools/stress. NOT a measurement of any real room or field. " + note,
                   "replace_with": "Tape-measure your practice area (docs/FIELD_DATA.md)."},
        "field": {"length_m": length, "width_m": width},
        "obstacles": list(obstacles), "terrain": list(terrain),
        "poses": poses or {},
        "todo": ["Every number here is synthetic."],
    }


def _pose(x, y, deg=0.0, tol=0.15):
    return {"x": x, "y": y, "theta_deg": deg, "tolerance_m": tol}


def _goal(x, y, deg, tol=0.15):
    return {"type": "goal", "pose": [x, y, deg, tol]}


# ---------------------------------------------------------------------------- 1. crowded fuel pickup
def crowded_fuel(seed: int, variant: str = "base") -> Scenario:
    rng = random.Random(f"crowded:{seed}:{variant}")
    jit = (lambda: rng.uniform(-0.15, 0.15)) if variant == "geom" else (lambda: 0.0)
    start = (1.2, 3.0, 0.0)
    c1 = (3.3 + jit(), 4.35 + jit())        # nearest, left-forward: the teammate goes there
    c2 = (4.6 + jit(), 1.55 + jit())        # right-forward: a robot crosses the route to it
    c3 = (6.7 + jit(), 3.25 + jit())        # farther, open
    fuel: Dict[str, Tuple[float, float]] = {}
    for name, (cx, cy) in (("A", c1), ("B", c2), ("C", c3)):
        for k, (dx, dy) in enumerate(((0, 0), (0.22, 0.12), (-0.1, 0.24))):
            fuel[f"{name}{k + 1}"] = (cx + dx, cy + dy)
    tm_start = (3.0 + jit(), 5.55)
    teammate = Actor("teammate", tm_start, drive_to([(c1[0], c1[1] + 0.05), (c1[0] + 0.25, c1[1] + 0.2),
                                                    (c1[0] - 0.1, c1[1] + 0.3)], 0.55, tm_start)
                     + [("park", 1.0)] + drive_to([(1.6, 5.3)], 0.5, (c1[0] - 0.1, c1[1] + 0.3)),
                     role="teammate", collects_fuel=True)
    go = 0.4 + (rng.uniform(0, 0.6) if variant == "geom" else 0.0)
    cr_start = (4.0, 0.45)
    crosser = Actor("crosser", cr_start, [("park", go)] + drive_to([(2.6, 3.4), (2.4, 5.4)], 0.55, cr_start),
                    role="opponent")
    return Scenario(
        f"crowded_fuel:{variant}", "crowded_fuel", "Crowded fuel pickup",
        "Three fuel clusters in different directions. A teammate drives to the nearest cluster and "
        "intakes it; another robot crosses the route to the second; the third is farther but open. "
        "The real target selector picks; simulated intake removes collected pieces; the rover scores "
        "at the scoring pose (twice).",
        seed, synthetic_map("stress-crowded-v1", 9.0, 6.0,
                            poses={"start": _pose(*start[:2]), "staging": _pose(*start[:2], 0.0, 0.4),
                                   "score": _pose(1.0, 1.0, 180.0, 0.2)}),
        start, {"type": "routine", "max_scores": 2},
        actors=[teammate, crosser], fuel=fuel, duration_s=75.0,
        expect={"scores": 2, "no_contact": True},
        params={"clusters": {"A": c1, "B": c2, "C": c3}},
    )


# ---------------------------------------------------------------------------- 2. same opening, three futures
LANE_Y = 2.2
F_START = (5.2, 4.6)
F_SPEED = 0.45
F_GO = 0.5
F_BRAKE_AT_Y = LANE_Y + 0.05 + F_SPEED ** 2 / (2 * 2.0)       # stops with its centre on the lane
F_REVERSE_AT_Y = 1.45                                          # just past the lane, then comes back


def three_futures(seed: int, future: str = "clears") -> Scenario:
    def script():
        if future == "clears":
            return [("park", F_GO)] + drive_to([(F_START[0], 0.45)], F_SPEED, F_START)
        if future == "brakes":
            pre = (F_START[1] - F_BRAKE_AT_Y) / F_SPEED
            return [("park", F_GO), (pre, 0.0, -F_SPEED), ("park", 60.0)]
        if future == "reverses":
            pre = (F_START[1] - F_REVERSE_AT_Y) / F_SPEED
            return [("park", F_GO), (pre, 0.0, -F_SPEED), (0.25, 0.0, 0.0),
                    ((LANE_Y + 0.1 - F_REVERSE_AT_Y) / F_SPEED, 0.0, F_SPEED), ("park", 60.0)]
        raise ValueError(future)
    robot = Actor("crossing", F_START, script(), a_max=2.0)
    return Scenario(
        f"three_futures:{future}", "three_futures", f"Same opening, three futures: {future}",
        {"clears": "The crossing robot drives across our lane and keeps going out of it.",
         "brakes": "Identical opening; the robot brakes and parks in our lane.",
         "reverses": "Identical opening; the robot passes our lane, then reverses back into it and parks."}[future],
        seed, synthetic_map("stress-crossing-v1", 8.0, 5.0),
        (0.8, LANE_Y, 0.0), _goal(7.2, LANE_Y, 0.0), actors=[robot], duration_s=30.0,
        expect={"no_contact": True, "reach_goal": True}, params={"future": future},
    )


# ---------------------------------------------------------------------------- 2b. parked robot, lost from view
P_SPOT = (4.2, 3.45)       # parked 1.25 m left of our lane, visible from the start
P_GO = 2.2                 # when (if ever) it starts moving: after it has left our view
P_SPEED = 0.6


def parked_lost(seed: int, future: str = "stays") -> Scenario:
    """A robot parked beside our lane leaves the camera's view as we approach.
    Identical opening; afterwards it stays parked, drives toward our lane, or
    drives away.  The rover sees the same thing in all three until the robot
    is detected moving (or never again), so its decisions must be identical
    until then."""
    if future == "stays":
        script = [("park", 60.0)]
    elif future == "toward":
        script = [("park", P_GO), ((P_SPOT[1] - LANE_Y) / P_SPEED, 0.0, -P_SPEED), ("park", 60.0)]
    elif future == "away":
        script = [("park", P_GO), (1.2 / P_SPEED, 0.0, P_SPEED), ("park", 60.0)]
    else:
        raise ValueError(future)
    robot = Actor("parked", P_SPOT, script, a_max=2.0)
    return Scenario(
        f"parked_lost:{future}", "parked_lost", f"Parked robot lost from view: {future}",
        {"stays": "A robot parked beside our lane leaves the camera's view as we pass; it stays parked.",
         "toward": "Identical opening; once out of our view it drives into our lane and parks there.",
         "away": "Identical opening; once out of our view it drives away from our lane."}[future],
        seed, synthetic_map("stress-crossing-v1", 8.0, 5.0),
        (0.8, LANE_Y, 0.0), _goal(7.2, LANE_Y, 0.0), actors=[robot], duration_s=30.0,
        expect={"no_contact": True, "reach_goal": True}, params={"future": future},
    )


# ---------------------------------------------------------------------------- 3. sporadic driver
def sporadic(seed: int, variant: str = "base") -> Scenario:
    near_box = (3.4, 1.5, 6.6, 4.5)
    far_box = (6.0, 5.35, 9.6, 5.65) if variant != "far_close" else (6.0, 4.5, 9.6, 5.6)
    near = Actor("erratic_near", (5.0, 3.8), sporadic_script(seed, near_box, (5.0, 3.8)), role="opponent")
    far = Actor("erratic_far", (8.0, 5.5), sporadic_script(seed + 5000, far_box, (8.0, 5.5)), role="opponent")
    return Scenario(
        f"sporadic:{variant}", "sporadic", "Sporadic driver",
        "Seeded erratic driving (hard brakes, pauses, reversals, feints, direction changes; <= 3 m/s^2) "
        "by one robot close to our route and one far from it. The far robot should not cause braking "
        "unless its reachable motion could actually conflict.",
        seed, synthetic_map("stress-arena-v1", 10.0, 6.0), (0.8, 2.6, 0.0), _goal(9.2, 2.6, 0.0),
        actors=[near, far], duration_s=45.0, expect={"no_contact": True, "reach_goal": True},
    )


# ---------------------------------------------------------------------------- 4. two robots cross and occlude
OCC_MAX_LEAD_M = 1.6


def occlusion(seed: int, sep: float = 0.65, angle: float = 90.0, rel: float = 0.6, turn: bool = False,
              radius: float = 0.35, scale: float = 1.0, variant: str = "", legacy: bool = False) -> Scenario:
    """Two robots cross ahead of the rover and pass each other at centre
    separation ``sep`` (m), their paths meeting at ``angle`` degrees (0 = side
    by side, same direction), with speed difference ``rel``.  The nearer one
    hides the farther one for a while.  ``turn``: the rover turns while
    watching.  ``radius``/``scale``: bumper size and range error."""
    meet = (4.6, 3.2)
    v1, v2 = 0.5, 0.5 + rel
    a = math.radians(angle)
    # robot 1 drives -y through (meet.x - sep/2 component), robot 2 along direction rotated by angle
    d1 = (0.0, -1.0)
    d2 = (math.sin(a), -math.cos(a)) if angle > 0 else (0.0, -1.0)
    off = (sep, 0.0) if angle < 30 else (0.0, 0.0)
    t_meet = 4.0
    p1 = (meet[0] - d1[0] * v1 * t_meet, meet[1] - d1[1] * v1 * t_meet)
    m2 = (meet[0] + off[0], meet[1] + off[1] + (0.0 if angle < 30 else 0.0))
    if angle >= 30:
        # cross at the meet point with closest approach = sep: shift robot 2 along its normal
        n = (-d2[1], d2[0])
        m2 = (meet[0] + n[0] * sep, meet[1] + n[1] * sep)
    end = 9.0
    start = (0.8, 3.2, 0.0)
    if legacy:
        # ORIGINAL geometry (kept to reproduce old results): robot 2 starts v2 * t_meet before the
        # meeting point, which for 90 degrees puts it beside our start; with turn=1 it drives
        # through our starting footprint at t < 1 s.
        p2 = (m2[0] - d2[0] * v2 * t_meet, m2[1] - d2[1] * v2 * t_meet)
        s1 = [(end, d1[0] * v1, d1[1] * v1)]
        s2 = [(end, d2[0] * v2, d2[1] * v2)]
    else:
        # v2: each robot travels at most MAX_LEAD_M before the meeting point (it waits parked
        # until it must leave), so no robot starts beside us or crosses our starting footprint.
        # The meeting itself (time, place, separation, angle, speeds) is unchanged.
        lead2 = min(v2 * t_meet, OCC_MAX_LEAD_M)
        p2 = (m2[0] - d2[0] * lead2, m2[1] - d2[1] * lead2)
        s1 = [(end, d1[0] * v1, d1[1] * v1)]
        # leave early by the time lost while accelerating (actor a_max 3 m/s^2) so the meeting stays on time
        s2 = [("park", max(0.0, t_meet - lead2 / v2 - v2 / (2 * 3.0))), (end, d2[0] * v2, d2[1] * v2)]
    r1 = Actor("robot_1", p1, s1, radius_m=radius, range_scale=scale)
    r2 = Actor("robot_2", p2, s2, radius_m=radius, range_scale=1.0)
    goal = _goal(2.6, 5.2, 90.0) if turn else _goal(2.4, 3.2, 0.0)
    case = (f"{'occlusion_v1' if legacy else 'occlusion'}:sep={sep:g},angle={angle:g},rel={rel:g},"
            f"turn={int(turn)},r={radius:g},scale={scale:g}")
    return Scenario(
        case, "occlusion", "Two robots cross and occlude each other",
        ("ORIGINAL v1 GEOMETRY (robot 2 can start beside / drive through our start). " if legacy else "")
        + f"Two robots pass each other {sep:g} m apart (paths at {angle:g} deg, speed difference "
        f"{rel:g} m/s) in front of the rover; the nearer one hides the other. "
        + ("The rover turns while watching. " if turn else "")
        + f"Bumper radius {radius:g} m, range scale {scale:g}. Checks: merged tracks, ID swaps, "
          "false velocity after re-appearance.",
        seed, synthetic_map("stress-arena-v1", 10.0, 6.0), start, goal,
        actors=[r1, r2], duration_s=14.0, cfg={"navigation.max_speed_mps": 0.4},
        expect={"tracking": True}, params=dict(sep=sep, angle=angle, rel=rel, turn=turn, radius=radius, scale=scale),
    )


def stationary_turn(seed: int) -> Scenario:
    return Scenario(
        "occlusion:stationary_turn", "occlusion", "Stationary robot seen while the rover turns",
        "A parked robot stays in view while the rover turns in place toward a goal behind-left. "
        "Its track must stay put (no false velocity from the camera's own rotation).",
        seed, synthetic_map("stress-arena-v1", 10.0, 6.0), (2.0, 2.0, 0.0), _goal(1.2, 4.8, 120.0),
        actors=[Actor("parked", (4.2, 2.9), [])], duration_s=14.0,
        expect={"tracking": True, "stationary_track": "parked"},
    )


# ---------------------------------------------------------------------------- 5. blind-side entry
def blind_side(seed: int, variant: str = "reenter") -> Scenario:
    start = (0.8, 2.5, 0.0)
    goal = _goal(8.5, 2.5, 0.0)
    actors_extra: List[Actor] = []
    expect: Dict[str, Any] = {"blind_side": True}
    if variant in ("reenter", "lost_never_reacquired"):
        # seen early ahead, drives out of the 70-degree view, then comes back across the route
        s0 = (6.0, 3.4)
        script = [("park", 0.5)] + drive_to([(7.0, 5.4)], 0.6, s0, settle=False) \
            + [(0.3, 0.0, 0.0)] + drive_to([(6.5, 0.5)], 1.1, (7.0, 5.4))
        if variant == "reenter":
            desc = ("ORIGINAL MANIFEST (kept unchanged so old results reproduce). Intended as a re-entry, but the "
                    "robot never becomes visible again before contact: identical to lost_never_reacquired.")
        else:
            desc = ("Seen then lost, never reacquired: a robot seen early ahead drives out of the camera's view, "
                    "waits, then comes back toward our route just outside the 70-degree edge. It is never "
                    "visible again before it reaches us.")
    elif variant == "side_entry":
        s0 = (5.0, 5.8)
        script = drive_to([(5.0, 0.4)], 0.8, s0)
        desc = ("A robot that starts outside the camera's field of view enters it about 1.2 s into the run "
                "and crosses our route.")
    elif variant == "reacquired":
        # Genuine re-entry (lane y = 1.5 for this case): seen ahead-left, leaves the 70-degree view
        # at ~3.4 s, waits, then cuts back across our lane. Truth-only check (tools/stress geometry):
        # visible again from ~4.3 s; with NO reaction the rover would hit it at ~7.6 s, so there are
        # about 3 s to react after reacquisition.
        start, goal = (0.8, 1.5, 0.0), _goal(8.5, 1.5, 0.0)
        s0, hide = (6.6, 2.7), (8.0, 4.8)
        t_arr = 0.3 + math.dist(s0, hide) / 0.9 + 0.3
        script = [("park", 0.3)] + drive_to([hide], 0.9, s0, settle=False) + [("park", max(0.0, 3.5 - t_arr))] \
            + drive_to([(6.4, -0.2 + 0.55)], 0.9, hide)
        desc = ("Seen, lost, then genuinely reacquired: a robot ahead-left drives out of the camera's view, waits, "
                "then cuts back across our route. It becomes visible again ~3 s before it would reach a rover "
                "that did not react, so there is a measurable chance to respond.")
        expect = {"blind_side": True, "no_contact": True, "reach_goal": True}
    elif variant == "never_seen_passes":
        s0 = (0.35, 5.5)
        script = [("park", 1.5)] + drive_to([(0.35, 0.5)], 1.0, s0)
        desc = ("Never seen, no conflict: a robot crosses our lane BEHIND our start after we have left. The camera "
                "never sees it and nothing should change.")
        expect = {"blind_side": True, "no_contact": True, "reach_goal": True}
    elif variant == "side_unavoidable":
        s0 = (2.2, 4.6)
        script = [("park", 0.9)] + drive_to([(2.2, 0.4)], 1.4, s0)
        desc = ("CONTROL (contact expected): a fast robot comes straight at our side from outside the field of "
                "view and is never visible before contact: unavoidable for one forward 70-degree camera.")
        expect = {"blind_side": True, "control_contact_expected": True}
    else:
        raise ValueError(variant)
    return Scenario(
        f"blind_side:{variant}", "blind_side", f"Blind-side entry: {variant.replace('_', ' ')}", desc + " "
        "Records first possible visibility, first detection, first avoidance command and remaining stopping "
        "distance. The planner gets no hidden actor state.",
        seed, synthetic_map("stress-arena-v1", 10.0, 6.0), start, goal,
        actors=[Actor("blind", s0, script)] + actors_extra, duration_s=25.0,
        expect=expect, params={"variant": variant},
    )


# ---------------------------------------------------------------------------- 5b. traffic while turning or holding
def turn_traffic(seed: int, variant: str = "approach") -> Scenario:
    """The rover starts facing AWAY from its goal, so it begins with a turn
    in place; a robot moves near it during the turn."""
    expect: Dict[str, Any] = {"no_contact": True, "reach_goal": True}
    if variant == "finish_turn":
        start, goal = (2.0, 2.5, math.pi), _goal(8.5, 2.5, 0.0)
        s0 = (4.1, 4.9)
        script = [("park", 0.2)] + drive_to([(4.1, 0.4)], 1.2, s0)
        desc = ("CONTROL (holding is best): while we turn in place, a robot crosses 2.1 m ahead of our "
                "position and is past our lane before the turn ends. Finishing the turn keeps a wide margin; "
                "a 'making room' move would be unnecessary.")
        expect["no_making_room"] = True
    elif variant == "approach":
        start, goal = (3.0, 2.5, math.pi), _goal(8.5, 2.5, 0.0)
        s0 = (6.8, 2.6)
        script = [("park", 0.3)] + drive_to([(0.5, 2.6)], 0.6, s0)
        desc = ("A robot behind us (out of view) drives straight at our position while we turn toward it. It "
                "becomes visible part-way through the turn; holding still would end in contact, so we must "
                "interrupt or finish the turn and move out of its way.")
    elif variant == "unavoidable":
        start, goal = (3.0, 2.5, 0.0), _goal(0.8, 2.5, math.pi)
        s0 = (3.0, 5.6)
        script = [("park", 0.4)] + drive_to([(3.0, 0.4)], 1.8, s0)
        desc = ("CONTROL (contact expected): while we begin a half turn, a fast robot (1.8 m/s) comes straight "
                "down at our side from outside the field of view. By the time it can be seen there is no room "
                "to get out of its way.")
        expect = {"control_contact_expected": True}
    else:
        raise ValueError(variant)
    return Scenario(
        f"turn_traffic:{variant}", "turn_traffic", f"Traffic while turning: {variant.replace('_', ' ')}",
        desc + " Options compared each cycle: finish the turn / hold, interrupt it, or a short "
        "clearance-increasing move (forward or reverse after the smallest turn).",
        seed, synthetic_map("stress-arena-v1", 10.0, 6.0), start, goal,
        actors=[Actor("traffic", s0, script, a_max=3.0)], duration_s=25.0, expect=expect,
        params={"variant": variant},
    )


# ---------------------------------------------------------------------------- 6. trap, wait and escape
GAP_MAP = synthetic_map(
    "stress-gaps-v1", 12.0, 6.0,
    obstacles=[{"name": "barrier", "type": "rect", "x_min": 5.0, "y_min": 1.85, "x_max": 5.6, "y_max": 4.15}],
    note="A free-standing barrier: a short route through the bottom gap and a long one over the top.")
BOTTOM_Y, TOP_Y = 0.92, 5.08


def trap(seed: int, variant: str = "bottom_opens") -> Scenario:
    bottom = (5.3, BOTTOM_Y)
    top = (5.3, TOP_Y)
    open_t = 7.0
    if variant == "bottom_opens":
        b_script = [("park", open_t)] + drive_to([(7.4, BOTTOM_Y), (7.6, 3.0)], 0.5, bottom)
        t_script: List[tuple] = []
        desc = "Robots park in both gaps (no route). At 7 s the bottom one drives out of the way."
    elif variant == "top_opens":
        b_script = []
        t_script = [("park", open_t)] + drive_to([(7.4, TOP_Y), (7.6, 3.2)], 0.5, top)
        desc = "Robots park in both gaps (no route). At 7 s the TOP one leaves: only the long way opens."
    else:
        raise ValueError(variant)
    return Scenario(
        f"trap:{variant}", "trap", f"Trap, wait and escape: {variant.replace('_', ' ')}",
        desc + " Checks: creeping toward contact while blocked, left/right route flapping, restart delay "
               "after the gap truly clears.",
        seed, GAP_MAP, (1.0, BOTTOM_Y, 0.0), _goal(11.0, BOTTOM_Y, 0.0),
        actors=[Actor("blocker_bottom", bottom, b_script), Actor("blocker_top", top, t_script)],
        duration_s=45.0, expect={"no_contact": True, "reach_goal": True, "trap": True},
        params={"open_t": open_t, "variant": variant},
    )


def wait_or_detour(seed: int, variant: str = "slow_leader") -> Scenario:
    """A robot drives through the short gap ahead of us, slower than us, then
    turns out of the way: waiting behind it is much faster than the long way."""
    s0 = (3.3, BOTTOM_Y)
    script = [("park", 0.3)] + drive_to([(7.2, BOTTOM_Y), (7.6, 3.4)], 0.3, s0)
    return Scenario(
        f"wait:{variant}", "trap", "Waiting is faster than the long way",
        "A robot drives through the short bottom gap ahead of us at 0.3 m/s, then turns out of the way. "
        "Following it and waiting is ~10 s faster than the long route over the top; the evaluation "
        "computes both from ground truth.",
        seed, GAP_MAP, (1.0, BOTTOM_Y, 0.0), _goal(11.0, BOTTOM_Y, 0.0),
        actors=[Actor("slow_leader", s0, script)], duration_s=50.0,
        expect={"no_contact": True, "reach_goal": True, "wait_better": True},
    )


# ---------------------------------------------------------------------------- 7. terrain versus time
TERRAIN_MAP = synthetic_map(
    "stress-terrain-v1", 12.0, 6.0,
    obstacles=[{"name": "divider", "type": "rect", "x_min": 5.4, "y_min": 2.3, "x_max": 6.6, "y_max": 3.0}],
    terrain=[{"name": "bump", "kind": "bump", "type": "rect", "x_min": 5.6, "y_min": 0.0, "x_max": 6.4, "y_max": 2.3}],
    note="Short route over a mapped bump (bottom) or a longer flat route over the top.")


def terrain(seed: int, limit: Optional[float] = None, force: str = "") -> Scenario:
    lim = {} if limit is None else {"bump": limit}
    fmap = TERRAIN_MAP
    if force == "bump":   # evaluation reference: the flat route walled off
        fmap = dict(TERRAIN_MAP, id="stress-terrain-bumponly-v1",
                    obstacles=TERRAIN_MAP["obstacles"] + [{"name": "wall_off_flat", "type": "rect", "x_min": 5.4,
                                                           "y_min": 3.0, "x_max": 6.6, "y_max": 6.0}])
    label = "unset" if limit is None else f"{limit:g}"
    return Scenario(
        f"terrain:limit={label}" + (f",force={force}" if force else ""), "terrain",
        f"Terrain versus time: bump limit {label}" + (" (bump route only)" if force else ""),
        "Two routes to the same pose: short over a mapped bump, longer on flat ground. "
        + ("No measured crossing speed: the bump must be treated as impassable." if limit is None else
           f"Measured crossing limit {limit:g} m/s.")
        + (" Reference run with the flat route walled off." if force else ""),
        seed, fmap, (1.0, 1.15, 0.0), _goal(11.0, 1.15, 0.0), duration_s=45.0,
        cfg={"navigation.terrain_crossing_speed_mps": lim},
        expect={"reach_goal": limit is not None or force != "bump", "terrain": True},
        params={"limit": limit, "force": force},
    )


# ---------------------------------------------------------------------------- 8. degraded run
def degraded(seed: int, variant: str = "all") -> Scenario:
    sc = three_futures(seed, "brakes")
    sc.case, sc.family, sc.title = f"degraded:{variant}", "degraded", "Degraded sensing and links"
    sc.description = ("The braking-robot crossing with frame-time jitter, dropped detections (random and in bursts), "
                      "a 1.0 s odometry dropout while driving, commands reaching the receiver one cycle late and "
                      "its feedback arriving three cycles late. SIMULATED latencies, not Jetson measurements.")
    sc.degrade = {"latency_s": 0.030, "latency_jitter_s": 0.020, "stamp_error_s": 0.005,
                  "drop_prob": 0.15, "burst_every_s": 3.0, "burst_len_s": 0.3,
                  "odom_dropout": (4.0, 5.0), "command_delay_cycles": 1, "feedback_delay_cycles": 3}
    sc.expect = {"no_contact": True, "reach_goal": True, "degraded": True}
    return sc


# ---------------------------------------------------------------------------- 9. shove recovery
SHOVE_MAP = synthetic_map(
    "stress-shove-v1", 8.0, 6.0,
    obstacles=[{"name": "post", "type": "rect", "x_min": 4.8, "y_min": 4.4, "x_max": 5.2, "y_max": 4.8}],
    note="Four practice AprilTags on the far wall and one on the side wall; positions are synthetic.")
#: id -> (x, y, facing rad).  Facing = direction the tag's face points.
SHOVE_TAGS = {1: (8.0, 1.2, math.pi), 2: (8.0, 3.0, math.pi), 3: (8.0, 4.8, math.pi),
              4: (5.5, 6.0, -math.pi / 2)}


def shove(seed: int, variant: str = "skid_visible") -> Scenario:
    """The rover drives along y=2 toward a goal near the tagged wall and is
    pushed sideways part-way.  Encoders, gyro and tag frames are simulated
    INDEPENDENTLY of each other; the estimator never sees ground truth."""
    rng = random.Random(f"shove:{seed}:{variant}")
    when_x = 4.4 + rng.uniform(-0.15, 0.15)
    loc: Dict[str, Any] = {
        "tags": {str(k): list(v) for k, v in SHOVE_TAGS.items()},
        "believed": {},             # tag id -> (dx, dy) survey error in the MAP the rover uses
        "frame_every": 2,           # a camera frame every 2 cycles (25 Hz)
        "tag_range_m": 5.0, "tag_max_view_deg": 70.0,
        "tag_noise_m": 0.02, "tag_noise_per_m": 0.012, "tag_noise_rad": 0.01,
        "shove": None, "blackout": None, "faults": {},
    }
    duration = 26.0
    title, desc = "", ""
    start, goal = (3.2, 2.0, 0.0), _goal(6.6, 2.0, 0.0, 0.15)
    expect: Dict[str, Any] = {"reach_goal": True, "no_contact": True, "localization": True}
    if variant in ("skid_visible", "skid_reacquire", "rotate", "small", "skid_large"):
        dy = {"small": 0.25, "skid_large": 2.3}.get(variant, 1.3)
        if variant == "skid_large":
            start, goal = (3.2, 1.4, 0.0), _goal(6.6, 1.4, 0.0, 0.15)
        dth = math.radians(50) if variant == "rotate" else 0.0
        loc["shove"] = {"when_x": when_x, "dy": dy, "dtheta": dth, "duration_s": 0.4,
                        "wheels_see": 0.10 if variant == "rotate" else 0.03}
        if variant == "skid_reacquire":
            loc["blackout"] = {"after_shove_s": (-0.3, 2.5)}
        if variant == "skid_large":
            # The pushing robot blocks the camera: the error arrives all at once.
            loc["blackout"] = {"after_shove_s": (-0.3, 1.0)}
        title = {"skid_visible": "Shoved sideways, tags in view",
                 "skid_reacquire": "Shoved sideways, tags reacquired 2.5 s later",
                 "rotate": "Shoved and spun: the gyro sees the turn, the wheels miss the slide",
                 "small": "Small 0.25 m nudge (normal fusion)",
                 "skid_large": "Shoved 2.3 m with the camera blocked: past the old outlier gate"}[variant]
        desc = (f"Pushed {dy:.2f} m sideways{' and turned 50 deg' if dth else ''} over 0.4 s while the wheel "
                f"encoders register {'10' if variant == 'rotate' else '3'} % of it."
                + (" The tags are out of view from just before the push until 2.5 s after it, so the push is "
                   "UNOBSERVABLE until then." if variant == "skid_reacquire" else "")
                + (" The pushing robot blocks the camera until 1.0 s after the push starts, so the tags come back "
                   "2.3 m from the estimate -- beyond the old 2.0 m outlier gate." if variant == "skid_large" else ""))
        expect["shove"] = True
        expect["expect_reset"] = variant != "small"
    elif variant == "bad_frames":
        loc["faults"] = {"wild_frame_at_s": 3.0, "wild_offset": [1.6, -0.6], "duplicate_every": 5,
                         "swap_every": 7, "conflict_frames_at_s": [4.0, 4.2], "conflict_offset": [0.0, 0.9]}
        title = "No shove: one wild tag solve, duplicated, reordered and conflicting frames"
        desc = ("No shove happens. One frame solves 1.7 m off, every 5th frame is delivered twice, every 7th "
                "pair arrives out of order, and two frames carry a second tag that disagrees by 0.9 m. "
                "Nothing here should reset the pose.")
        expect["expect_reset"] = False
    elif variant == "no_tags":
        loc["blackout"] = {"window_s": (2.0, 6.0)}
        title = "No-tag interval, no shove"
        desc = "The tags are hidden for 4 s while the rover drives on odometry; no shove. Nothing should reset."
        expect["expect_reset"] = False
    elif variant == "misplaced_tag":
        loc["believed"] = {"2": [0.0, 0.8]}
        loc["only_tags"] = [1, 2]
        start, goal = (3.4, 0.8, 0.0), _goal(6.6, 3.4, 0.0, 0.15)
        title = "Misconfigured practice map: tag 2 surveyed 0.8 m off"
        desc = ("The map the ROVER uses puts tag 2 0.8 m from where it really is (the simulator knows the truth). "
                "The rover starts seeing only the correct tag 1 and ends seeing only tag 2. Repeated sightings of "
                "tag 2 agree with each other, so on their own they look exactly like a shove. What the rover can "
                "detect: frames where tags 1 and 2 are seen TOGETHER disagree (no consensus) -- nothing else.")
        expect["expect_reset"] = None      # reported, not asserted: this is the limitation
    else:
        raise KeyError(variant)
    return Scenario(
        case=f"shove:{variant}", family="shove", title=title, description=desc, seed=seed,
        field=SHOVE_MAP, start=start, task=goal,
        duration_s=duration,
        cfg={"localization.require_tag_initialization": True},
        loc=loc, expect=expect, params={"variant": variant, "when_x": round(when_x, 3)})


# ---------------------------------------------------------------------------- registry
def gallery_cases() -> List[Tuple[str, Callable[[int], Scenario]]]:
    """The cases in the gallery (each run with every implementation)."""
    return [
        ("crowded_fuel:base", lambda s: crowded_fuel(s)),
        ("three_futures:clears", lambda s: three_futures(s, "clears")),
        ("three_futures:brakes", lambda s: three_futures(s, "brakes")),
        ("three_futures:reverses", lambda s: three_futures(s, "reverses")),
        ("parked_lost:stays", lambda s: parked_lost(s, "stays")),
        ("parked_lost:toward", lambda s: parked_lost(s, "toward")),
        ("parked_lost:away", lambda s: parked_lost(s, "away")),
        ("sporadic:base", lambda s: sporadic(s)),
        ("occlusion:sep=0.65,angle=0,rel=0,turn=0,r=0.35,scale=1", lambda s: occlusion(s, 0.65, 0, 0.0)),
        ("occlusion:sep=0.8,angle=90,rel=0.6,turn=1,r=0.35,scale=1", lambda s: occlusion(s, 0.8, 90, 0.6, True)),
        ("occlusion:stationary_turn", lambda s: stationary_turn(s)),
        ("blind_side:lost_never_reacquired", lambda s: blind_side(s, "lost_never_reacquired")),
        ("blind_side:reacquired", lambda s: blind_side(s, "reacquired")),
        ("blind_side:side_entry", lambda s: blind_side(s, "side_entry")),
        ("blind_side:never_seen_passes", lambda s: blind_side(s, "never_seen_passes")),
        ("blind_side:side_unavoidable", lambda s: blind_side(s, "side_unavoidable")),
        ("turn_traffic:finish_turn", lambda s: turn_traffic(s, "finish_turn")),
        ("turn_traffic:approach", lambda s: turn_traffic(s, "approach")),
        ("turn_traffic:unavoidable", lambda s: turn_traffic(s, "unavoidable")),
        ("trap:bottom_opens", lambda s: trap(s, "bottom_opens")),
        ("trap:top_opens", lambda s: trap(s, "top_opens")),
        ("wait:slow_leader", lambda s: wait_or_detour(s)),
        ("terrain:limit=unset", lambda s: terrain(s, None)),
        ("terrain:limit=0.2", lambda s: terrain(s, 0.2)),
        ("terrain:limit=0.6", lambda s: terrain(s, 0.6)),
        ("degraded:all", lambda s: degraded(s)),
    ] + [(c, (lambda v: lambda s: shove(s, v))(c.split(":", 1)[1])) for c in SHOVE_CASES]


def build(case: str, seed: int) -> Scenario:
    """Rebuild any case id (gallery or sweep) from its id and seed."""
    fam, _, rest = case.partition(":")
    if fam == "crowded_fuel":
        return crowded_fuel(seed, rest or "base")
    if fam == "three_futures":
        return three_futures(seed, rest)
    if fam == "parked_lost":
        return parked_lost(seed, rest)
    if fam == "sporadic":
        return sporadic(seed, rest or "base")
    if fam in ("occlusion", "occlusion_v1"):
        if rest == "stationary_turn":
            return stationary_turn(seed)
        kv = dict(p.split("=") for p in rest.split(","))
        return occlusion(seed, float(kv["sep"]), float(kv["angle"]), float(kv["rel"]), kv.get("turn") == "1",
                         float(kv.get("r", 0.35)), float(kv.get("scale", 1.0)), legacy=fam == "occlusion_v1")
    if fam == "blind_side":
        return blind_side(seed, rest)
    if fam == "trap":
        return trap(seed, rest)
    if fam == "turn_traffic":
        return turn_traffic(seed, rest)
    if fam == "wait":
        return wait_or_detour(seed, rest)
    if fam == "terrain":
        kv = dict(p.split("=") for p in rest.split(","))
        lim = None if kv["limit"] == "unset" else float(kv["limit"])
        return terrain(seed, lim, kv.get("force", ""))
    if fam == "degraded":
        return degraded(seed, rest)
    if fam == "shove":
        return shove(seed, rest)
    raise KeyError(case)


SHOVE_CASES = ("shove:skid_large", "shove:skid_visible", "shove:skid_reacquire", "shove:rotate", "shove:small",
               "shove:bad_frames", "shove:no_tags", "shove:misplaced_tag")


def sweep_cases() -> List[str]:
    """Behaviour / geometry sweeps (metrics only, no replay unless asked)."""
    cases = ["crowded_fuel:geom"]
    for sep in (0.6, 0.65, 0.7, 0.8, 0.9, 1.1):
        for angle, rel in ((0, 0.0), (0, 0.4), (45, 0.4), (90, 0.6)):
            for turn in (0, 1):
                cases.append(f"occlusion:sep={sep:g},angle={angle},rel={rel:g},turn={turn},r=0.35,scale=1")
    for r, scale in ((0.3, 1.0), (0.45, 1.0), (0.35, 0.92), (0.35, 1.08)):
        cases.append(f"occlusion:sep=0.7,angle=90,rel=0.6,turn=0,r={r:g},scale={scale:g}")
    cases += ["sporadic:base", "sporadic:far_close"]
    for lim in ("unset", "0.1", "0.15", "0.2", "0.3", "0.4", "0.6", "0.8"):
        cases.append(f"terrain:limit={lim}")
        if lim != "unset":
            cases.append(f"terrain:limit={lim},force=bump")
    return cases
