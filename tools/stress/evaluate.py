"""Evaluation of one stress run (EVALUATION ONLY: reads ground truth).

Self-contained on purpose: it does not use the production planner, follower
or crossing code, so changing those cannot change how they are judged.

Definitions (also in docs/STRESS_TESTS.md):

* **clearance** -- edge to edge: centre distance minus both radii (rover and
  robot), or rover edge to a mapped structure / field wall.  Contact = <= 0.
* **stopped** -- rover linear speed < 0.05 m/s and turn rate < 0.15 rad/s,
  after 0.5 s, before the task is done, excluding the deliberate dwell of
  confirming possession and scoring.  Split by the cause the decision record
  gives (no route, crossing hold, pose invalid, safety stop, search, ...).
* **avoidable stop** -- a stopped instant at which, with the TRUE future
  motion of every robot (which the rover could not know), EITHER continuing
  the route the follower was using would have kept >= 0.10 m clearance for
  the rest of the route (up to 20 s), OR a route around the robots' current positions would have
  kept that clearance and arrived no later than waiting did.  **necessary**
  -- neither was possible.  **policy** -- stopped because the pose was
  invalid (stopping is required).  **unclassified** -- the evaluation
  cannot tell (no route or goal known at that instant).
* **contact class** -- ``never_seen``: the robot was never in the camera's
  view before contact (a coverage limit of one 70 degree camera);
  ``seen_then_lost``: seen, then out of view > 1 s before contact (memory /
  prediction of unseen robots); ``in_view``: visible within 1 s of contact
  (a decision failure); ``structure``: a mapped structure or wall.
* **ID swap** -- a track id that followed robot A is later matched to
  robot B (truth association, greedy nearest within 0.8 m).
* **merge** -- two robots both visible to the camera and within 1.5 m of
  each other, but only one matched by a track, for >= 0.3 s.
* **false velocity after re-appearance** -- within 0.5 s of a robot being
  matched again after >= 0.3 s unmatched, its track's velocity is off by
  more than 0.5 m/s.
* **prediction error at horizon h** -- for a robot track at time T: its
  estimate at T extrapolated with ITS OWN velocity at T (what the tracker
  knew), compared with the robot's true position at T + h.
"""

from __future__ import annotations

import heapq
import json
import math
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple

HORIZONS = (0.5, 1.0, 2.0)
CLEAR_NEED = 0.10


def pct(vals: Sequence[float], p: float) -> Optional[float]:
    v = sorted(vals)
    if not v:
        return None
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


# ---------------------------------------------------------------------------- static geometry
def static_distance(field: Dict[str, Any], x: float, y: float) -> float:
    """Distance from a point to the nearest mapped structure or field wall."""
    L, W = field["field"]["length_m"], field["field"]["width_m"]
    best = min(x, y, L - x, W - y)
    for o in field.get("obstacles", []):
        if o["type"] == "rect":
            dx = max(o["x_min"] - x, 0.0, x - o["x_max"])
            dy = max(o["y_min"] - y, 0.0, y - o["y_max"])
            d = math.hypot(dx, dy) if (dx or dy) else -min(x - o["x_min"], o["x_max"] - x, y - o["y_min"], o["y_max"] - y)
        elif o["type"] == "circle":
            d = math.hypot(x - o["x"], y - o["y"]) - o["radius_m"]
        else:
            continue
        best = min(best, d)
    return best


def in_terrain(field: Dict[str, Any], x: float, y: float) -> bool:
    for z in field.get("terrain", []):
        if z["x_min"] <= x <= z["x_max"] and z["y_min"] <= y <= z["y_max"]:
            return True
    return False


# ---------------------------------------------------------------------------- simple kinematic rollout
def rollout(path: Sequence[Sequence[float]], pose: Tuple[float, float, float], nav: Dict[str, Any],
            horizon: float, dt: float = 0.05, v0: float = 0.0) -> List[Tuple[float, float, float]]:
    """Evaluation's own follower model: drive the path with the configured
    speed/accel/decel; a differential rover stops and turns in place at
    corners sharper than ``diff_turn_in_place_rad``.  Returns [(t, x, y)]."""
    vmax, acc, dec = nav["max_speed_mps"], nav["max_accel_mps2"], nav["max_decel_mps2"]
    om = nav["max_omega_radps"]
    diff = nav["drive_profile"] == "differential"
    pts = [tuple(p[:2]) for p in path]
    x, y, th = pose
    # drop path points already behind / under us
    while len(pts) > 1 and math.hypot(pts[0][0] - x, pts[0][1] - y) < 0.15:
        pts.pop(0)
    out = [(0.0, x, y)]
    t, v = 0.0, v0
    for px, py in pts:
        seg = math.hypot(px - x, py - y)
        if seg < 1e-6:
            continue
        want = math.atan2(py - y, px - x)
        turn = abs((want - th + math.pi) % (2 * math.pi) - math.pi)
        if diff and turn > nav["diff_turn_in_place_rad"]:
            # brake, turn in place
            while v > 0 and t < horizon:
                v = max(0.0, v - dec * dt)
                x += v * dt * math.cos(th)
                y += v * dt * math.sin(th)
                t += dt
                out.append((t, x, y))
            k = int(turn / om / dt) + 1
            for _ in range(k):
                t += dt
                out.append((t, x, y))
                if t >= horizon:
                    return out
        th = want
        s = 0.0
        while s < seg and t < horizon:
            left = seg - s
            vstop = math.sqrt(max(0.0, 2 * dec * left)) if (px, py) == pts[-1] else vmax
            v = min(vmax, v + acc * dt, vstop)
            step = min(left, v * dt) if v > 0 else 0.0
            if step <= 0 and left > 1e-3:
                v = min(vmax, acc * dt)
                step = min(left, v * dt)
            s += step
            x += step * math.cos(th)
            y += step * math.sin(th)
            t += dt
            out.append((t, x, y))
        if t >= horizon:
            break
        x, y = px, py
    return out


def trajectory_clear(traj, actor_at, radii, own_r, t_rel, need=CLEAR_NEED) -> Tuple[bool, float]:
    worst = math.inf
    for tt, x, y in traj:
        for name, (ax, ay) in actor_at(t_rel + tt).items():
            c = math.hypot(ax - x, ay - y) - own_r - radii[name]
            worst = min(worst, c)
    return worst >= need, worst


_STATIC_CACHE: Dict[Tuple[str, float, float], Tuple[int, int, List[List[bool]]]] = {}


def _static_grid(field, own_r: float, res: float, pad: float):
    key = (field.get("id", "") + str(len(field.get("obstacles", []))), own_r, res)
    if key not in _STATIC_CACHE:
        L, W = field["field"]["length_m"], field["field"]["width_m"]
        nx, ny = int(L / res) + 1, int(W / res) + 1
        grid = [[static_distance(field, i * res, j * res) >= own_r + pad for j in range(ny)] for i in range(nx)]
        _STATIC_CACHE[key] = (nx, ny, grid)
    return _STATIC_CACHE[key]


def astar(field, start, goal, blockers: List[Tuple[float, float, float]], own_r: float,
          res: float = 0.1, static_pad: float = 0.05) -> Optional[List[Tuple[float, float]]]:
    """Evaluation-only grid A* (8-connected) around mapped structures and
    robots at their CURRENT true positions; returns a waypoint path."""
    nx, ny, sgrid = _static_grid(field, own_r, res, static_pad)

    s = (int(round(start[0] / res)), int(round(start[1] / res)))
    g = (int(round(goal[0] / res)), int(round(goal[1] / res)))
    cache: Dict[Tuple[int, int], bool] = {}

    def ok(c):
        if c == s:
            return True
        v = cache.get(c)
        if v is None:
            i, j = c
            v = 0 <= i < nx and 0 <= j < ny and sgrid[i][j]
            if v:
                x, y = i * res, j * res
                for bx, by, br in blockers:
                    if (bx - x) ** 2 + (by - y) ** 2 < (own_r + br + CLEAR_NEED) ** 2:
                        v = False
                        break
            cache[c] = v
        return v

    if not ok(g):
        return None
    openq = [(0.0, s)]
    cost = {s: 0.0}
    prev: Dict[Tuple[int, int], Tuple[int, int]] = {}
    steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
    n = 0
    while openq and n < 80000:
        _, c = heapq.heappop(openq)
        n += 1
        if c == g:
            out = [c]
            while out[-1] in prev:
                out.append(prev[out[-1]])
            pts = [(i * res, j * res) for i, j in reversed(out)]
            simp = [pts[0]]
            for a, b, cc in zip(pts, pts[1:], pts[2:]):
                if (round(b[0] - a[0], 6), round(b[1] - a[1], 6)) != (round(cc[0] - b[0], 6), round(cc[1] - b[1], 6)):
                    simp.append(b)
            simp.append(pts[-1])
            return simp
        base = cost[c]
        for dx, dy, w in steps:
            nb = (c[0] + dx, c[1] + dy)
            if not ok(nb):
                continue
            nc = base + w
            if nc < cost.get(nb, math.inf):
                cost[nb] = nc
                prev[nb] = c
                heapq.heappush(openq, (nc + math.hypot(g[0] - nb[0], g[1] - nb[1]), nb))
    return None


def path_len(path) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))


# ---------------------------------------------------------------------------- association
def associate(row, radii) -> Dict[int, str]:
    """Track id -> actor name (greedy nearest, gate 0.8 m) using what the
    track said at T: estimate extrapolated by its own velocity."""
    pairs = []
    for tr in row["tracks"]:
        tid, x, y, vx, vy, vv, age, fresh, _conf = tr
        if fresh == "expired":
            continue
        px, py = (x + vx * age, y + vy * age) if vv else (x, y)
        for name, st in row["actors"].items():
            d = math.hypot(st[0] - px, st[1] - py)
            if d < 0.8:
                pairs.append((d, tid, name))
    pairs.sort()
    out: Dict[int, str] = {}
    used = set()
    for d, tid, name in pairs:
        if tid in out or name in used:
            continue
        out[tid] = name
        used.add(name)
    return out


# ---------------------------------------------------------------------------- main
def evaluate(raw: Dict[str, Any]) -> Dict[str, Any]:
    tl = raw["timeline"]
    dt = raw["dt"]
    own_r = raw["own_radius_m"]
    nav = raw["nav"]
    field = raw["field"]
    radii = {n: a["radius_m"] for n, a in raw["actors"].items()}
    done_at = raw["done_at"]
    end_t = done_at if done_at is not None else tl[-1]["t"]
    idx_of_t = {round(r["t"], 3): i for i, r in enumerate(tl)}

    def row_at(t: float):
        i = int(round(t / dt))
        if 0 <= i < len(tl):
            return tl[i]
        return None

    def actors_at(t: float) -> Dict[str, Tuple[float, float]]:
        r = row_at(t)
        if r is None:
            r = tl[-1]
        return {n: (s[0], s[1]) for n, s in r["actors"].items()}

    events: List[Dict[str, Any]] = [dict(e) for e in raw.get("events", [])]

    def ev(t, kind, label, source="evaluation", **kw):
        events.append({"t": round(t, 3), "kind": kind, "label": label, "source": source, **kw})

    # --- clearance / contact
    min_clear = math.inf
    min_clear_t = None
    min_static = math.inf
    contacts = 0
    contact_details: List[Dict[str, Any]] = []
    in_contact = False
    last_visible: Dict[str, float] = {}
    for r in tl:
        for n, st in (r.get("view") or {}).items():
            if st == "visible":
                last_visible[n] = r["t"]
        x, y = r["rover"][0], r["rover"][1]
        c_static = static_distance(field, x, y) - own_r
        min_static = min(min_static, c_static)
        worst = math.inf
        worst_n = None
        for n, s in r["actors"].items():
            c = math.hypot(s[0] - x, s[1] - y) - own_r - radii[n]
            if c < worst:
                worst, worst_n = c, n
        if worst < min_clear:
            min_clear, min_clear_t = worst, r["t"]
        hit = worst <= 0.0 or c_static <= 0.0
        if hit and not in_contact:
            contacts += 1
            if worst <= 0.0:
                # Who could have known?  'never_seen' = the robot was never in
                # the camera's view before contact (a coverage limit of one 70
                # degree camera, not a decision the software could change);
                # 'seen_then_lost' = it was seen, then left view >1 s before
                # contact (memory/prediction of unseen robots); 'in_view' = it
                # was visible within 1 s of contact (a decision failure).
                lv = last_visible.get(worst_n)
                cls = ("never_seen" if lv is None else "in_view" if r["t"] - lv <= 1.0 else "seen_then_lost")
                moving = abs(r["rover"][3]) > 0.05
                contact_details.append({"t": r["t"], "with": worst_n, "class": cls, "rover_moving": moving,
                                        "last_visible_t": lv})
                ev(r["t"], "contact", f"CONTACT with {worst_n} ({cls.replace('_', ' ')}"
                   f"{'' if moving else ', our rover stopped'})")
            else:
                contact_details.append({"t": r["t"], "with": "structure", "class": "structure", "rover_moving": True})
                ev(r["t"], "contact", "CONTACT (structure)")
        in_contact = hit
    if min_clear_t is not None and math.isfinite(min_clear):
        ev(min_clear_t, "closest", f"closest approach {min_clear:.2f} m")

    # --- paths, route and target switches
    paths: List[Tuple[float, List]] = []
    cur_path = None
    route_switches = 0
    sides: List[str] = []
    for r in tl:
        if "path" in r:
            p = r["path"]
            if p and cur_path and _route_differs(cur_path, p, r["rover"][0], r["rover"][1]):
                route_switches += 1
                ev(r["t"], "route_switch", f"route switch ({r.get('replan') or 'new path'})", "decision")
            if p:
                cur_path = p
                paths.append((r["t"], p))
                side = _barrier_side(field, p)
                if side and (not sides or sides[-1] != side):
                    sides.append(side)
    target_switches = 0
    prev_xy = None
    prev_key = None
    kept_notes = []
    for r in tl:
        xy = r.get("sel_xy")
        if r.get("kept") and (not kept_notes or kept_notes[-1][1] != r["kept"].split("(")[0]):
            kept_notes.append((r["t"], r["kept"].split("(")[0], r["kept"]))
            ev(r["t"], "target_kept", "kept current target: " + r["kept"], "decision")
        if xy is None:
            continue
        if prev_xy is not None and math.hypot(xy[0] - prev_xy[0], xy[1] - prev_xy[1]) > 0.8:
            target_switches += 1
            ev(r["t"], "target_switch", f"target switch -> {r['sel']} ({r.get('replan') or 'replan'})", "decision",
               why=r.get("replan"))
        prev_xy, prev_key = xy, r["sel"]

    # --- stops
    dwell_states = {"CONFIRM_POSSESSION", "SCORE"}
    stop_by_cause: Dict[str, float] = {}
    cls_by: Dict[str, float] = {"avoidable": 0.0, "necessary": 0.0, "policy": 0.0, "unclassified": 0.0}
    episodes: List[Dict[str, Any]] = []
    cur_ep = None
    goal_xy = None
    if raw["task"]["type"] == "goal":
        goal_xy = tuple(raw["task"]["pose"][:2])
    k_eval = 5
    stopped_idx = 0
    for i, r in enumerate(tl):
        if r["t"] < 0.5 or r["t"] > end_t:
            cur_ep = None
            continue
        v, om = r["rover"][3], r["rover"][4]
        stopped = v < 0.05 and abs(om) < 0.15 and r.get("routine") not in dwell_states and not r.get("holding_release")
        if raw["task"]["type"] == "goal" and goal_xy and math.hypot(r["rover"][0] - goal_xy[0], r["rover"][1] - goal_xy[1]) < 0.4:
            stopped = False   # final alignment at the goal
        if not stopped:
            cur_ep = None
            continue
        cause = _cause(r)
        stop_by_cause[cause] = stop_by_cause.get(cause, 0.0) + dt
        if cur_ep is None or cur_ep["cause"] != cause:
            cur_ep = {"start": r["t"], "end": r["t"], "cause": cause, "avoidable_s": 0.0, "necessary_s": 0.0,
                      "unclassified_s": 0.0, "policy_s": 0.0}
            episodes.append(cur_ep)
        cur_ep["end"] = r["t"]
        stopped_idx += 1
        if stopped_idx % k_eval:
            continue
        w = dt * k_eval
        if cause in ("pose_invalid",):
            cls = "policy"
        elif cause in ("search", "arrived_intermediate", "routine"):
            cls = None
        else:
            cls = _classify(raw, tl, i, cur_path, goal_xy, actors_at, radii, own_r, nav, field)
        if cls:
            cls_by[cls] += w
            cur_ep[cls + "_s"] += w
    for e in episodes:
        e["duration_s"] = round(e["end"] - e["start"] + dt, 3)
        if e["duration_s"] >= 0.3:
            ev(e["start"], "stop", f"stopped {e['duration_s']:.1f} s ({e['cause']}"
               + (f", avoidable {e['avoidable_s']:.1f} s" if e["avoidable_s"] else "") + ")", "evaluation",
               duration_s=e["duration_s"])
    longest_avoidable = max([e["avoidable_s"] for e in episodes] or [0.0])

    # --- association: ID swaps, merges, false velocity, visibility
    owner: Dict[int, Tuple[str, float]] = {}
    last_match: Dict[str, float] = {}
    unmatched_since: Dict[str, Optional[float]] = {n: 0.0 for n in radii}
    first_vis: Dict[str, float] = {}
    first_det: Dict[str, float] = {}
    lost_vis: Dict[str, int] = {n: 0 for n in radii}
    prev_status: Dict[str, str] = {}
    swaps = merges = false_vel = 0
    merge_run: Dict[Tuple[str, str], float] = {}
    reacq: Dict[str, float] = {}
    pred_err: Dict[float, List[float]] = {h: [] for h in HORIZONS}
    pos_err: List[float] = []
    stationary_speed: Dict[str, float] = {}
    assoc_rows: List[Dict[int, str]] = []
    for i, r in enumerate(tl):
        a = associate(r, radii)
        assoc_rows.append(a)
        matched = set(a.values())
        for n, st in r.get("view", {}).items():
            if n not in radii:
                continue
            if st == "visible" and n not in first_vis:
                first_vis[n] = r["t"]
                ev(r["t"], "first_visible", f"{n}: first possible camera view (ground truth)")
            if prev_status.get(n) == "visible" and st != "visible":
                lost_vis[n] += 1
                ev(r["t"], "lost_visibility", f"{n}: leaves camera view ({st})")
            prev_status[n] = st
        for tid, n in a.items():
            if n not in first_det:
                first_det[n] = r["t"]
                ev(r["t"], "first_detection", f"{n}: first matched track #{tid}", "decision")
            if tid in owner and owner[tid][0] != n and r["t"] - owner[tid][1] < 2.0 and owner[tid][0] in radii:
                swaps += 1
                ev(r["t"], "id_swap", f"ID SWAP: track #{tid} followed {owner[tid][0]}, now matches {n}")
            owner[tid] = (n, r["t"])
        for n in radii:
            if n in matched:
                if unmatched_since.get(n) is not None and r["t"] - unmatched_since[n] >= 0.3 and n in first_det \
                        and r["t"] > first_det[n] + 0.01:
                    reacq[n] = r["t"]
                    ev(r["t"], "recovery", f"{n}: matched again after {r['t'] - unmatched_since[n]:.1f} s")
                unmatched_since[n] = None
                last_match[n] = r["t"]
            elif unmatched_since.get(n) is None:
                unmatched_since[n] = r["t"]
        # false velocity right after re-acquisition
        for tid, n in a.items():
            if n in reacq and 0 <= r["t"] - reacq[n] <= 0.5:
                tr = next(t for t in r["tracks"] if t[0] == tid)
                if tr[5]:
                    s = r["actors"][n]
                    if math.hypot(tr[3] - s[2], tr[4] - s[3]) > 0.5:
                        false_vel += 1
                        ev(r["t"], "false_velocity", f"{n}: track #{tid} velocity off by "
                           f"{math.hypot(tr[3] - s[2], tr[4] - s[3]):.2f} m/s after re-appearance")
                        reacq.pop(n)
        # merges: two robots visible and close, one unmatched
        names = list(radii)
        for x1 in range(len(names)):
            for x2 in range(x1 + 1, len(names)):
                n1, n2 = names[x1], names[x2]
                s1, s2 = r["actors"][n1], r["actors"][n2]
                both = r["view"].get(n1) == "visible" and r["view"].get(n2) == "visible"
                close = math.hypot(s1[0] - s2[0], s1[1] - s2[1]) < 1.5
                one = (n1 in matched) != (n2 in matched)
                key = (n1, n2)
                if both and close and one:
                    merge_run.setdefault(key, r["t"])
                    if r["t"] - merge_run[key] >= 0.3 and merge_run[key] >= 0:
                        merges += 1
                        ev(merge_run[key], "merge", f"MERGE: {n1} and {n2} seen as one track")
                        merge_run[key] = -1e9
                elif merge_run.get(key, 0) >= 0:
                    merge_run.pop(key, None)
        # prediction error by horizon (every 5th cycle)
        if i % 5 == 0:
            for tr in r["tracks"]:
                tid, x, y, vx, vy, vv, age, fresh, _ = tr
                n = a.get(tid)
                if n is None or fresh != "recent":
                    continue
                s = r["actors"][n]
                pos_err.append(math.hypot((x + (vx * age if vv else 0)) - s[0], (y + (vy * age if vv else 0)) - s[1]))
                for h in HORIZONS:
                    fut = row_at(r["t"] + h)
                    if fut is None:
                        continue
                    fx, fy = fut["actors"][n][0], fut["actors"][n][1]
                    px = x + (vx * (age + h) if vv else 0.0)
                    py = y + (vy * (age + h) if vv else 0.0)
                    pred_err[h].append(math.hypot(px - fx, py - fy))
                if math.hypot(s[2], s[3]) < 0.02 and vv:
                    stationary_speed[n] = max(stationary_speed.get(n, 0.0), math.hypot(vx, vy))

    # --- maneuver evidence and brake onsets (ground truth)
    for n in radii:
        prev_v = None
        for r in tl[::5]:
            s = r["actors"][n]
            v = (s[2], s[3])
            sp = math.hypot(*v)
            if prev_v is not None:
                psp = math.hypot(*prev_v)
                if psp > 0.2 and sp < psp - 0.15 and not any(e["kind"] == "brake_onset" and e.get("actor") == n
                                                             and r["t"] - e["t"] < 1.0 for e in events):
                    ev(r["t"] - 0.1, "brake_onset", f"{n} starts braking (ground truth)", actor=n)
            prev_v = v
    prev_c = "none"
    for r in tl:
        c = r.get("cross") or "none"
        if c != prev_c and c in ("yield", "hold", "detour"):
            ev(r["t"], "maneuver", f"crossing: {c} -- {r.get('cross_why') or ''}"[:140], "decision")
        prev_c = c
    first_evidence = None
    for r in tl:
        if any(tr[5] for tr in r["tracks"]) and r.get("cross") in ("yield", "hold", "detour"):
            first_evidence = r["t"]
            ev(r["t"], "first_maneuver_evidence", "first cycle the tracked motion changed the decision", "decision")
            break

    out: Dict[str, Any] = {
        "case": raw["case"], "family": raw["family"], "seed": raw["seed"], "impl": raw["impl"],
        "outcome": raw["outcome"], "done_at_s": done_at,
        "contacts": contacts, "contact_details": contact_details, "min_clearance_m": _r(min_clear), "min_clearance_t": min_clear_t,
        "min_static_clearance_m": _r(min_static),
        "pickups": len(raw["pickups"]), "scores": len(raw["scores"]),
        "t_first_pickup_s": raw["pickups"][0]["t"] if raw["pickups"] else None,
        "t_first_score_s": raw["scores"][0]["t"] if raw["scores"] else None,
        "stopped_s": _r(sum(stop_by_cause.values())), "stopped_by_cause_s": {k: _r(v) for k, v in stop_by_cause.items()},
        "stop_class_s": {k: _r(v) for k, v in cls_by.items()},
        "longest_avoidable_stop_s": _r(longest_avoidable),
        "stop_episodes": [{k: (_r(v) if isinstance(v, float) else v) for k, v in e.items()} for e in episodes
                          if e["end"] - e["start"] >= 0.2],
        "route_switches": route_switches, "barrier_side_changes": max(0, len(sides) - 1), "sides": sides,
        "target_switches": target_switches, "target_kept_notes": [n[2] for n in kept_notes][:6],
        "id_swaps": swaps, "merges": merges, "false_velocity": false_vel,
        "lost_visibility": lost_vis, "first_visible_t": first_vis, "first_detection_t": first_det,
        "pred_err_m": {str(h): {"n": len(v), "median": _r(median(v)) if v else None, "p90": _r(pct(v, 0.9))}
                       for h, v in pred_err.items()},
        "pos_err_m": {"n": len(pos_err), "median": _r(median(pos_err)) if pos_err else None, "p90": _r(pct(pos_err, 0.9))},
        "stationary_track_max_speed": {k: _r(v) for k, v in stationary_speed.items()},
        "planning": raw["planning"], "wall_s": raw["wall_s"],
        "first_maneuver_evidence_t": first_evidence,
    }
    fam = raw["family"]
    if fam == "blind_side":
        out["blind_side"] = _blind(raw, tl, first_vis, first_det, actors_at, radii, own_r, nav, min_clear)
        for k, label in (("first_avoidance_t", "first avoidance command"),):
            if out["blind_side"].get(k) is not None:
                ev(out["blind_side"][k], "first_avoidance", label, "decision")
    if fam == "sporadic":
        out["sporadic"] = _spurious(tl, assoc_rows, radii, own_r)
    if fam in ("trap",):
        out["trap"] = _trap(raw, tl, paths, radii, own_r)
    if fam == "terrain":
        out["terrain"] = _terrain(raw, tl, paths, own_r)
    if fam == "degraded":
        out["degraded"] = _degraded(raw, tl)
    if fam == "crowded_fuel":
        out["fuel"] = {"pickups": raw["pickups"], "scores": [s["t"] for s in raw["scores"]]}
    out["checks"] = _checks(raw, out)
    out["passed"] = all(c["passed"] for c in out["checks"])
    events.sort(key=lambda e: e["t"])
    out["events"] = events
    return out


def _r(v, n=3):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(v, n)


def _cause(r) -> str:
    if not r["pose_valid"]:
        return "pose_invalid"
    if r.get("routine") == "SEARCH":
        return "search"
    if r.get("cross") == "hold" or (r.get("cross") == "yield" and (r.get("cap") or 0) <= 0.01):
        return "crossing_hold"
    st = r.get("stop") or ""
    if st == "arrived":
        return "arrived_intermediate"
    if st:
        return st
    if r.get("phase") == "turn_in_place":
        return "turn_in_place"
    if r.get("cross") == "yield":
        return "crossing_yield"
    return "other"


def _route_differs(a, b, x, y, tol: float = 0.30) -> bool:
    def seg_d(px, py, p, q):
        dx, dy = q[0] - p[0], q[1] - p[1]
        L = dx * dx + dy * dy
        u = 0.0 if L <= 0 else max(0.0, min(1.0, ((px - p[0]) * dx + (py - p[1]) * dy) / L))
        return math.hypot(px - p[0] - u * dx, py - p[1] - u * dy)
    # remaining part of a
    best_i, best_d = 0, math.inf
    for i, (p, q) in enumerate(zip(a, a[1:])):
        d = seg_d(x, y, p, q)
        if d < best_d:
            best_i, best_d = i, d
    ref = [(x, y)] + [tuple(p) for p in a[best_i + 1:]]
    if len(ref) < 2:
        return False
    for p, q in zip(b, b[1:]):
        for k in range(11):
            u = k / 10
            px, py = p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u
            if min(seg_d(px, py, r1, r2) for r1, r2 in zip(ref, ref[1:])) > tol:
                return True
    return False


def _barrier_side(field, path) -> Optional[str]:
    bars = [o for o in field.get("obstacles", []) if o.get("name") == "barrier"]
    if not bars:
        return None
    b = bars[0]
    for p, q in zip(path, path[1:]):
        for k in range(21):
            u = k / 20
            x, y = p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u
            if b["x_min"] <= x <= b["x_max"]:
                return "top" if y > b["y_max"] else "bottom" if y < b["y_min"] else None
    return None


def _classify(raw, tl, i, cur_path, goal_xy, actors_at, radii, own_r, nav, field) -> str:
    r = tl[i]
    pose = (r["rover"][0], r["rover"][1], r["rover"][2])
    t = r["t"]
    # time this stop actually lasted from here
    j = i
    while j + 1 < len(tl) and tl[j + 1]["rover"][3] < 0.05:
        j += 1
    wait_left = tl[j]["t"] - t
    path = cur_path
    horizon = 20.0   # the whole remaining route: progress that ends in a collision later is not "avoidable"
    if path:
        traj = rollout(path, pose, nav, horizon)
        ok, _ = trajectory_clear(traj, actors_at, radii, own_r, t)
        if ok:
            return "avoidable"
    goal = goal_xy
    if goal is None and r.get("sel_xy"):
        goal = tuple(r["sel_xy"])
    if goal is None:
        return "unclassified"
    blockers = [(x, y, radii[n]) for n, (x, y) in actors_at(t).items()]
    alt = astar(field, pose[:2], goal, blockers, own_r)
    if alt is None:
        return "necessary" if path else "unclassified"
    traj = rollout(alt, pose, nav, horizon)
    ok, _ = trajectory_clear(traj, actors_at, radii, own_r, t)
    if not ok:
        return "necessary"
    alt_time = path_len([pose[:2]] + list(alt)) / nav["max_speed_mps"]
    cur_time = path_len([pose[:2]] + [tuple(p) for p in (path or [])]) / nav["max_speed_mps"] if path else math.inf
    return "avoidable" if alt_time <= cur_time + wait_left else "necessary"


def _blind(raw, tl, first_vis, first_det, actors_at, radii, own_r, nav, min_clear) -> Dict[str, Any]:
    name = next(iter(radii))
    fv, fd = first_vis.get(name), first_det.get(name)
    res: Dict[str, Any] = {"actor": name, "first_possible_visibility_t": fv, "first_detection_t": fd}
    # contact time in the actual run
    contact_t = next((r["t"] for r in tl if math.hypot(r["actors"][name][0] - r["rover"][0],
                                                       r["actors"][name][1] - r["rover"][1]) - own_r - radii[name] <= 0), None)
    res["contact_t"] = contact_t
    # first avoidance command after first detection
    fa = None
    if fd is not None:
        prev = None
        goal = raw["task"].get("pose")
        for r in tl:
            if r["t"] < fd:
                prev = r
                continue
            if r["t"] > fd + 6.0 or (goal and math.hypot(r["rover"][0] - goal[0], r["rover"][1] - goal[1]) < 1.5):
                break
            req = r["req"][0] if r["req"] and r["req"][0] is not None else None
            preq = prev["req"][0] if prev and prev["req"] and prev["req"][0] is not None else None
            if r.get("cross") in ("yield", "hold", "detour") or str(r.get("replan")).startswith("path_obstructed") \
                    or (req is not None and preq is not None and req < preq - 0.05) or r.get("stop") in ("no_route", "imminent_collision"):
                fa = r["t"]
                break
            prev = r
    res["first_avoidance_t"] = fa
    if contact_t is not None:
        vis = [r["t"] for r in tl if r["t"] <= contact_t and (r.get("view") or {}).get(name) == "visible"]
        res["last_visible_before_contact_t"] = vis[-1] if vis else None
        if vis and fv is not None and contact_t - vis[-1] > 1.0:
            # Seen once, then lost, then it reached us without becoming visible again: judging
            # this against the FIRST sighting would blame the reaction to a robot we could not see.
            res["classification"] = (f"approached OUT OF VIEW: last visible {vis[-1]:.2f} s, contact {contact_t:.2f} s "
                                     "(coverage/memory limit, not a late reaction to a visible robot)")
            return res
    if fv is None or (contact_t is not None and fv > contact_t):
        res["classification"] = ("never visible before contact: unavoidable for this camera" if contact_t is not None
                                 else "never visible; no conflict")
        return res
    r0 = tl[int(round(fv / raw["dt"]))]
    v0 = r0["rover"][3]
    stop_d = v0 * v0 / (2 * nav["max_decel_mps2"])
    a0 = r0["actors"][name]
    gap = math.hypot(a0[0] - r0["rover"][0], a0[1] - r0["rover"][1]) - own_r - radii[name]
    res.update({"speed_at_first_visibility": round(v0, 3), "stopping_distance_m": round(stop_d, 3),
                "edge_gap_at_first_visibility_m": round(gap, 3), "gap_minus_stopping_m": round(gap - stop_d, 3)})
    # counterfactual: brake at max decel the instant it is first visible
    x, y, th = r0["rover"][0], r0["rover"][1], r0["rover"][2]
    v, t, worst = v0, 0.0, math.inf
    while t < 4.0:
        v = max(0.0, v - nav["max_decel_mps2"] * 0.02)
        x += v * 0.02 * math.cos(th)
        y += v * 0.02 * math.sin(th)
        t += 0.02
        ax, ay = actors_at(fv + t)[name]
        worst = min(worst, math.hypot(ax - x, ay - y) - own_r - radii[name])
    res["brake_at_first_visibility_min_clearance_m"] = round(worst, 3)
    if worst <= 0:
        res["classification"] = "unavoidable at first visibility (even braking at once)"
    elif contact_t is not None or min_clear <= 0:
        res["classification"] = "LATE SOFTWARE RESPONSE: contact was avoidable at first visibility"
    else:
        res["classification"] = "avoided"
    if fa is not None:
        res["response_latency_s"] = round(fa - fv, 3)
    return res


def _spurious(tl, assoc_rows, radii, own_r) -> Dict[str, Any]:
    """Cycles the crossing check yielded/held/detoured because of the FAR robot
    although nothing it could physically do in the next 1 s reached us."""
    from .actors import reachable_conflict
    far = "erratic_far"
    spurious = attributed = 0
    for i, r in enumerate(tl):
        if r.get("cross") not in ("yield", "hold", "detour") or r.get("cross_robot") is None:
            continue
        if assoc_rows[i].get(r["cross_robot"]) != far:
            continue
        attributed += 1
        pts = []
        for k in range(1, 51):
            if i + k < len(tl):
                f = tl[i + k]
                pts.append((k * 0.02, f["rover"][0], f["rover"][1]))
        if reachable_conflict(tuple(r["actors"][far]), pts, 3.0, own_r + radii[far]) is None:
            spurious += 1
    return {"far_robot_attributed_s": round(attributed * 0.02, 2), "spurious_far_brake_s": round(spurious * 0.02, 2),
            "note": "timed crossing only (swept mode has no per-robot attribution)"}


def _trap(raw, tl, paths, radii, own_r) -> Dict[str, Any]:
    from .scenarios import BOTTOM_Y, TOP_Y
    res: Dict[str, Any] = {}
    # creeping toward contact while no route
    creep = 0.0
    start = None
    for r in tl:
        if r.get("stop") == "no_route":
            gap = min(math.hypot(s[0] - r["rover"][0], s[1] - r["rover"][1]) - own_r - radii[n]
                      for n, s in r["actors"].items())
            if start is None:
                start = gap
            creep = max(creep, start - gap)
        else:
            start = None
    res["creep_toward_blocker_m"] = round(creep, 3)
    # true clear time of each gap and restart delay
    lanes = {"bottom": BOTTOM_Y, "top": TOP_Y}
    for side, ly in lanes.items():
        clear_t = None
        for r in tl:
            occ = any(4.3 <= s[0] <= 6.4 and abs(s[1] - ly) < own_r + radii[n] + 0.1 for n, s in r["actors"].items())
            if not occ and clear_t is None and r["t"] > 0.5:
                clear_t = r["t"]
            if occ:
                clear_t = None
        res[f"{side}_gap_clear_t"] = clear_t
    rs = next((r["t"] for r in tl if r["t"] > 1.0 and r["rover"][3] > 0.1 and r["rover"][0] > 1.3), None)
    res["moved_off_start_t"] = rs
    opened = [res[f"{s}_gap_clear_t"] for s in lanes if res[f"{s}_gap_clear_t"] is not None]
    if opened and rs is not None:
        res["restart_delay_s"] = round(rs - min(opened), 3)
    return res


def _terrain(raw, tl, paths, own_r) -> Dict[str, Any]:
    field = raw["field"]
    zone = (field.get("terrain") or [None])[0]
    over_bump = any(in_terrain(field, r["rover"][0], r["rover"][1]) for r in tl)
    plot = []
    if zone:
        for r in tl[::3]:
            front = r["rover"][0] + own_r
            plot.append([round(front - zone["x_min"], 3), r["req"][0], r["rover"][3], r["terrain"]])
    return {"route": "bump" if over_bump else "flat", "plot_front_from_ramp_req_meas_cap": plot,
            "ramp_x0": zone["x_min"] if zone else None, "ramp_x1": zone["x_max"] if zone else None}


def _degraded(raw, tl) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    first_invalid = next((i for i, r in enumerate(tl) if not r["pose_valid"] and r["t"] > 1.0), None)
    if first_invalid is not None:
        r = tl[first_invalid]
        res["first_invalid_t"] = r["t"]
        res["first_invalid_published_left_y"] = r["pub"][1]
        res["first_invalid_published_left_x"] = r["pub"][0]
        res["previous_published_left_y"] = tl[first_invalid - 1]["pub"][1]
        inval = [r2 for r2 in tl if not r2["pose_valid"] and r2["t"] >= r["t"]]
        res["max_translation_while_invalid"] = max(abs(r2["pub"][1]) + abs(r2["pub"][0]) for r2 in inval) if inval else None
        back = next((i for i in range(first_invalid, len(tl)) if tl[i]["pose_valid"]), None)
        if back is not None:
            res["recovered_t"] = tl[back]["t"]
            res["first_valid_published_left_y"] = tl[back]["pub"][1]
            res["previous_invalid_published_left_y"] = tl[back - 1]["pub"][1]
    statuses: Dict[str, int] = {}
    nondecr = True
    prev = None
    mism = 0
    for r in tl:
        statuses[r["ack"] or "none"] = statuses.get(r["ack"] or "none", 0) + 1
        if r["ack_hb"] is not None:
            if prev is not None and r["ack_hb"] < prev:
                nondecr = False
            prev = r["ack_hb"]
        if r["ack"] == "acknowledged" and r.get("ack_match") is False:
            mism += 1
    lag = [r["pub"][3] - r["applied"][3] for r in tl if r["applied"][3] >= 0 and r["pub"][3] is not None]
    res.update({"ack_status_cycles": statuses, "echo_heartbeat_nondecreasing": nondecr,
                "acknowledged_but_mismatched": mism,
                "receiver_applied_lag_cycles_median": median(lag) if lag else None})
    return res


def _checks(raw, out) -> List[Dict[str, Any]]:
    from .scenarios import build
    sc = build(raw["case"], raw["seed"])
    ex = sc.expect
    checks: List[Dict[str, Any]] = []

    def c(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
    if ex.get("no_contact"):
        c("no contact", out["contacts"] == 0, f"min clearance {out['min_clearance_m']} m")
    else:
        # Cases that test something else (tracking, blind-side timing) still must not hit a
        # robot our camera had seen.  A contact with a robot that was NEVER visible is reported
        # (gallery 'contacts' column, contact_details) but is a coverage limit, not a planner fault.
        seen = [d for d in out.get("contact_details") or [] if d["class"] != "never_seen"]
        never = len(out.get("contact_details") or []) - len(seen)
        c("no contact with a robot the camera had seen", not seen,
          f"{len(seen)} seen, {never} never visible (coverage limit)")
    if ex.get("reach_goal"):
        c("task done before timeout", raw["outcome"] == "done", raw["outcome"])
    if ex.get("scores"):
        c(f"scored {ex['scores']}", out["scores"] >= ex["scores"], f"{out['scores']} scored")
    if ex.get("tracking"):
        c("no ID swap", out["id_swaps"] == 0, str(out["id_swaps"]))
        c("no merged robots", out["merges"] == 0, str(out["merges"]))
        c("no false velocity after re-appearance", out["false_velocity"] == 0, str(out["false_velocity"]))
    if ex.get("stationary_track"):
        sp = out["stationary_track_max_speed"].get(ex["stationary_track"])
        c("parked robot's track stays still while we turn (< 0.25 m/s)", sp is not None and sp < 0.25, f"max {sp} m/s")
    if ex.get("blind_side"):
        b = out["blind_side"]
        c("no late software response", not b.get("classification", "").startswith("LATE"), b.get("classification", ""))
    if ex.get("trap"):
        t = out["trap"]
        c("no creeping toward a blocker while there is no route (< 0.10 m)", t["creep_toward_blocker_m"] < 0.10,
          f"{t['creep_toward_blocker_m']} m")
        c("no left/right flapping (<= 1 side change)", out["barrier_side_changes"] <= 1, str(out["sides"]))
        if t.get("restart_delay_s") is not None:
            c("restarts within 2 s of a gap truly clearing", t["restart_delay_s"] <= 2.0, f"{t['restart_delay_s']} s")
    if ex.get("wait_better"):
        c("waited instead of the long way round", "top" not in out["sides"], str(out["sides"]))
    if ex.get("terrain"):
        lim = sc.params.get("limit")
        if lim is None and not sc.params.get("force"):
            c("no measured limit: never drives over the bump", out["terrain"]["route"] == "flat", out["terrain"]["route"])
    if ex.get("degraded"):
        d = out["degraded"]
        c("translation published as exactly 0 on the first pose-invalid cycle",
          d.get("first_invalid_published_left_y") == 0.0 and d.get("first_invalid_published_left_x") == 0.0,
          f"left_y {d.get('first_invalid_published_left_y')} (previous {d.get('previous_published_left_y')})")
        c("no translation published while the pose is invalid", (d.get("max_translation_while_invalid") or 0) == 0.0,
          str(d.get("max_translation_while_invalid")))
        c("no acknowledged-but-mismatched feedback", d["acknowledged_but_mismatched"] == 0, str(d["acknowledged_but_mismatched"]))
        c("feedback heartbeat never goes backwards", d["echo_heartbeat_nondecreasing"], "")
        c("no old command resumed after recovery (|left_y| <= 0.1)",
          abs(d.get("first_valid_published_left_y") or 0.0) <= 0.1, str(d.get("first_valid_published_left_y")))
    return checks


def behaviour_fingerprint(raw: Dict[str, Any]) -> str:
    """sha256 over what the rover DID each cycle (pose and published axes),
    rounded to 1e-4.  Excludes wall-clock planning times, so the same code,
    case and seed give the same fingerprint on any machine."""
    import hashlib
    h = hashlib.sha256()
    for r in raw["timeline"]:
        h.update(json.dumps([round(r["t"], 3), [round(v, 4) for v in r["rover"][:3]],
                             [round(v, 4) if isinstance(v, float) else v for v in r["pub"]]]).encode())
    return h.hexdigest()
