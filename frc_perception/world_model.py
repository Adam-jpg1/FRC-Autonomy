"""Persistent field-space world model: de-duplication, association, tracking.

This is deliberately OUR tracker rather than Ultralytics' -- see
``detector.py`` for why.  Tracking in field coordinates instead of image
coordinates buys three things that matter on a robot:

* the same object seen by two cameras is ONE object, not two IDs;
* an object stays in the same place while the robot spins, so a target
  does not evaporate when it leaves the frame;
* velocities come out in m/s in field coordinates, which is what
  navigation actually needs.

Pipeline per update, all pure functions of the inputs plus stored state:

    field observations (both cameras)
        -> cross-camera de-duplication (merge)
        -> association to existing tracks (gated nearest neighbor)
        -> position smoothing + velocity fit
        -> aging / expiry

VELOCITY
--------
Velocity is fitted by least squares over the RAW merged measurements in a
short window.  It is NOT computed by differencing the smoothed position:
the smoothing lags the truth by a fixed fraction, and differencing a
lagged signal against a less-lagged one biases speed low and can invert
its sign during direction changes.  ``tests/test_world_model.py`` pins
this behavior down with a constant-velocity object.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections import deque
from dataclasses import dataclass, replace as _replace
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from .alliance import is_obstacle, kind_for_class, role_for_hint
from .config import CLASS_ALLIANCE_HINT, WorldModelConfig
from .field_map import FieldMap
from .types import Alliance, FieldObservation, ObjectRole, Track, TrackFreshness

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cross-camera de-duplication
# ---------------------------------------------------------------------------


def merge_observations(
    observations: Sequence[FieldObservation],
    merge_distance_game_piece_m: float,
    merge_distance_robot_m: float,
    merge_distance_robot_same_camera_m: Optional[float] = None,
) -> List[FieldObservation]:
    """Collapse observations of the same physical object into one.

    Two observations merge when they are the same physical KIND (game piece
    or robot -- colour ignored, so two cameras disagreeing about a bumper's
    colour still see ONE robot) and lie within the kind's merge radius.
    Game pieces from the SAME camera never merge (a pile stays a pile).
    Across cameras matching is one-to-one and complete-link: a group holds
    at most one sighting per camera and every pair in it is within the
    radius, so there are no transitive chains (round-1 H2).

    The merged position is a confidence-weighted mean, which lets a
    confident close-range sighting dominate a marginal distant one, and
    the merged confidence is the MAXIMUM rather than the sum: seeing the
    same ball twice does not make it more certainly a ball, it just gives
    a better position.

    ``merge_distance_robot_same_camera_m`` (None = same as the cross-camera
    radius) applies to two ROBOT detections from the SAME camera.  One camera
    can see two bumper faces of one robot, which this still merges, but two
    robots driving past each other are about one bumper width (0.8-0.9 m)
    apart centre to centre and must stay two objects.
    """
    def radius(a: FieldObservation, b: FieldObservation) -> float:
        base = merge_distance_game_piece_m if a.role is ObjectRole.GAME_PIECE else merge_distance_robot_m
        return _pair_radius(a, b, base, merge_distance_robot_same_camera_m)

    # 1. Same camera.  Game pieces NEVER merge: one camera cannot see the
    #    same ball twice in a frame, so close balls are a pile (round-1 H2).
    #    Robots may: one camera can see two bumper faces of one robot
    #    (within the same-camera robot radius).
    groups: List[List[FieldObservation]] = []
    by_camera: Dict[str, List[FieldObservation]] = {}
    for obs in observations:
        by_camera.setdefault(obs.camera_id, []).append(obs)
    for cam_obs in by_camera.values():
        robots = [o for o in cam_obs if _kind(o) == "robot"]
        groups.extend([o] for o in cam_obs if _kind(o) != "robot")
        groups.extend(_join_groups([[o] for o in robots], radius, one_per_camera=False))

    # 2. Across cameras: one-to-one gated matching.  Groups join greedily
    #    by distance, only if they share no camera and EVERY pair of
    #    members is within the radius (complete link: no transitive chains).
    return [_combine(g) for g in _join_groups(groups, radius)]


def _cameras(group: List[FieldObservation]) -> set:
    cams: set = set()
    for o in group:
        cams.update(o.camera_id.split("+"))
    return cams


def _join_groups(groups: List[List[FieldObservation]], radius,
                 one_per_camera: bool = True) -> List[List[FieldObservation]]:
    groups = [list(g) for g in groups]
    while True:
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                a, b = groups[i], groups[j]
                if _kind(a[0]) != _kind(b[0]):
                    continue
                if one_per_camera and _cameras(a) & _cameras(b):
                    continue
                worst = 0.0
                ok = True
                for m in a:
                    for n in b:
                        d = math.hypot(m.x_field_m - n.x_field_m, m.y_field_m - n.y_field_m)
                        if d > radius(m, n):
                            ok = False
                            break
                        worst = max(worst, d)
                    if not ok:
                        break
                if ok and (best is None or worst < best[0]):
                    best = (worst, i, j)
        if best is None:
            return groups
        _, i, j = best
        groups[i].extend(groups[j])
        del groups[j]


def _pair_radius(a: FieldObservation, b: FieldObservation, radius: float,
                 same_camera_robot: Optional[float]) -> float:
    if (same_camera_robot is not None and _kind(a) == "robot"
            and set(a.camera_id.split("+")) & set(b.camera_id.split("+"))):
        return min(radius, same_camera_robot)
    return radius


def _kind(observation: FieldObservation) -> str:
    return kind_for_class(observation.class_name) or observation.class_name


def _hint(observation: FieldObservation) -> str:
    if observation.alliance_hint in ("red", "blue"):
        return observation.alliance_hint
    return CLASS_ALLIANCE_HINT.get(observation.class_name, "unknown")


def _combine(group: List[FieldObservation]) -> FieldObservation:
    if len(group) == 1:
        return group[0]
    hints = {_hint(o) for o in group} - {"unknown"}
    any_full = any(not o.partial for o in group)
    # A clipped view's centre is biased: a full view of the same robot wins.
    weights = [max(o.confidence * o.quality, 1e-6) * (0.05 if (o.partial and any_full) else 1.0)
               for o in group]
    total = sum(weights)
    x = sum(o.x_field_m * w for o, w in zip(group, weights)) / total
    y = sum(o.y_field_m * w for o, w in zip(group, weights)) / total
    best = max(group, key=lambda o: o.confidence * o.quality)
    return FieldObservation(
        camera_id="+".join(sorted({o.camera_id for o in group})),
        timestamp=max(o.timestamp for o in group),
        class_name=best.class_name,
        role=best.role,
        confidence=max(o.confidence for o in group),
        x_field_m=x,
        y_field_m=y,
        range_m=min(o.range_m for o in group),
        quality=max(o.quality for o in group),
        merged_count=sum(o.merged_count for o in group),
        frame_sequence=best.frame_sequence,
        # Cameras that disagree about colour contribute NO colour evidence.
        alliance_hint=hints.pop() if len(hints) == 1 else "unknown",
        projected_with_pose=best.projected_with_pose,
        visible_x_field_m=best.visible_x_field_m,
        visible_y_field_m=best.visible_y_field_m,
        extent_radius_m=_merged_extent(group, x, y),
        partial=not any_full,
    )


def _merged_extent(group: List[FieldObservation], x: float, y: float) -> Optional[float]:
    """Occupancy radius of a merged robot: every member's disc stays covered."""
    known = [o for o in group if o.extent_radius_m is not None]
    if not known:
        return None
    return max(math.hypot(o.x_field_m - x, o.y_field_m - y) + o.extent_radius_m for o in known)


# ---------------------------------------------------------------------------
# Velocity estimation
# ---------------------------------------------------------------------------


def fit_velocity(
    samples: Sequence[Tuple[float, float, float]],
    min_samples: int,
    min_span_s: float,
    max_speed_mps: float,
) -> Tuple[float, float, bool]:
    """Least-squares velocity from raw ``(t, x, y)`` samples.

    Returns ``(vx, vy, valid)``.  Invalid when there are too few samples,
    when they span too little time (where noise divided by a tiny dt
    explodes), or when the fitted speed is physically impossible -- an
    absurd velocity is worse than no velocity, because navigation would
    extrapolate on it.
    """
    if len(samples) < max(min_samples, 2):
        return (0.0, 0.0, False)
    times = [s[0] for s in samples]
    span = times[-1] - times[0]
    if span < min_span_s or span <= 0.0:
        return (0.0, 0.0, False)

    mean_t = sum(times) / len(times)
    denominator = sum((t - mean_t) ** 2 for t in times)
    if denominator <= 1e-12:
        return (0.0, 0.0, False)

    mean_x = sum(s[1] for s in samples) / len(samples)
    mean_y = sum(s[2] for s in samples) / len(samples)
    vx = sum((t - mean_t) * (s[1] - mean_x) for t, s in zip(times, samples)) / denominator
    vy = sum((t - mean_t) * (s[2] - mean_y) for t, s in zip(times, samples)) / denominator

    speed = math.hypot(vx, vy)
    if not math.isfinite(speed) or speed > max_speed_mps:
        return (0.0, 0.0, False)
    return (vx, vy, True)


def _line_fit(samples: Sequence[Tuple[float, float, float]]):
    """Least-squares lines x(t), y(t).  Returns (vx, vy, x_end, y_end, residuals)
    with the fitted position at the NEWEST sample time, or None if degenerate."""
    n = len(samples)
    mean_t = sum(s[0] for s in samples) / n
    den = sum((s[0] - mean_t) ** 2 for s in samples)
    if den <= 1e-12:
        return None
    mean_x = sum(s[1] for s in samples) / n
    mean_y = sum(s[2] for s in samples) / n
    vx = sum((s[0] - mean_t) * (s[1] - mean_x) for s in samples) / den
    vy = sum((s[0] - mean_t) * (s[2] - mean_y) for s in samples) / den
    residuals = [
        (s[1] - (mean_x + vx * (s[0] - mean_t)), s[2] - (mean_y + vy * (s[0] - mean_t)))
        for s in samples
    ]
    t_end = samples[-1][0]
    return vx, vy, mean_x + vx * (t_end - mean_t), mean_y + vy * (t_end - mean_t), residuals


@dataclass
class VelocityFit:
    vx: float = 0.0
    vy: float = 0.0
    valid: bool = False
    #: Time span of the samples actually used.
    span_s: float = 0.0
    samples_used: int = 0
    #: The full window was inconsistent and a shorter, newer one was used.
    maneuver: bool = False
    #: Fitted (lag-free) position at the newest sample; None if not valid.
    x: Optional[float] = None
    y: Optional[float] = None
    #: Per-axis residual variance of the model that was used (a noise
    #: sample for the online noise estimate); None if too few samples.
    residual_var: Optional[float] = None
    #: 1-sigma uncertainty of each velocity component (m/s), from the noise
    #: level and the time spread of the samples used.
    sigma_v: float = math.inf


def _solve3(m, v):
    """Solve a 3x3 linear system (Cramer); None if singular."""
    def det(a):
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    d = det(m)
    if abs(d) < 1e-15:
        return None
    out = []
    for col in range(3):
        a = [list(row) for row in m]
        for r in range(3):
            a[r][col] = v[r]
        out.append(det(a) / d)
    return out


def _knee_fit(samples, k: int):
    """Continuous two-segment fit with the velocity change at sample ``k``.

    Model per axis: p(t) = a + b (t - tk) + c max(0, t - tk).  Returns
    (rss, vx_after, vy_after, x_end, y_end) or None.
    """
    tk = samples[k][0]
    rows = [(1.0, s[0] - tk, max(0.0, s[0] - tk)) for s in samples]
    m = [[sum(r[i] * r[j] for r in rows) for j in range(3)] for i in range(3)]
    coeffs = []
    for axis in (1, 2):
        v = [sum(r[i] * s[axis] for r, s in zip(rows, samples)) for i in range(3)]
        c = _solve3(m, v)
        if c is None:
            return None
        coeffs.append(c)
    rss = 0.0
    for r, s in zip(rows, samples):
        for axis, c in zip((1, 2), coeffs):
            e = s[axis] - (c[0] + c[1] * r[1] + c[2] * r[2])
            rss += e * e
    t_end = samples[-1][0] - tk
    (ax, bx, cx), (ay, by, cy) = coeffs
    return rss, bx + cx, by + cy, ax + (bx + cx) * t_end, ay + (by + cy) * t_end


def _quad_fit(samples):
    """Constant-acceleration fit per axis.  Returns (rss, vx_end, vy_end, x_end, y_end)."""
    t_end = samples[-1][0]
    rows = [(1.0, s[0] - t_end, (s[0] - t_end) ** 2) for s in samples]
    m = [[sum(r[i] * r[j] for r in rows) for j in range(3)] for i in range(3)]
    coeffs = []
    for axis in (1, 2):
        c = _solve3(m, [sum(r[i] * s[axis] for r, s in zip(rows, samples)) for i in range(3)])
        if c is None:
            return None
        coeffs.append(c)
    rss = sum((s[axis] - (c[0] + c[1] * r[1] + c[2] * r[2])) ** 2
              for r, s in zip(rows, samples) for axis, c in zip((1, 2), coeffs))
    # Evaluated at the NEWEST sample (t - t_end = 0): velocity = b, position = a.
    return rss, coeffs[0][1], coeffs[1][1], coeffs[0][0], coeffs[1][0]


def fit_velocity_adaptive(
    samples: Sequence[Tuple[float, float, float]],
    min_samples: int,
    min_span_s: float,
    max_speed_mps: float,
    noise_m: float,
    threshold: float = 16.0,
    min_after: int = 2,
) -> VelocityFit:
    """Velocity that follows a brake or reversal instead of averaging over it.

    Two models are fitted to the raw samples in the window:

    1. one constant velocity (a straight line per axis),
    2. a velocity CHANGE at one of the sample times (a continuous bent
       line; every sample time with at least ``min_after`` newer samples is
       tried and the best kept) -- a sudden brake, reversal or collision,
    3. constant acceleration (a parabola) -- a gradual brake or speed-up.

    If model 2 or 3 reduces the squared residual by more than ``threshold``
    times the measurement variance ``noise_m**2``, the robot maneuvered and
    the reported velocity is the better of the two models' velocity at the
    newest sample.  Otherwise the
    straight-line fit over the whole window is used, exactly as for a
    parked or steadily moving robot.  ``threshold`` 16 is a false-alarm
    rate around 1e-3 per update for correctly-set ``noise_m``.

    The returned position is the fitted value at the newest sample: it has
    no smoothing lag.
    """
    fit = VelocityFit()
    need = max(min_samples, 2)
    if len(samples) < need:
        return fit
    span = samples[-1][0] - samples[0][0]
    if span < min_span_s or span <= 0.0:
        return fit
    line = _line_fit(samples)
    if line is None:
        return fit
    vx, vy, x_end, y_end, residuals = line
    rss1 = sum(rx * rx + ry * ry for rx, ry in residuals)
    used, maneuver = len(samples), False
    n = len(samples)
    rss_used, params = rss1, 2
    sigma2 = max(noise_m, 1e-4) ** 2
    if rss1 / sigma2 > threshold and len(samples) >= 2 + min_after:
        best = None
        for k in range(1, len(samples) - min_after):
            knee = _knee_fit(samples, k)
            if knee is not None and (best is None or knee[0] < best[1][0]):
                best = (k, knee)
        quad = _quad_fit(samples) if len(samples) >= 4 else None
        if quad is not None and (best is None or quad[0] < best[1][0]):
            best = (0, quad)
        if best is not None and (rss1 - best[1][0]) / sigma2 > threshold:
            k, (rss_used, vx, vy, x_end, y_end) = best
            used, maneuver, params = len(samples) - k, True, 3
    speed = math.hypot(vx, vy)
    if not math.isfinite(speed) or speed > max_speed_mps:
        return fit
    first = samples[len(samples) - used][0]
    residual_var = rss_used / (2.0 * (n - params)) if n - params >= 4 else None
    used_samples = samples[len(samples) - used:]
    mean_t = sum(s_[0] for s_ in used_samples) / used
    spread = sum((s_[0] - mean_t) ** 2 for s_ in used_samples)
    var = max(sigma2, residual_var or 0.0)
    sigma_v = math.sqrt(var / spread) if spread > 1e-12 else math.inf
    return VelocityFit(vx, vy, True, samples[-1][0] - first, used, maneuver, x_end, y_end,
                       residual_var, sigma_v)


# ---------------------------------------------------------------------------
# The world model
# ---------------------------------------------------------------------------


class _TrackState:
    """A track plus the private history used to fit its velocity."""

    __slots__ = ("track", "samples", "created", "extents", "last_full", "last_valid_fit", "velocities")

    def __init__(self, track: Track, created: float) -> None:
        self.track = track
        self.created = created
        self.samples: Deque[Tuple[float, float, float]] = deque()
        #: (time, occupancy radius, from a clipped view) of recent robot measurements.
        self.extents: List[Tuple[float, float, bool]] = []
        #: Time of the newest unclipped observation (None: never).
        self.last_full: Optional[float] = None
        #: Time of the newest observation that produced a valid velocity fit.
        self.last_valid_fit: Optional[float] = None
        #: (time, vx, vy) of recent valid robot velocity fits (turn rate).
        self.velocities: Deque[Tuple[float, float, float]] = deque()


class WorldModel:
    """Field-space tracks for game pieces and robots."""

    def __init__(self, cfg: WorldModelConfig, field_map: Optional[FieldMap] = None) -> None:
        self.cfg = cfg
        self.field_map = field_map
        self._states: Dict[int, _TrackState] = {}
        #: Expired robot tracks kept only for re-identification (never
        #: reported): see WorldModelConfig.reacquire_window_s.
        self._dormant: Dict[int, _TrackState] = {}
        self.reacquired = 0
        #: Unobserved robot tracks dropped as physically impossible duplicates.
        self.duplicates_shadowed = 0
        #: track_id -> update time at which its prediction overlapped a robot
        #: observed that cycle (see _shadow_excluded_duplicates).
        self._shadowed: Dict[int, float] = {}
        self._last_update: Optional[float] = None
        #: Online estimate of per-axis observation noise VARIANCE for robots,
        #: from the residuals of the best-fitting motion model.  Only ever
        #: RAISES the noise used by the maneuver test above the configured
        #: value: a camera noisier than configured must not turn noise into
        #: phantom maneuvers.
        self._robot_noise_var: Optional[float] = None
        self._robot_noise_n = 0
        self._next_id = itertools.count(1)
        #: Our alliance.  None == never told (legacy callers): a robot's role
        #: then follows its latest observation, as in v1.
        self.alliance: Optional[Alliance] = None
        #: Observations refused because they were older than their track.
        self.late_observations = 0

    def set_alliance(self, alliance: Alliance) -> None:
        """Roles are derived from CONFIRMED colour evidence and this."""
        self.alliance = alliance
        for state in self._states.values():
            self._resolve_role(state.track)

    # -- queries -----------------------------------------------------------

    @property
    def all_tracks(self) -> List[Track]:
        """Every live track, including unconfirmed ones (diagnostics only)."""
        return [state.track for state in self._states.values()]

    def tracks(self, role: Optional[ObjectRole] = None, now: Optional[float] = None) -> List[Track]:
        """Confirmed, sufficiently confident tracks, optionally by role."""
        results = []
        for state in self._states.values():
            track = state.track
            if role is not None and track.role is not role:
                continue
            if track.hit_count < self.cfg.min_hits_to_confirm:
                continue
            confidence = (
                track.confidence
                if now is None
                else self._decayed_confidence(track, now)
            )
            if confidence < self.cfg.min_report_confidence:
                continue
            results.append(track)
        return results

    def game_pieces(self, now: Optional[float] = None) -> List[Track]:
        return self.tracks(ObjectRole.GAME_PIECE, now)

    def opponents(self, now: Optional[float] = None) -> List[Track]:
        """Robots CONFIRMED as opposing (strategy, never collision)."""
        return self.tracks(ObjectRole.OPPONENT, now)

    def teammates(self, now: Optional[float] = None) -> List[Track]:
        return self.tracks(ObjectRole.FRIENDLY, now)

    def robots(self, now: Optional[float] = None) -> List[Track]:
        """EVERY physical robot: opponents, teammates and unknowns."""
        return [t for t in self.tracks(None, now) if t.role is not ObjectRole.GAME_PIECE]

    def obstacle_robots(self, now: Optional[float] = None) -> List[Track]:
        """Every robot that must be avoided -- ALL of them (v2).

        Collision avoidance is not alliance strategy: a teammate is exactly
        as solid as an opponent.  v1 excluded friendlies here; that was a
        collision hazard and is gone.  The legacy NetworkTables list keeps
        its v1 meaning through :meth:`non_friendly_robots`.
        """
        return self.robots(now)

    def collision_robots(self, now: float) -> List[Track]:
        """Robots the planner must keep clear of: every CONFIRMED robot track
        that has not expired, whatever its decayed confidence.

        ``robots()`` hides tracks whose confidence decayed below
        ``min_report_confidence`` (reporting).  For collision avoidance
        that is the wrong filter: a robot that just left the camera's view
        is still there as far as we know, until its track expires.
        """
        out = []
        for state in self._states.values():
            track = state.track
            if track.role is ObjectRole.GAME_PIECE or track.hit_count < self.cfg.min_hits_to_confirm:
                continue
            if self.freshness(track, now) is TrackFreshness.EXPIRED:
                continue
            if self.is_shadowed(track.track_id):
                continue
            out.append(track)
        return out

    def non_friendly_robots(self, now: Optional[float] = None) -> List[Track]:
        """v1 meaning of ``opponents_field_*``: opponents, plus unknown robots
        when ``treat_unknown_robots_as_obstacles`` is set.  Kept so existing
        roboRIO/dashboard clients see the same list they always did."""
        treat_unknown = self.cfg.treat_unknown_robots_as_obstacles
        return [t for t in self.robots(now) if is_obstacle(t.role, treat_unknown)]

    def freshness(self, track: Track, now: float) -> TrackFreshness:
        """Classify how much this track can still be trusted."""
        staleness = track.staleness(now)
        fresh_limit, expire_limit = self._timeouts(track.role)
        if (track.kind == "robot" and self.cfg.hold_parked_robot_s > expire_limit
                and track.velocity_valid and track.hit_count >= self.cfg.min_hits_to_confirm
                and math.hypot(track.vx, track.vy) <= self.cfg.hold_parked_max_speed_mps):
            expire_limit = self.cfg.hold_parked_robot_s
        if staleness <= fresh_limit:
            return TrackFreshness.RECENT
        if staleness <= expire_limit:
            return TrackFreshness.AGING
        return TrackFreshness.EXPIRED

    @property
    def robot_noise_m(self) -> float:
        """Noise used by the robot maneuver test: configured, or the online
        estimate if that is larger."""
        configured = self.cfg.measurement_noise_robot_m
        if self._robot_noise_var is None:
            return configured
        return max(configured, math.sqrt(self._robot_noise_var))

    # -- update ------------------------------------------------------------

    def update(self, observations: Sequence[FieldObservation], now: float) -> None:
        """Fold one cycle's observations in and age everything else out.

        Call this even with an EMPTY observation list -- that is how tracks
        age and expire when the cameras stop seeing things.
        """
        merged = merge_observations(
            self._filter_to_field(self._drop_late(observations)),
            self.cfg.merge_distance_game_piece_m,
            self.cfg.merge_distance_robot_m,
            self.cfg.merge_distance_robot_same_camera_m,
        )
        assignments, unmatched = self._associate(merged, now)
        unmatched = self._reacquire(unmatched, assignments)

        for track_id, observation in assignments.items():
            self._update_track(self._states[track_id], observation, now)
        created = [self._create_track(observation, now) for observation in unmatched]

        observed_ids = set(assignments) | {t.track_id for t in created if t is not None}
        self._shadow_excluded_duplicates(observed_ids, now)
        matched_ids = set(assignments)
        for state in self._states.values():
            if state.track.track_id not in matched_ids:
                state.track.misses += 1
            state.track.age = now - state.created
            # Display value only: decay is recomputed from
            # confidence_at_last_seen on every read, never compounded (H1).
            state.track.confidence = self._decayed_confidence(state.track, now)

        self._expire(now)

    def _shadow_excluded_duplicates(self, observed_ids, now: float) -> None:
        """Leave out of collision checks an unobserved robot track whose
        prediction cannot coexist with a robot observed this cycle.

        The collision-check position of a track that was not updated this
        cycle (last seen + velocity, capped at ``max_prediction_horizon_s``)
        closer than ``robot_exclusion_m`` to a robot observed this cycle is
        physically impossible as a SECOND robot there: either it is that
        robot seen again under a new ID (crowd seed 4: a stale copy kept
        extrapolating toward us and blocked every route), or the extrapolation
        is wrong and the robot is somewhere else.  Either way the observed
        track already covers that spot.  The stale track is kept (it may still
        be reacquired, and it is still reported as a robot that exists) but is
        not offered to the planner while the overlap lasts.
        """
        self._last_update = now
        limit = self.cfg.robot_exclusion_m
        if limit <= 0.0:
            return
        observed = [self._states[i].track for i in observed_ids
                    if i in self._states and self._states[i].track.kind == "robot"]
        for tid in [t for t in self._shadowed if t not in self._states]:
            del self._shadowed[tid]
        if not observed:
            return
        for tid, state in self._states.items():
            track = state.track
            if tid in observed_ids or track.kind != "robot":
                continue
            px, py = track.predict(now, self.cfg.max_prediction_horizon_s)
            if any(math.hypot(px - o.x, py - o.y) < limit for o in observed):
                if self._shadowed.get(tid) is None:
                    self.duplicates_shadowed += 1
                self._shadowed[tid] = now

    def is_shadowed(self, track_id: int) -> bool:
        """True while the track's prediction overlaps a robot observed in the
        latest update (it is left out of :meth:`collision_robots`)."""
        stamp = self._shadowed.get(track_id)
        return stamp is not None and stamp == self._last_update

    def _drop_late(self, observations: Iterable[FieldObservation]) -> List[FieldObservation]:
        """Refuse an observation older than the newest data on the track it
        would update.  A delayed frame must never rewind a track."""
        kept = []
        for observation in observations:
            kind = _kind(observation)
            gate = self._gate(observation.role if kind != "robot" else ObjectRole.OPPONENT)
            late = False
            for state in self._states.values():
                track = state.track
                if (track.kind or kind_for_class(track.class_name)) != kind:
                    continue
                if observation.timestamp < track.last_seen and math.hypot(
                    observation.x_field_m - track.x, observation.y_field_m - track.y
                ) <= gate:
                    late = True
                    track.late_observations += 1
                    break
            if late:
                self.late_observations += 1
                continue
            kept.append(observation)
        return kept

    def _filter_to_field(
        self, observations: Iterable[FieldObservation]
    ) -> List[FieldObservation]:
        """Drop observations that land outside the field.

        A projection well off the field means the pose, the mount angles or
        the range was wrong; keeping it would create a phantom obstacle.
        """
        if self.field_map is None:
            return list(observations)
        kept = []
        for observation in observations:
            if self.field_map.contains_point(
                observation.x_field_m, observation.y_field_m, self.cfg.field_margin_m
            ):
                kept.append(observation)
        return kept

    def _timeouts(self, role: ObjectRole) -> Tuple[float, float]:
        if role is ObjectRole.GAME_PIECE:
            return (self.cfg.fresh_timeout_game_piece_s, self.cfg.expire_timeout_game_piece_s)
        return (self.cfg.fresh_timeout_robot_s, self.cfg.expire_timeout_robot_s)

    def _gate(self, role: ObjectRole) -> float:
        return (
            self.cfg.gate_game_piece_m
            if role is ObjectRole.GAME_PIECE
            else self.cfg.gate_robot_m
        )

    def _max_speed(self, role: ObjectRole) -> float:
        return (
            self.cfg.max_speed_game_piece_mps
            if role is ObjectRole.GAME_PIECE
            else self.cfg.max_speed_robot_mps
        )

    def _associate(
        self, observations: Sequence[FieldObservation], now: float
    ) -> Tuple[Dict[int, FieldObservation], List[FieldObservation]]:
        """Greedy nearest-neighbor association with a per-class gate.

        Greedy (closest pair first) rather than optimal assignment: with
        the handful of objects an FRC camera sees, the two agree almost
        always, and greedy is trivial to reason about when it does not.
        Tracks are compared at their PREDICTED position so a moving robot
        associates correctly.
        """
        pairs: List[Tuple[float, int, int]] = []
        for observation_index, observation in enumerate(observations):
            for track_id, state in self._states.items():
                track = state.track
                if (track.kind or kind_for_class(track.class_name)) != _kind(observation):
                    continue
                if (track.kind == "robot"
                        and observation.timestamp - track.last_seen > self.cfg.max_prediction_horizon_s):
                    # A prediction capped at the horizon falls short of a robot
                    # that kept moving; _reacquire compares it against its
                    # full prediction with a gate that grows with time unseen.
                    continue
                # Predict to the OBSERVATION's time, not the cycle's.
                predicted_x, predicted_y = track.predict(
                    observation.timestamp, self.cfg.max_prediction_horizon_s
                )
                distance = math.hypot(
                    observation.x_field_m - predicted_x, observation.y_field_m - predicted_y
                )
                if distance <= self._gate(track.role):
                    pairs.append((distance, track_id, observation_index))

        pairs.sort()
        assignments: Dict[int, FieldObservation] = {}
        used_observations: set = set()
        for _distance, track_id, observation_index in pairs:
            if track_id in assignments or observation_index in used_observations:
                continue
            assignments[track_id] = observations[observation_index]
            used_observations.add(observation_index)

        unmatched = [
            observation
            for index, observation in enumerate(observations)
            if index not in used_observations
        ]
        return assignments, unmatched

    #: Window over which the TIGHTEST recent extent of a robot is kept: one
    #: clipped (partial) view right after a clear one does not inflate it,
    #: but a robot only ever seen clipped keeps the conservative radius.
    EXTENT_MEMORY_S = 1.0

    def _update_extent(self, state: "_TrackState", observation: FieldObservation) -> None:
        track = state.track
        vx, vy = observation.visible_x_field_m, observation.visible_y_field_m
        if vx is not None and vy is not None:
            track.visible_x, track.visible_y = vx, vy
        extent = observation.extent_radius_m
        if extent is None:
            return
        history = state.extents
        history.append((observation.timestamp, float(extent), bool(observation.partial)))
        cutoff = observation.timestamp - self.EXTENT_MEMORY_S
        history[:] = [e for e in history if e[0] >= cutoff]
        tightest = min(history, key=lambda e: e[1])
        track.radius_m = tightest[1]
        track.extent_partial = tightest[2]

    def _create_track(self, observation: FieldObservation, now: float) -> Track:
        track = Track(
            track_id=next(self._next_id),
            class_name=observation.class_name,
            role=observation.role,
            x=observation.x_field_m,
            y=observation.y_field_m,
            confidence=observation.confidence * observation.quality,
            confidence_at_last_seen=observation.confidence * observation.quality,
            last_seen=observation.timestamp,
            age=0.0,
            hit_count=1,
            kind=_kind(observation),
            observed_x=observation.x_field_m,
            observed_y=observation.y_field_m,
            last_frame=(observation.camera_id, observation.frame_sequence),
        )
        state = _TrackState(track, created=now)
        if not observation.partial:
            state.last_full = observation.timestamp
        self._add_vote(track, observation)
        self._resolve_role(track, observation)
        self._update_extent(state, observation)
        state.samples.append((observation.timestamp, observation.x_field_m, observation.y_field_m))
        self._states[track.track_id] = state
        return track

    def _update_track(self, state: _TrackState, observation: FieldObservation, now: float) -> None:
        track = state.track
        coast = (observation.partial and state.last_full is not None
                 and observation.timestamp - state.last_full <= self.cfg.partial_trust_window_s)
        if coast:
            px, py = track.predict(observation.timestamp, self.cfg.max_prediction_horizon_s)
            # Disagreement beyond the clipped-centre error bound means the
            # robot changed its motion: use the measurement after all.
            coast = math.hypot(observation.x_field_m - px,
                               observation.y_field_m - py) <= self.cfg.partial_consistency_m
        if coast:
            # Keep alive, refresh extent and colour; position follows the
            # track's own motion, not the biased clipped centre.
            if track.velocity_valid:
                lead = max(0.0, observation.timestamp - track.last_seen)
                track.x += track.vx * lead
                track.y += track.vy * lead
            decayed = self._decayed_confidence(track, observation.timestamp)
            track.last_seen = observation.timestamp
            track.hit_count += 1
            track.misses = 0
            track.confidence_at_last_seen = max(decayed, observation.confidence * observation.quality)
            track.confidence = track.confidence_at_last_seen
            track.last_frame = (observation.camera_id, observation.frame_sequence)
            self._add_vote(track, observation)
            self._update_extent(state, observation)
            self._resolve_role(track, observation)
            return
        if not observation.partial:
            state.last_full = observation.timestamp
        alpha = self.cfg.position_alpha
        track.x += alpha * (observation.x_field_m - track.x)
        track.y += alpha * (observation.y_field_m - track.y)
        decayed = self._decayed_confidence(track, observation.timestamp)
        track.last_seen = observation.timestamp
        track.hit_count += 1
        track.misses = 0
        track.confidence_at_last_seen = max(decayed, observation.confidence * observation.quality)
        track.confidence = track.confidence_at_last_seen
        track.observed_x, track.observed_y = observation.x_field_m, observation.y_field_m
        track.last_frame = (observation.camera_id, observation.frame_sequence)
        self._add_vote(track, observation)
        self._update_extent(state, observation)
        # A robot whose alliance becomes known must update its role rather
        # than keep an UNKNOWN classification -- and one whose colour
        # flickers keeps its ID and falls back to UNKNOWN, never to a guess.
        self._resolve_role(track, observation)

        state.samples.append((observation.timestamp, observation.x_field_m, observation.y_field_m))
        cutoff = observation.timestamp - self.cfg.velocity_window_s
        while state.samples and state.samples[0][0] < cutoff:
            state.samples.popleft()

        cfg = self.cfg
        if cfg.velocity_estimator == "window":
            vx, vy, valid = fit_velocity(
                list(state.samples), cfg.velocity_min_samples, cfg.velocity_min_span_s,
                self._max_speed(track.role),
            )
            track.vx, track.vy, track.velocity_valid = vx, vy, valid
            track.velocity_span_s = (state.samples[-1][0] - state.samples[0][0]) if valid else 0.0
            track.maneuver = False
            return
        if track.role is ObjectRole.GAME_PIECE:
            noise = cfg.measurement_noise_game_piece_m
        else:
            noise = self.robot_noise_m
        fit = fit_velocity_adaptive(
            list(state.samples), cfg.velocity_min_samples, cfg.velocity_min_span_s,
            self._max_speed(track.role), noise, cfg.maneuver_threshold,
        )
        sparse = (len(state.samples) < cfg.velocity_min_samples
                  or state.samples[-1][0] - state.samples[0][0] < cfg.velocity_min_span_s)
        if (not fit.valid and sparse and track.velocity_valid and track.kind == "robot"
                and state.last_valid_fit is not None
                and observation.timestamp - state.last_valid_fit <= cfg.velocity_hold_s):
            # Too few samples (a data gap: clipped views, occlusion, a lone
            # detection) is missing evidence, not evidence of a stop: keep the
            # last valid velocity until the window refills or the hold ends.
            return
        if fit.valid:
            state.last_valid_fit = observation.timestamp
        clipped_only = (cfg.clipped_drift_is_not_motion and track.kind == "robot" and fit.valid and state.samples
                        and (state.last_full is None or state.last_full < state.samples[0][0]))
        if clipped_only:
            # Every sample in the window is a clipped box.  A clipped centre
            # slides as the robot crosses the image edge (or WE turn), by up
            # to partial_consistency_m; motion within that over the window is
            # indistinguishable from the slide.  Report no motion, with the
            # slide as the velocity uncertainty, rather than a fabricated
            # velocity (live parked fixture: -0.38 m/s from a parked robot
            # while we turned, then "making room").  Faster motion is real.
            bound = cfg.partial_consistency_m / max(cfg.velocity_window_s, 1e-6)
            if math.hypot(fit.vx, fit.vy) < bound:
                fit = _replace(fit, vx=0.0, vy=0.0, maneuver=False, residual_var=None,
                                   sigma_v=max(fit.sigma_v, bound))
            else:
                fit = _replace(fit, residual_var=None)
        z = cfg.velocity_zero_below_sigma
        if (z > 0 and fit.valid and track.kind == "robot" and math.isfinite(fit.sigma_v)
                and math.hypot(fit.vx, fit.vy) < z * fit.sigma_v):
            fit = _replace(fit, vx=0.0, vy=0.0, maneuver=False)
        track.vx, track.vy, track.velocity_valid = fit.vx, fit.vy, fit.valid
        self._update_turn_rate(state, observation.timestamp, fit.valid and not fit.maneuver)
        track.velocity_span_s, track.maneuver = fit.span_s, fit.maneuver
        track.velocity_sigma = fit.sigma_v if fit.valid else math.inf
        if track.kind == "robot" and fit.residual_var is not None:
            # Slow EWMA (~100 updates); a few-sample fit over-fits, so
            # correct the best-of-models selection bias upward a little.
            sample = 1.15 * fit.residual_var
            self._robot_noise_n += 1
            gain = max(0.01, 1.0 / self._robot_noise_n)  # running mean, then EWMA
            prev = self._robot_noise_var
            self._robot_noise_var = sample if prev is None else prev + gain * (sample - prev)
        if fit.valid and track.kind == "robot":
            # The fitted line at the newest sample is the position estimate:
            # it has no smoothing lag, so predictions start from where the
            # robot IS, not where the EMA thinks it was.
            track.x, track.y = fit.x, fit.y

    def _update_turn_rate(self, state: "_TrackState", now: float, usable: bool) -> None:
        """Rate of change of a robot's velocity DIRECTION (0 when unknown).

        Measured between valid fits ``turn_rate_window_s`` apart while both
        speeds are above ``turn_rate_min_speed_mps``; a maneuver (brake,
        reversal) resets it -- a reversal is not a turn.
        """
        track, cfg = state.track, self.cfg
        if track.kind != "robot":
            return
        hist = state.velocities
        if not usable:
            hist.clear()
            track.turn_rate = 0.0
            return
        hist.append((now, track.vx, track.vy))
        while len(hist) > 1 and now - hist[1][0] >= cfg.turn_rate_window_s:
            hist.popleft()
        t0, vx0, vy0 = hist[0]
        dt = now - t0
        floor = cfg.turn_rate_min_speed_mps
        if (dt < 0.5 * cfg.turn_rate_window_s or math.hypot(vx0, vy0) < floor
                or math.hypot(track.vx, track.vy) < floor):
            track.turn_rate = 0.0
            return
        d = math.atan2(vx0 * track.vy - vy0 * track.vx, vx0 * track.vx + vy0 * track.vy)
        track.turn_rate = d / dt

    def _add_vote(self, track: Track, observation: FieldObservation) -> None:
        if track.kind != "robot":
            return
        hint = _hint(observation)
        if hint in ("red", "blue"):
            weight = max(0.0, observation.confidence * observation.quality)
            track.alliance_votes[hint] = track.alliance_votes.get(hint, 0.0) + weight
        total = sum(track.alliance_votes.values())
        best = max(track.alliance_votes, key=track.alliance_votes.get) if total else None
        if (
            best is not None
            and track.alliance_votes[best] >= self.cfg.alliance_confirm_weight
            and track.alliance_votes[best] >= self.cfg.alliance_confirm_ratio * total
        ):
            track.alliance = best
        else:
            track.alliance = "unknown"

    def _resolve_role(self, track: Track, observation: Optional[FieldObservation] = None) -> None:
        if track.kind != "robot":
            if observation is not None:
                track.role = observation.role
            return
        if self.alliance is None:
            # Legacy (never told our alliance): follow the observation.
            if observation is not None:
                track.role = observation.role
            return
        track.role = role_for_hint(track.alliance, self.alliance)

    def _decayed_confidence(self, track: Track, now: float) -> float:
        _fresh_limit, expire_limit = self._timeouts(track.role)
        staleness = max(0.0, track.staleness(now))
        if expire_limit <= 0.0:
            return 0.0
        base = track.confidence_at_last_seen
        if base is None:
            base = track.confidence
        return max(0.0, base * (1.0 - staleness / expire_limit))

    def clear_seen_empty(self, views: Sequence[Tuple[float, float, float, float]], now: float,
                         occluded=None) -> List[int]:
        """Delete robot tracks whose predicted position is in view but unseen.

        ``views``: (camera x, camera y, heading, horizontal FOV) in field
        coordinates for every camera that produced a frame this cycle.
        ``occluded(cx, cy, px, py, track_id)``: True when something (a mapped
        structure, another robot) blocks the line of sight -- not seeing a
        robot behind a wall is no evidence that it left.
        Returns the deleted track IDs.
        """
        cfg = self.cfg
        if cfg.clear_in_view_after_s is None or not views:
            return []
        margin = math.radians(cfg.view_clear_edge_margin_deg)
        deleted = []
        for track_id, state in list(self._states.items()):
            track = state.track
            if track.kind != "robot" or now - track.last_seen < cfg.clear_in_view_after_s:
                continue
            if (track.velocity_valid and math.hypot(track.vx, track.vy) > cfg.view_clear_moving_mps
                    and now - track.last_seen > cfg.max_prediction_horizon_s):
                # Its prediction stopped at the horizon cap while the robot
                # kept moving: "not seen at the predicted spot" says nothing
                # about where it is (turn_traffic:approach seed 2 deleted a
                # robot that was driving at us just outside the view).
                continue
            px, py = track.predict(now, cfg.max_prediction_horizon_s)
            for cx, cy, heading, hfov in views:
                rng = math.hypot(px - cx, py - cy)
                bearing = abs(math.atan2(math.sin(math.atan2(py - cy, px - cx) - heading),
                                         math.cos(math.atan2(py - cy, px - cx) - heading)))
                half = math.asin(min(1.0, cfg.view_clear_robot_half_width_m / rng)) if rng > 0 else math.pi
                if 0.5 <= rng <= cfg.view_clear_range_m and bearing + half <= hfov / 2.0 - margin:
                    if occluded is not None and occluded(cx, cy, px, py, track_id):
                        continue
                    del self._states[track_id]
                    deleted.append(track_id)
                    break
        return deleted

    def _expire(self, now: float) -> None:
        expired = [
            track_id
            for track_id, state in self._states.items()
            if self.freshness(state.track, now) is TrackFreshness.EXPIRED
        ]
        window = self.cfg.reacquire_window_s
        for track_id in expired:
            state = self._states.pop(track_id)
            if window > 0 and state.track.kind == "robot":
                self._dormant[track_id] = state
        for track_id in [i for i, s in self._dormant.items() if now - s.track.last_seen > window]:
            del self._dormant[track_id]

    def _reacquire(self, unmatched: List[FieldObservation],
                   assignments: Dict[int, FieldObservation]) -> List[FieldObservation]:
        """Revive a dormant robot track for an unmatched robot observation.

        Only an observation within a gate around the dormant track's OWN
        predicted position qualifies (the gate grows slowly with time unseen);
        the nearest pair wins and each track and observation is used once.

        A robot track that is still live but unseen for longer than
        ``max_prediction_horizon_s`` gets the same treatment: ordinary
        association compares against a prediction capped at that horizon,
        which falls short of a robot that kept driving through a blind gap
        (front camera -> unseen side -> rear camera) and made a second ID.
        """
        cfg = self.cfg
        stale_live = {
            tid: state for tid, state in self._states.items()
            if tid not in assignments and state.track.kind == "robot"
            and any(o.timestamp - state.track.last_seen > cfg.max_prediction_horizon_s
                    for o in unmatched)
        }
        if (not self._dormant and not stale_live) or not unmatched:
            return unmatched
        candidates = dict(self._dormant)
        candidates.update(stale_live)
        pairs = []
        for oi, obs in enumerate(unmatched):
            if _kind(obs) != "robot":
                continue
            for tid, state in candidates.items():
                track = state.track
                if tid in stale_live and obs.timestamp - track.last_seen <= cfg.max_prediction_horizon_s:
                    continue
                unseen = max(0.0, obs.timestamp - track.last_seen)
                if unseen > cfg.reacquire_window_s:
                    continue
                px, py = track.predict(obs.timestamp, cfg.reacquire_window_s)
                gate = min(cfg.reacquire_max_gate_m, cfg.gate_robot_m + cfg.reacquire_gate_growth_mps * unseen)
                d = math.hypot(obs.x_field_m - px, obs.y_field_m - py)
                if d <= gate:
                    pairs.append((d, tid, oi))
        used_obs = set()
        used_tracks = set()
        for _d, tid, oi in sorted(pairs):
            if tid in used_tracks or oi in used_obs:
                continue
            used_tracks.add(tid)
            state = self._dormant.pop(tid) if tid in self._dormant else self._states[tid]
            obs = unmatched[oi]
            track = state.track
            # Restart the motion history: samples from before the gap would
            # fit a velocity across it.
            # The long extrapolation is an identity hypothesis only. Blending
            # it into the first measured position after a blind gap offsets
            # collision occupancy by up to half the gate at default alpha.
            track.x, track.y = obs.x_field_m, obs.y_field_m
            track.vx = track.vy = track.turn_rate = 0.0
            track.velocity_valid = False
            track.velocity_sigma = math.inf
            state.last_valid_fit = state.last_full = None
            state.velocities.clear()
            state.samples.clear()
            state.extents.clear()
            self._states[tid] = state
            assignments[tid] = obs
            used_obs.add(oi)
            self.reacquired += 1
        return [o for i, o in enumerate(unmatched) if i not in used_obs]

    def apply_frame_correction(self, delta: Tuple[float, float, float]) -> int:
        """Move every track by a small correction of the field frame.

        Unlike :meth:`reproject` (a reset), the whole history moves
        rigidly, so velocities stay valid (rotated with the frame).
        Returns the number of tracks moved.
        """
        dx, dy, dth = delta
        c, s = math.cos(dth), math.sin(dth)

        def move(x: float, y: float) -> Tuple[float, float]:
            return dx + c * x - s * y, dy + s * x + c * y

        moved = 0
        for state in list(self._states.values()) + list(self._dormant.values()):
            track = state.track
            track.x, track.y = move(track.x, track.y)
            if track.observed_x is not None and track.observed_y is not None:
                track.observed_x, track.observed_y = move(track.observed_x, track.observed_y)
            if track.visible_x is not None and track.visible_y is not None:
                track.visible_x, track.visible_y = move(track.visible_x, track.visible_y)
            moved_samples = [(t, *move(x, y)) for t, x, y in state.samples]
            state.samples.clear()
            state.samples.extend(moved_samples)
            track.vx, track.vy = c * track.vx - s * track.vy, s * track.vx + c * track.vy
            # Turn rate compares velocity directions in the same frame.
            if dth and state.velocities:
                state.velocities = deque((t, c * vx - s * vy, s * vx + c * vy)
                                         for t, vx, vy in state.velocities)
            moved += 1
        return moved

    def reproject(self, delta: Tuple[float, float, float], since: Optional[float]) -> Dict[str, int]:
        """Move tracks observed with a pose that turned out to be wrong.

        ``delta`` = (x, y, theta) maps a point placed with the OLD
        odometry-to-field correction to the corrected field frame.  Only
        observations taken after ``since`` (the last capture time the pose
        was confirmed by tags) are affected; a track last seen before that
        was placed with a good pose and is left alone.  Velocity samples
        from before ``since`` cannot be mixed with moved ones, so they are
        dropped and the velocity is re-estimated from scratch.
        """
        dx, dy, dth = delta
        c, s = math.cos(dth), math.sin(dth)

        def move(x: float, y: float) -> Tuple[float, float]:
            return dx + c * x - s * y, dy + s * x + c * y

        moved = kept = 0
        for state in self._states.values():
            track = state.track
            if since is not None and (track.last_seen or -math.inf) <= since:
                kept += 1
                continue
            moved += 1
            track.x, track.y = move(track.x, track.y)
            if track.observed_x is not None and track.observed_y is not None:
                track.observed_x, track.observed_y = move(track.observed_x, track.observed_y)
            if track.visible_x is not None and track.visible_y is not None:
                track.visible_x, track.visible_y = move(track.visible_x, track.visible_y)
            samples = [(t, *move(x, y)) for t, x, y in state.samples if since is None or t > since]
            state.samples.clear()
            state.samples.extend(samples)
            track.vx = track.vy = 0.0
            track.velocity_valid = False
            track.velocity_span_s = 0.0
            track.velocity_sigma = math.inf
            track.turn_rate = 0.0
            state.velocities.clear()
            state.last_valid_fit = None
        # Identity memory relies on the track's motion in the old frame.
        self._dormant.clear()
        if moved:
            logger.warning("world model: %d track(s) reprojected after a pose reset (%d untouched)",
                           moved, kept)
        return {"reprojected": moved, "untouched": kept}

    def clear(self) -> None:
        """Drop every track.

        Called when the pose becomes invalid: field-space tracks recorded
        against a bad pose are worse than no tracks at all.
        """
        if self._states:
            logger.info("world model: cleared %d tracks", len(self._states))
        self._states.clear()
        self._shadowed.clear()
        self._dormant.clear()


__all__ = ["VelocityFit", "WorldModel", "fit_velocity", "fit_velocity_adaptive", "merge_observations"]
