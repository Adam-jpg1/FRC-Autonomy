"""A monotonic fake clock makes nested routing costs reproducible."""
import pytest

from frc_perception.config import NavigationConfig
from frc_perception.field_geometry import bounds_only
from frc_perception.planner import PlanResult
from frc_perception.planning_navigator import PlanningNavigator, Candidate
from frc_perception.types import LocalizationSource, Pose2d, PoseEstimate


def setup_nav(monkeypatch):
    clock = [0.]
    nav = PlanningNavigator(NavigationConfig(shared_route_budget=True, search_point_field=(8., 4.)),
                            bounds_only(16., 8.), clock=lambda: clock[0])
    pose = PoseEstimate(pose=Pose2d(2., 4., 0.), valid=True,
                        source=LocalizationSource.EXTERNAL, timestamp=0.)
    monkeypatch.setattr(nav, "_candidates", lambda *_: [Candidate("fuel:1", "fuel_pocket", 5., 4.)])
    return nav, pose, clock


@pytest.mark.parametrize("first_cost, expected", [(.015, [.020, .005]), (.023, [.020])])
def test_failed_primary_and_search_share_time(monkeypatch, first_cost, expected):
    nav, pose, clock = setup_nav(monkeypatch)
    budgets = []

    def attempt(*args, deadline_s, **kw):
        budgets.append(deadline_s)
        clock[0] += first_cost if len(budgets) == 1 else .001
        return PlanResult(False, reason="blocked")

    monkeypatch.setattr(nav.planner, "plan", attempt)
    m = nav.plan(pose, [], [], 0.)
    assert not m.vx_mps and not m.vy_mps
    assert budgets == pytest.approx(expected)
    assert nav.last_decision["route_budget"]["calls"] == len(expected)
    assert nav.last_decision["deadline_missed"] == (first_cost > .02)
    if first_cost > .02:
        assert nav.last_decision["route_budget"]["deferred"] == ["search_point"]
    nav.plan(pose, [], [], .05)
    assert budgets[len(expected)] == pytest.approx(.020)


def test_hysteresis_does_not_repeat_current_route(monkeypatch):
    nav, pose, clock = setup_nav(monkeypatch)
    nav.cfg.target_min_dwell_s = 3.
    nav.plan(pose, [], [], 0.)
    assert nav.active is not None
    monkeypatch.setattr(nav, "_candidates", lambda *_: [
        Candidate("fuel:1", "fuel_pocket", 5., 4.),
        Candidate("fuel:2", "fuel_pocket", 7., 4., desirability=100.)])
    nav.plan(pose, [], [], 1.)
    assert nav.last_decision["selected"] == "fuel:1"
    assert nav.last_decision["plans_this_cycle"] == 2


@pytest.mark.parametrize("clear", [True, False])
def test_candidate_cost_consumes_budget_and_reuse_requires_clearance(monkeypatch, clear):
    nav, pose, clock = setup_nav(monkeypatch)
    nav.cfg.planning_deadline_s = .010
    nav.plan(pose, [], [], 0.)
    initial = nav.active.plan_id

    def slow_candidates(*args):
        clock[0] += .012
        return [Candidate("fuel:1", "fuel_pocket", 5., 4.)]

    monkeypatch.setattr(nav, "_candidates", slow_candidates)
    monkeypatch.setattr(nav, "_path_still_valid", lambda *_: (clear, "" if clear else "path_obstructed"))
    m = nav.plan(pose, [], [], 1.)
    assert nav.last_decision["route_budget"]["calls"] == 0
    assert nav.last_decision["deadline_missed"]
    if clear:
        assert nav.active.plan_id == initial
    else:
        assert nav.active is None
        assert not m.vx_mps and not m.vy_mps
