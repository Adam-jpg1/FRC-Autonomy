"""K8: the team's PathPlanner navgrid as the Jetson planner's static map.

PathPlannerLib 2026.1.2 (LocalADStar, read from its sources jar) loads
navgrid.json as a set of blocked (col=x, row=y) cells of nodeSizeMeters and
plans the robot CENTRE as a point through them; it does not inflate them.
So both planners agree when the Jetson also keeps the centre out of every
blocked cell, without adding its footprint on top.
"""

import json
import math
import os
from pathlib import Path

import pytest

from frc_perception.field_geometry import bounds_only
from frc_perception.navgrid import NavGrid, NavGridError, load_navgrid
from frc_perception.planner import GridPlanner

NODE = 0.3


def _grid(blocked_cells, nx=20, ny=10, node=NODE):
    rows = [[(c, r) in blocked_cells for c in range(nx)] for r in range(ny)]
    return {"field_size": {"x": nx * node, "y": ny * node}, "nodeSizeMeters": node, "grid": rows}


def _planner(nav, res=0.1):
    geom = bounds_only(nav.length_m, nav.width_m)
    geom.navgrid = nav
    return GridPlanner(geom, res, robot_radius_m=0.6, safety_margin_m=0.1)


def test_parses_rows_as_y_and_columns_as_x():
    nav = NavGrid.from_dict(_grid({(3, 1)}))
    assert nav.blocked_at(3 * NODE + 0.01, 1 * NODE + 0.01)
    assert not nav.blocked_at(1 * NODE + 0.01, 3 * NODE + 0.01)
    assert nav.blocked_count == 1


@pytest.mark.parametrize("bad", [
    {"nodeSizeMeters": 0.3, "grid": []},
    {"nodeSizeMeters": -1, "grid": [[True]], "field_size": {"x": 1, "y": 1}},
    {"nodeSizeMeters": 0.3, "grid": [[True], [True, False]], "field_size": {"x": 1, "y": 1}},
])
def test_malformed_navgrids_are_rejected(bad):
    with pytest.raises(NavGridError):
        NavGrid.from_dict(bad)


def test_every_jetson_cell_overlapping_a_blocked_navgrid_cell_is_blocked():
    blocked = {(5, 4), (6, 4), (12, 2)}
    nav = NavGrid.from_dict(_grid(blocked))
    planner = _planner(nav)
    free = planner.clearance_grid([]) >= planner.required_clearance
    for i in range(planner.nx):
        for j in range(planner.ny):
            cx, cy = planner.center_of(i, j)
            half = planner.resolution / 2
            overlaps = any(
                c * NODE < cx + half and cx - half < (c + 1) * NODE
                and r * NODE < cy + half and cy - half < (r + 1) * NODE
                for c, r in blocked)
            if overlaps:
                assert not free[i, j], (i, j)


def test_free_navgrid_space_is_not_inflated_by_the_footprint():
    # One blocked cell; a Jetson cell 0.15 m from it is free although the
    # robot radius is 0.6 m: PathPlanner would drive there too.
    nav = NavGrid.from_dict(_grid({(10, 5)}))
    planner = _planner(nav)
    free = planner.clearance_grid([]) >= planner.required_clearance
    i, j = planner.cell_of(10 * NODE - 0.15, 5 * NODE + 0.15)
    assert free[i, j]


def test_routes_go_around_blocked_navgrid_cells_and_never_through_them():
    # A wall of blocked cells at x in [1.8, 2.1) with a gap at the top.
    blocked = {(6, r) for r in range(0, 8)}
    nav = NavGrid.from_dict(_grid(blocked, ny=16))  # 4.8 m wide: a 2.4 m gap above the wall
    planner = _planner(nav)
    result = planner.plan((0.9, 0.9), (4.5, 0.9), [])
    assert result.ok, result.reason
    for a, b in zip(result.path, result.path[1:]):
        n = int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.02) + 2
        for k in range(n):
            t = k / (n - 1)
            x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
            assert not nav.blocked_at(x, y), (x, y)
    assert max(p[1] for p in result.path) > 8 * NODE  # through the gap


def test_team_navgrid_loads_when_present():
    sibling = Path(__file__).resolve().parents[2] / "2026-rebuilt"
    team = Path(os.environ.get("TEAM_REPO", sibling)) / "src/main/deploy/pathplanner/navgrid.json"
    if not team.exists() and "TEAM_REPO" not in os.environ:
        team = Path(__file__).parent / "fixtures" / "7447-reviewed-grid.json"
    nav = load_navgrid(team)
    assert nav.source["sha256"] == "fd5c3580d0e0af4f29541009bd8114ad682b7a31607e0eab83563ebeeaf01526"
    assert (nav.cols, nav.rows, nav.node_m) == (56, 27, 0.3)
    assert nav.blocked_count == 605
    assert nav.length_m == pytest.approx(16.54) and nav.width_m == pytest.approx(8.07)


def test_app_attaches_the_navgrid_and_falls_back_without_it(tmp_path):
    from frc_perception.app import PerceptionApp
    from frc_perception.config import load_config
    from frc_perception.nt_io import SimulatedNT

    path = tmp_path / "navgrid.json"
    payload = _grid({(3, 3)}, nx=56, ny=27)
    payload["field_size"] = {"x": 16.54, "y": 8.07}
    path.write_text(json.dumps(payload))
    cfg = load_config("frc_7447")
    cfg.navigation.navgrid_path = str(path)
    app = PerceptionApp(cfg, nt=SimulatedNT())
    assert app.geometry.navgrid is not None and app.geometry.navgrid.blocked_count == 1
    assert app.geometry.summary()["navgrid"]["blocked_cells"] == 1

    cfg.navigation.navgrid_path = str(tmp_path / "missing.json")
    app = PerceptionApp(cfg, nt=SimulatedNT())
    assert app.geometry is not None and app.geometry.navgrid is None
