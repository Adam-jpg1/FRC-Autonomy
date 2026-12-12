"""H2 (round 1): a pile of fuel seen by ONE camera must stay a pile.

Single-link merging chained ten balls 0.16 m apart into one observation, so
a pocket of ten counted as one.  One camera cannot see the same ball twice
in one frame: game pieces from the same camera never merge.  Across
cameras, matching is one-to-one (each group has at most one sighting per
camera, every pair within the radius): no transitive chains.
"""

import pytest

from frc_perception.config import NavigationConfig
from frc_perception.types import FieldObservation, ObjectRole, Track
from frc_perception.world_model import merge_observations


def fuel(x, y, cam="cam0", conf=0.9):
    return FieldObservation(cam, 0.0, "fuel", ObjectRole.GAME_PIECE, conf, x, y, 2.0)


def test_a_pile_from_one_camera_stays_ten_observations():
    pile = [fuel(3.0 + 0.16 * i, 3.0) for i in range(10)]
    assert len(merge_observations(pile, 0.40, 0.90)) == 10


def test_two_cameras_on_one_pile_match_one_to_one():
    a = [fuel(3.0 + 0.16 * i, 3.0, "cam0") for i in range(10)]
    b = [fuel(3.0 + 0.16 * i + 0.03, 3.02, "cam1") for i in range(10)]
    merged = merge_observations(a + b, 0.40, 0.90)
    assert len(merged) == 10
    assert all(m.merged_count == 2 for m in merged)
    assert all(sorted(m.camera_id.split("+")) == ["cam0", "cam1"] for m in merged)


def test_no_transitive_chain_across_cameras():
    # cam0 at 0.0, cam1 at 0.3, cam2 at 0.6: the ends are 0.6 apart (> 0.4).
    merged = merge_observations([fuel(0.0, 0.0, "cam0"), fuel(0.3, 0.0, "cam1"), fuel(0.6, 0.0, "cam2")],
                                0.40, 0.90)
    assert len(merged) == 2


def _track(i, x, y):
    return Track(track_id=i, class_name="fuel", role=ObjectRole.GAME_PIECE, x=x, y=y,
                 confidence=0.9, hit_count=5)


def test_pocket_count_comes_from_a_density_grid():
    """The pocket COUNT is local density: confirmed fuel within the pocket
    radius of its centre, from a grid of pocket_cell_m cells.  A long
    single-link chain of tracks no longer inflates one pocket's count, and
    a dense pile counts every ball."""
    from frc_perception.navigation import fuel_density, pocket_count

    cfg = NavigationConfig()
    assert cfg.pocket_cell_m == pytest.approx(0.25)
    pile = [_track(i, 3.0 + 0.05 * (i % 5), 3.0 + 0.05 * (i // 5)) for i in range(10)]
    grid = fuel_density(pile, cfg.pocket_cell_m)
    assert sum(grid.values()) == 10
    assert pocket_count(grid, cfg.pocket_cell_m, 3.1, 3.02, cfg.cluster_radius_m) == 10
    # a chain of 8 balls 0.9 m apart: one single-link cluster 6.3 m long,
    # but around its middle only ~3 balls are within 1 m
    chain = [_track(i, 1.0 + 0.9 * i, 6.0) for i in range(8)]
    grid = fuel_density(chain, cfg.pocket_cell_m)
    assert pocket_count(grid, cfg.pocket_cell_m, 1.0 + 0.9 * 3.5, 6.0, cfg.cluster_radius_m) <= 3


def test_planner_candidates_use_the_density_count():
    from frc_perception.config import load_config
    from frc_perception.app import PerceptionApp
    from frc_perception.nt_io import SimulatedNT

    app = PerceptionApp(load_config("rover_mono"), nt=SimulatedNT())
    nav = app.navigator
    chain = [_track(i, 1.0 + 0.9 * i, 2.0) for i in range(4)]
    from frc_perception.types import Pose2d, PoseEstimate, LocalizationSource

    est = PoseEstimate(pose=Pose2d(1.0, 1.0, 0.0), valid=True, source=LocalizationSource.EXTERNAL, timestamp=1.0)
    cands = nav._candidates(est.pose, chain)
    assert all(c.count <= 3 for c in cands if c.kind == "fuel_pocket")
