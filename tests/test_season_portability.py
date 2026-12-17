"""Exercise published geometry interfaces independently of the REBUILT arena."""
from types import SimpleNamespace

import pytest

from frc_perception.collection import CollectionConfig, footprint_fits, wall_pose
from frc_perception.field_geometry import SCHEMA, parse_field_geometry


@pytest.mark.parametrize("radius,reachable", [(0.05, False), (0.10, True)])
def test_synthetic_field_and_piece_size(radius, reachable):
    field = parse_field_geometry({
        "schema": SCHEMA, "id": "alternate-practice", "synthetic": True,
        "field": {"length_m": 6.0, "width_m": 4.0},
        "poses": {"start": {"x": 1.0, "y": 1.0}},
    })
    cfg = CollectionConfig(length=0.70, width=0.60, opening=0.60,
                           piece_radius=radius, wall_backoff=0.65,
                           search_regions=((3.0, 2.0),))
    bounds = (field.length_m, field.width_m)
    assert field.synthetic and not field.verified
    assert footprint_fits(cfg, *cfg.search_regions[0], 0, *bounds)
    assert not footprint_fits(cfg, 5.70, 2.0, 0, *bounds)
    assert not footprint_fits(cfg, 3.0, 3.75, 0, *bounds)

    # Same center in both cases. Only the larger sphere reaches this angled lip.
    piece = SimpleNamespace(x=2.0, y=0.16)
    goal = wall_pose(cfg, field.pose("start"), piece, *bounds)
    assert (goal is not None) == reachable
    if goal:
        assert footprint_fits(cfg, *goal, *bounds)
