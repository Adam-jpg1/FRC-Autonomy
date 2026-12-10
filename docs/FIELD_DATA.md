# Field data: kept separate from robot code

| file | what | source | status |
|---|---|---|---|
| `data/field_layout.json` (downloaded, git-ignored) | AprilTag poses | official WPILib layout, pinned | verified by sha256 |
| `data/fields/rebuilt_2026_competition.json` | field bounds; static structures and named poses (none yet) | bounds from the WPILib layout | **unverified**: structures must be entered from official drawings |
| `data/fields/practice_synthetic.json` | 8 × 5 m practice area, a crate, a post, poses `start`, `staging`, `score`, `taped_goal` | made up | **SYNTHETIC**, for offline tests and the demo only |

The code under `frc_perception/` has no season or field numbers.
`field_geometry.py` loads any file with schema `frc-field-geometry/1` and
validates it: polygons, circles, poses inside the field, no NaNs. The planner
labels which map it used (`id`, sha256, SYNTHETIC/UNVERIFIED) in every
decision log header.

## AprilTag layout

```bash
python scripts/download_field_layout.py --variant welded
python scripts/download_field_layout.py --variant andymark
python scripts/download_field_layout.py --from-file ~/Downloads/2026-rebuilt-andymark.json
python scripts/download_field_layout.py --validate-only
```

The source is pinned to allwpilib tag `v2026.2.2` (commit
`7ca35e5678cf32caec6a1a866ca51d0136c4c398`):

| variant | file | sha256 | field |
|---|---|---|---|
| welded | `2026-rebuilt-welded.json` | `315f71b1cfd7291a656f99fb4a8762d4fe4a31019a9784ec674119c0ea727f5a` | 16.541 × 8.069 m, 32 tags |
| AndyMark | `2026-rebuilt-andymark.json` | `9b44d503e056e8303b6cee7ec65b0cf770cbea2e475516c03b95f8fcfdee49ca` | 16.518 × 8.043 m, 32 tags |

A downloaded file must match the pinned hash. A local file is identified by
its hash and refused if it does not match the variant you asked for
(`--allow-unrecognized` to override). A `.source.json` written next to it
records the provenance. `run.py --check` reports the loaded variant. The old
script guessed `2026-reefscape-welded.json`, a 2025 file name, which no
longer exists anywhere in the code.

## Making your practice map

Copy `practice_synthetic.json` and set `synthetic: false`. Tape-measure the
walls (`length_m`, `width_m`, origin at a corner, x along the long wall) and
each obstacle (`polygon` points or `circle` centre + radius). Measure the
named poses (`theta_deg` is the arrival heading; `null` means any), fill
`source`, and set `verified: true` once checked. Point the profile's
`field_data.field_geometry_path` at the new file.

## Competition structures

Enter hub, depot, tower, trench and bump outlines from the official FIRST
2026 field drawings into `rebuilt_2026_competition.json`, citing sheet
numbers in `source`. Until then the competition map is perimeter-only and the
planner does **not** know about field structures.

## Terrain zones (ramps, bumps)

A field JSON may list drivable-but-limited areas separately from obstacles:

```json
"terrain": [
  {"name": "bump_left", "kind": "bump", "type": "rect", "x0": 6.0, "y0": 0.0, "x1": 6.6, "y1": 4.0}
]
```

`type` is `rect` (`x0, y0, x1, y1`) or `polygon` (`points`). A zone is
**impassable** unless the profile gives a measured crossing speed for its
kind in `navigation.terrain_crossing_speed_mps`. With a speed, the planner may
route over it and the navigator limits speed *before* the rover's front
reaches the zone (`v = sqrt(v_lim² + 2·a·s)`, `a = terrain_decel_mps2`) and
keeps the limit until the rear has cleared it. The footprint used is the
planner's circle of radius `own_robot_radius_m`.
`python -m tests.test_terrain` prints the speed-versus-distance table.
