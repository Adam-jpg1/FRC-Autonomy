# Migrating to another season

Keep the existing `frc_7447` profile and REBUILT fixtures for regression testing. Add a separate profile in `frc_perception/config.py` and register it in `PROFILES` and `load_config`. Keep actuation disabled. Record source revision, units and verification status for each new parameter.

## Replace the field in three places

1. Add a versioned `frc-field-geometry/1` JSON under `data/fields`. Set `field_data.field_geometry_path`. Use WPILib blue-origin meters and verify every obstacle and named pose against drawings. Treat unverified practice fixtures as synthetic. Record terrain polygons and give each measured traversable kind a speed in `navigation.terrain_crossing_speed_mps`. Unrated terrain stays blocked.
2. Pin the official WPILib AprilTag file and digest in `scripts/download_field_layout.py` and `frc_perception/field_map.py`. Update the team's layout and the profile's `localization.apriltag` path and variant together. Confirm tag identities, dimensions and field axes against independent reference points on both alliances.
3. Export the new PathPlanner navgrid from the team checkout. Review `scripts/sync_navgrid.py` and `frc_perception/navgrid.py` against the new library's cell indexing and inflation semantics. Set `navigation.navgrid_path`. Check wall, obstacle and narrow-pass clearance for both Java routes and Python proposals.

## Replace the machine and objectives

| Work area | Changes and checks |
|---|---|
| Footprint | Update navigation half-extents, conservative radius, collection width, length, opening, extension and wall reach. Cover deployed mechanisms. Verify module offsets, speed saturation, stopping distance and drive limits against team code. |
| Object model | Replace weights, detector class maps, ranging contact heights and world-model gates. Keep detector diameter, sim camera radius and collection piece radius consistent. Revisit spherical projection and front-lip capture for different shapes or pickup mechanisms. |
| Sensing | Bind persistent device names and per-camera calibration per [hardware readiness](AUTONOMY_HARDWARE_READINESS.md). Preserve PhotonVision ownership and capture-time pose compensation. |
| Strategy | Replace collection search regions and named routine poses. Review possession sensing, controller mappings, throughput assumptions, scoring opportunities and objective transitions against the new mechanism. Keep unsupported capabilities disabled. |
| Legality | Translate verified restrictions into static exclusions or state-dependent checks where applicable. Review alliance transformations, restricted zones, unknown match state and defensive behavior. No future rule set is implied by this profile. |
| Simulation and review | Rebase team patches in a separate worktree. Replace game-specific arena, fixtures and inspector field assets when official geometry is available. Validate agreement across physics, pose, camera, planning and display before comparing pickup rates. |

## Portability smoke check

```bash
python -m pytest -o addopts= -q tests/test_season_portability.py
```

This synthetic 6 × 4 m practice layout uses a 0.70 × 0.60 m robot, an alternate search point and pieces with 5 and 10 cm radii. The footprint check rejects both outlying poses. At the same piece center only the larger radius passes the configured wall approach test. Both cases passed on Python 3.12. This exercises parsing and geometric eligibility only. Full-season readiness still requires calibrated perception, verified restrictions, closed-loop trials, takeover and communication-loss tests.
