# Roadmap

Status of the eight phases. Every result below is from simulation unless a
line says otherwise. No physical robot, camera or Jetson has been used yet.
Competition activation (`ENABLE_MOTION_REFERENCE`, `ENABLE_JETSON_DRIVE`)
stays disabled.

| Phase | Scope | Status | Branch / checkpoint |
|---|---|---|---|
| 1 | Execution architecture: bounded holonomic motion reference | **Done (simulation).** Position error 10–48 cm → 3–8 cm, 180° turn heading error 28° → 3°, zero command rebuilds | `phase1-execution-dev` 11b152d (`phase-1-execution` e910728 is the earlier handoff) |
| 2 | Predictive robot tracking and dynamic navigation | **Finishing.** Tracking, parked-robot safety and crossing are improved; crowded navigation is not solved and moves to Phase 3 | `phase2-predictive-navigation` |
| 3 | Holonomic collection and intelligent coverage, including crowded decision-making | **Started.** Benchmark driver with suites and held-out seeds; crowd stall root cause found (`start_in_collision` from predicted occupancy), fix in live verification (earlier experiments in `docs/PHASE3*.md` are historical) | `phase3-intelligent-collection` (local) |
| 4 | Physical dual-camera validation and Jetson optimization | Preparation only: tools and checklists, no hardware measurements | — |
| 5 | Hardware calibration and reliability | Not started (needs hardware) | — |
| 6 | Human-driver benchmarking | Not started (needs drivers and a field) | — |
| 7 | Defensive positioning and driver assistance | Existing defensive mode preserved, not expanded | — |
| 8 | Adaptation to the next FRC game | Game-specific data lives in replaceable game packs (`docs/NEW_GAME_CHECKLIST.md`) | — |

The team repository (`ronin7447/2026-rebuilt`) is never pushed to.
Integration lives in `team_patches/*.patch` against c2ba38a.
