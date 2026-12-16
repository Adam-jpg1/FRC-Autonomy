# Roadmap

Status of the eight phases. Every result below is from simulation unless a
line says otherwise. No physical robot, camera or Jetson has been used yet.
Competition activation (`ENABLE_MOTION_REFERENCE`, `ENABLE_JETSON_DRIVE`)
stays disabled.

| Phase | Scope | Status | Branch / checkpoint |
|---|---|---|---|
| 1 | Execution architecture: bounded holonomic motion reference | **Done (simulation).** Position error 10–48 cm → 3–8 cm, 180° turn heading error 28° → 3°, zero command rebuilds | `phase1-execution-dev` 11b152d (`phase-1-execution` e910728 is the earlier handoff) |
| 2 | Predictive robot tracking and dynamic navigation | **Checkpoint (simulation).** Against Phase 1 on matched seeds: contacts we start −61% (crossing), −92% (crowd) at about the same fuel. Open: the parked stay-put check fails 10/10 (slides to 0.024 m), so that behaviour is not promoted; crowd decision-making moves to Phase 3 | `phase2-predictive-navigation` (final build da8e49a) |
| 3 | Holonomic collection and intelligent coverage, including crowded decision-making | **In progress (simulation).** Parked stay-put 0/10 -> 8/10 (search-point escape, kept). Zero-velocity tracker rules raised crowd contact time (p = 0.047): opt-in only. Staging near blocked fuel: opt-in, under test. Crowd blocks are mostly real (66-80% had a robot within the clearance); a remaining pinch comes from reversing into space an untracked robot entered. See docs/PHASE3_REPORT.md | `phase3-intelligent-collection` (pushed) |
| 4 | Physical dual-camera validation and Jetson optimization | Preparation only: tools and checklists, no hardware measurements | — |
| 5 | Hardware calibration and reliability | Not started (needs hardware) | — |
| 6 | Human-driver benchmarking | Not started (needs drivers and a field) | — |
| 7 | Defensive positioning and driver assistance | Existing defensive mode preserved, not expanded | — |
| 8 | Adaptation to the next FRC game | Game-specific data lives in replaceable game packs (`docs/NEW_GAME_CHECKLIST.md`) | — |

The team repository (`ronin7447/2026-rebuilt`) is never pushed to.
Integration lives in `team_patches/*.patch` against c2ba38a.
