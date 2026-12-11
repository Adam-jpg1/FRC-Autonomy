# Recovering field position after a shove

When another robot pushes ours sideways, the wheels barely turn. Odometry
then says we are still where we were. The old pose gate made things worse:
it rejected a *correct* AprilTag fix that disagreed with odometry by more than
`disagreement_reject_m` (2.0 m). This document covers what the rover now does, how to tune
it on the real rover, and a garage test you can run with one tag and two
pieces of tape.

All numbers below come from SIMULATION (`tools/stress`, family `shove`):
simulated encoders, gyro and tag frames. Real-camera accuracy and Jetson
timing are UNVERIFIED until you measure them.

## What happens

`fused pose = C ∘ odometry`. **C** is the odometry-to-field correction, and
`PoseEstimator` is its only owner. Nothing else writes the pose.

1. **tracking**: tag fixes that agree with the current pose are blended
   in as before.
2. **suspect**: one fresh frame disagrees by more than
   `recovery_trigger_m` (0.40 m) or `recovery_trigger_rad` (12°).
   Nothing is inhibited yet; one wild solve must not stop the robot.
3. **recovering**: at least `recovery_confirm_frames` (2) distinct frames
   agree with each other and disagree with the pose. The pose is marked
   INVALID. The final published command is held at zero on every axis
   (`stop_reason = localization_recovery`), and queued motion is cleared.
   World tracks are frozen, not cleared.
4. **accepted**: the evidence is consistent enough (below). C is replaced so
   that the fused pose equals the tag evidence *and stays there*: later
   roboRIO odometry updates are composed with the new C, so the pose does not
   snap back. Then:
   - The pose epoch increments.
   - Tracks observed after the last consistent fix are re-projected with the
     correction, and older samples are dropped.
   - The active route is invalidated, and the planner replans
     (`replan_reason = localization_reset`).
   - Translation resumes only when the corrected pose is valid and a fresh
     route has passed the usual authorization checks.
5. **ambiguous**: frames disagree with each other (two tags pointing to
   different places, or interleaved frames that half-agree with the old
   pose). The rover stays inhibited, and the reason is published.

### Which evidence counts

- **Each camera frame counts once.** `frame_key = (camera, epoch, sequence)`;
  duplicates are ignored and counted.
- **Each frame is compared at its capture time.** The implied correction
  `C_k = tag pose ∘ odometry(capture time)⁻¹` is carried to the present on the
  odometry, so motion between frames does not count as disagreement.
- **Frames must pass quality checks**: quality ≥ `recovery_min_quality`, tag
  distance ≤ `recovery_max_tag_distance_m`, and pose error ≤
  `recovery_max_pose_error` when set.
- **One known tag is enough** with `recovery_accept_frames` (4) distinct frames
  spanning ≥ `recovery_min_span_s`. Independent tags corroborate faster:
  `recovery_accept_frames_multi` (2).
- **Frames taken during the push** (before it ended) form an older cluster.
  The newest cluster wins, and older frames are not treated as conflict
  unless they overlap it in time.

### What the rover cannot detect

- **A shove while no tag is visible.** It is unobservable. Odometry still
  looks plausible. The rover finds out at the first fresh tag frame, and the
  record stores when that frame was *captured* (`first_evidence_capture_t`).
- **A misplaced tag in the map.** If your practice map puts a tag in the wrong
  place, repeated sightings of that one tag agree with each other, which
  looks exactly like a shove. The only detectable symptom is frames that see
  the wrong tag and a correct tag *together* and disagree. The simulated case
  `shove:misplaced_tag` resets falsely (0.8 m) because the two tags are never
  seen together. **Survey your tags.** Check each one alone with the garage
  test below.

## Simulated results

Seed 1, current code.

| case | outcome | first usable frame → accepted | peak position error | max published axis while recovering | false resets |
|---|---|---|---|---|---|
| `shove:skid_large` (2.3 m, camera blocked 1 s) | recovered, reached goal | 0.15 s | 2.3 m before evidence | 0.0 | 0 |
| ↳ same case at 0993e0c (old outlier gate) | **arrives 2.25 m off**, then INVALID | never | 2.3 m | — | — |
| `shove:skid_visible` (1.3 m, tags in view) | recovered | 0.47 s | 0.79 m | 0.0 | 0 |
| `shove:skid_reacquire` (tags back 2.5 s later) | recovered | 0.15 s | 1.26 m | 0.0 | 0 |
| `shove:rotate` (50°, wheels see 10 %) | recovered (2 resets, both genuine) | 0.31 s (settled 0.55 s) | | 0.0 | 0 |
| `shove:small` (0.25 m) | normal fusion, no recovery | | 0.18 m | 0.0 | 0 |
| `shove:bad_frames` (wild solve, duplicates, reorders, conflicts) | no reset; 1 suspicion cleared | | | 0.0 | 0 |
| `shove:no_tags` (4 s without tags) | no reset | | | 0.0 | 0 |
| `shove:misplaced_tag` | **1 false reset, 0.8 m error** (the limitation above) | | | 0.0 | 1 |

Across all 9 seeds per case (regression 1–3, held-out 101–103, final
401–403), measured from the first usable tag frame:

| case | recovery time median / max | peak position error | final error (max) | max published axis while recovering | false resets |
|---|---|---|---|---|---|
| `skid_large` | 0.15 / 0.15 s | 2.26 m | 0.02 m | 0.0 | 0 |
| `skid_visible` | 0.35 / 0.51 s | 0.83 m | 0.04 m | 0.0 | 0 |
| `skid_reacquire` | 0.15 / 0.15 s | 1.29 m | 0.02 m | 0.0 | 0 |
| `rotate` | 0.35 / 0.51 s | 0.79 m | 0.02 m | 0.0 | 0 |
| `small` | no recovery needed | 0.20 m | 0.03 m | 0.0 | 0 |
| `bad_frames` | no reset | 0.11 m | 0.01 m | 0.0 | 0 |
| `no_tags` | no reset | 0.11 m | 0.03 m | 0.0 | 0 |
| `misplaced_tag` | **false reset on 9/9 seeds** | 0.86 m | 0.81 m | 0.0 | 9 |

Peak heading error was at most 3.0° in every case. The full table is in the
gallery (`python -m tools.stress.suite`, shove cards) and in
docs/STRESS_TESTS.md.

## Tuning on the real rover

Tune in this order, with drive output disabled:

1. **Measure tag noise first.** Park the rover 1, 2 and 3 m from a measured
   tag. Run `python scripts/verify_localization.py --profile rover_mono` and
   note how far `TAG x/y` and `deg` wander over 30 s.
2. **`recovery_agree_m` / `recovery_agree_rad`**: about 3× that wander at your
   longest useful range. Too small and good frames do not cluster; too large
   and a wrong tag clusters with right ones.
3. **`recovery_trigger_m` / `recovery_trigger_rad`**: comfortably above
   normal drift plus tag noise. Watch `d_trans` / `d_head` during a normal lap
   with no shove; the trigger should be at least 2× their peak. Too low gives
   false suspicions and inhibits.
4. **`recovery_max_tag_distance_m`**: the range at which your tag noise stays
   below about half of `recovery_agree_m`.
5. **`recovery_accept_frames`** (one tag): 4 frames over ≥ 0.10 s. Raise it
   if a single tag at the edge of the view ever caused a false reset in the
   garage test.
6. **`recovery_min_quality`** and **`recovery_max_pose_error`**: read the
   decision log's `localization.recovery` block after a few bad frames (glare,
   motion blur) and set them just above what bad frames score.

Leave `recovery_enabled = True`. `False` restores the old gate, which rejects
a correct fix after a large shove.

## Garage test: one measured tag, two taped marks

**Drive output stays DISABLED for the whole test.** Run the Jetson read-only;
do not enable the virtual controller.

You need:

1. **One AprilTag.** Print it at the size set in
   `localization.apriltag.tag_size_m`, and measure the printed black-square
   edge.
2. **Mount the tag flat on a wall.** Measure the centre of the tag in your
   practice frame (x, y, height z, and the direction its face points). Enter
   it in a WPILib-format tag layout file; the format is in
   `frc_perception/field_map.py`. Point
   `localization.apriltag.field_layout_path` at that file.
3. **Tape two marks on the floor**, A and B, 1.0–1.5 m apart *sideways* (left
   or right of the rover's heading). Choose them so the tag is in view, at
   1.5–3 m, from both. Tape-measure both in the same frame as the tag, and
   draw an arrow at each mark for the rover's heading.

Procedure:

1. Put the rover on A, facing along the arrow. Start
   `python scripts/verify_localization.py --profile rover_mono`, with the
   roboRIO publishing odometry and the drive disabled.
2. Wait 10 s. `FUSED x/y/deg` must read A (within your tag noise), and
   `RECOVERY` must read `tracking`.
3. **Lift or slide the rover sideways from A to B** without turning the
   wheels much: push it on its side panels, or lift it. Keep the tag in view.
4. Watch the screen. Within about a second it should go `suspect` →
   `recovering` and print `POSE RESET #1: moved ≈ |AB| m ... -> x=…, y=…`.
   `FUSED` must now read B.
5. **Leave it at B for 30 s.** `FUSED` must *stay* at B as odometry keeps
   updating: it must not drift back toward A.
6. Turn the rover 30° by hand, *with* the wheels and gyro seeing it. FUSED
   heading follows, `RECOVERY` stays `tracking`, and no new reset is printed.
7. Cover the camera and slide the rover back to A. While covered, FUSED
   still reads B (this is the unobservable case). Uncover it: it resets to A.
8. Repeat steps 1–5 three times. Record each reset's `moved` and the tape
   distance |AB|.

Pass criteria:

- FUSED matches the tape at B within your tag noise plus 5 cm.
- No snap back over 30 s.
- No reset in steps 2 and 6.

If FUSED moves the wrong way or the mirror image, the camera mount yaw or
sign is wrong: fix the config, not the math.

Supply these measurements (also listed in `docs/HARDWARE_BRINGUP.md`):

| what | where | how |
|---|---|---|
| Printed tag edge length | `localization.apriltag.tag_size_m` | caliper on the black square |
| Tag centre x, y, z and facing | practice tag layout JSON | tape measure in the practice frame |
| Marks A and B, with headings | your notes / `--measured` | tape measure |
| Tag pose noise at 1, 2, 3 m | sets `recovery_agree_*`, `recovery_max_tag_distance_m` | 30 s parked at each range |
| Normal drift on a lap (peak `d_trans`, `d_head`) | sets `recovery_trigger_*` | one lap, no shove |
| Camera intrinsics and mount | rows 3–4 of the bring-up table | `calibrate_intrinsics.py`, tape and inclinometer |
