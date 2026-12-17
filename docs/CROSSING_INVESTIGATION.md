# Crossing investigation

The reference is 92dcf15, with 21 patches on team c2ba38a. Patch 22 yields team tree e602efad12222d93fb1f1747d56b7c48f7d9997f. It guards track packet length without overflowing integer multiplication. It vetoes deeper approach when the existing go and stop projections first intersect at the same future step. Both tests failed on the reference. This closes two receiver defects. It does not model independent lateral momentum under braking. Existing immediate overlap checks, watchdogs and manual authority remain.

## Evidence and diagnosis

See [per-attempt metrics](crossing_audit.json). Observations, predictions, controller references and truth in each audit file are joined for up to three host seconds preceding the incident. When less than three seconds have elapsed the window begins at trial start. Commands use matching heartbeat IDs only. Field requests incorporate Java scaling. A missing reference is not a zero request. Timing at the first sample below zero bumper clearance is approximate. Debouncing groups contacts separated by less than 300 ms. Durations integrate sampled overlap in physics ticks. The raw sign-change count can be much larger.

| Arm | What happened | Interpretation |
|---|---|---|
| base, tie, capture1, capture2 | First contact at 1.10–1.23 s with no robot observations or tracks in the preceding decisions. Last sampled Java forward requests were 1.94–2.06 m/s. | Unknown lateral ingress. The 10 s stationary visibility memory cannot rule out a moving actor arriving from outside the cone. A receiver-only correction cannot recover absent observations. |
| tie second | No actor observations over the final three seconds. Prior track absent at impact. | Blind return after losing the actor. |
| capture1 second, fresh1, fresh2, mirrorFront | Last track ages roughly 2.69–2.98 s. Actor closing while we were separating along the contact normal. | Returning actor was outside reliable prediction horizon. Earlier positioning remains relevant even if the actor initiated contact. |
| split1 | 15 observation-bearing samples before contact. Last track age 71 ms. At the last joined request Java vetoed translation while measured field velocity was approximately (−0.77, 1.15) m/s. | Earlier detour entered a pinch. Additional coverage alone was insufficient. Old pre-reset tracks were visible. |
| freshSplit, splitB, splitC, mirrorSplit | Each acquired a track by the first sample and collected five of six, with 0.199–0.300 m minimum clearance. | Promising on this geometry. Two synthetic 70° cameras toed outward by 30° trade rear visibility for earlier side observation. No claim of equal detector load or improvement on a physical front/rear system. |

The hold diagnostic keeps the initial footprint fixed against recorded actor positions until the first incident. Positive clearance shows an earlier stationary alternative in sampled geometry. It cannot establish what the actor would have done under different contact or prove when an intervention became physically impossible. Unique avoidable contacts and avoidable stationary time remain **unclassified**. Stationary time uses measured translation below 0.1 m/s and includes legitimate stops. The exact onset of inevitability requires counterfactual closed-loop branching with the same actuator and sensing state. Previous RAM-only trials without raw traces cannot be reconstructed from aggregate counts. HTML-only joins can miss or split incidents. Prefer trial.json for onset labels.

## Controlled changes

* The simulator can start perception after final disabled reset with --fresh-perception and synchronized actors. This removes old world state from warm-up. The session-specific marker contains no sensor data. The camera RNG still advances with captures and release scheduling still varies. The tests are real-time runs, not deterministic playback.
* The app previously assigned the current camera heading to a delayed image. It now transforms each cone at the exposure pose and records the capture time without regressing newer visibility memory. Missing poses cannot clear cells. After the first twelve runs, the empty-view track check was also moved to that camera's timestamp. The seed 83 group includes that additional change.
* The synthetic split layout is isolated behind FRC_SIM_SPLIT_YAW and --sim-camera. No camera changes apply to physical profiles. The existing rear layout is a separate control. Detection probabilities, physics, speed and collision margins are unchanged.
* Tracking errors use one known actor, recorded track updates and host-time truth interpolation. The velocity reference is a centered 100 ms finite difference. Forecast errors compare recorded positions against subsequent truth. The summary uses per-trial medians for recent tracks up to 250 ms old. Missing detections are not counted as accurate forecasts. The first-track timestamp is an inspector sample, not a shutter timestamp.

## Reproduction

Use [the benchmark setup](AUTONOMY_BENCHMARKS.md) with the updated team tree above. Use fresh output directories, the same actor JSON and serial runs. Existing watchdogs and wall timeouts remain active.

```bash
export FRC_SIM_ACTOR_GO=1
crossing_trial() {
  local label=$1
  shift
  run_takeover_trial "$label" --fixture line --actors "$actor" --seconds 8 --fresh-perception "$@"
  "$PY" scripts/sim/cross_audit.py "out-takeover/$label" > "out-takeover/$label/audit.json"
}
crossing_trial front
FRC_SIM_SPLIT_YAW=30 crossing_trial split
crossing_trial rear --rear
```

Use seed 71 and camera seed 0 for the first geometry. Mirror the actor y coordinates 1 and 7 to 6.6 and 0.6 for the reverse crossing and use seed 137. The launcher overrides the camera seed environment variable, so the mirror trials retained camera seed 0. For the held-out noise group set the helper's --seed to 83 and pass --camera-seed 83 explicitly. Do not pool the different code revisions or count pickup-only passes as collision acceptance.

## Outcome and limitations

All 15 attempts met timing bounds. Nine passed smoke, six failed smoke and 13 debounced geometric contact incidents occurred in ten attempts. Smoke alone is inadequate. In the seed 83 group, front-only contacted at 4.39 and 5.00 seconds, with latest track ages 2.59 and 3.20 seconds. The rear configuration contacted at 4.50 seconds with a 2.74-second-old track. It did not close the side blind spot. The split pair acquired five pieces without a sampled contact.

Fresh starts only, eight seconds per attempt. Errors are medians of trial medians. Latencies are medians of trial p95 values. These are unbalanced diagnostics with repeated seeds, not independent samples of match performance.

| Layout | Trials | Pickups | Incidents | Union seconds | Median stationary s | Filter error m | Velocity error m/s | 0.5 s forecast error m | Navigation p95 ms | Tracking p95 ms | Publish to request p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Front |4|2|5|2.292|1.604|0.173|0.470|0.323|24.94|1.80|20.39|
| Split |5|25|0|0|1.740|0.179|0.492|0.300|37.91|3.06|20.44|
| Front and rear |1|0|1|0.672|1.876|0.136|0.490|0.285|28.40|2.69|20.74|

The split result is consistent with earlier detection, not a large improvement in matched-track accuracy. One split trial with normal warm-up still had an incident. The split experiment gives up rear coverage and exceeds a 33 ms frame budget at p95. Do not promote this configuration. Test rear ingress, noisy partial boxes, and other traffic before choosing physical camera placements. Next compare a side observation maneuver with the nominal mounting and profile candidate generation under extra track load.

Regression evidence includes 1161 Python passes and three skips, three real NTCore passes and bridge smoke. An additional 64 focused tests passed after refining empty-view timestamps. Patched Java passed 160/163 with the same FieldTargetsTest, RobustShotModelTest and ShotEvaluatorFixtureParityTest failures. The two new Java regressions failed before patch 22 and passed afterward.
