# Autonomy engineering takeover

Branch autonomy-engineering-takeover from phase3-intelligent-collection d987dc6. The branch includes phase2-predictive-navigation, phase1-execution-dev, phase-1-execution and team-integration through ancestry. The latest team experiment is crossing-safety 1ed2d32, represented by 22 patches on c2ba38a. See [crossing evidence and reproduction](CROSSING_INVESTIGATION.md). The original takeover checkpoint used 21 patches. See [architecture](AUTONOMY_ARCHITECTURE.md), [benchmarks](AUTONOMY_BENCHMARKS.md), [hardware](AUTONOMY_HARDWARE_READINESS.md) and [migration](AUTONOMY_NEXT_SEASON.md).

## Crossing follow-up

The incoming front camera missed the first ingress. In four fresh-start front trials, five contact incidents occurred. Five fresh-start synthetic split trials had zero sampled incidents and 25 pickups. This layout trades rear coverage for earlier detection and missed the navigation latency target. The warm-start split failure and front/rear failure remain open. The previous checkpoint measurements below remain historical.

## Release decision

Stay in Phase 0 and Phase 2 collision investigation. Keep motion execution and tactical navigation experimental. No competition activation. No evidence of a throughput advantage or human superiority. Reproduction priorities follow.

1. Capture coherent per-tick actor and bumper state, instrument sampling delay and reconstruct the two synchronized crossing approaches before altering avoidance. Preserve clearance and the local veto. Compare against an offline feasible escape using observed inputs only.
2. Verify correction direction and braking after heading changes and reconnects. Repeat release, interruption, stale packet and pose reset scenarios under the new receiver. Motion retains independent translation and yaw. The default simulation execution is endpoint. Use --execution motion explicitly.
3. Keep FRC_SIM_KEEP=1 experimental. Repeat with held-out seeds after the crossing and parked tests establish reliable safe alternatives. Preserve the coverage baseline. Avoid interpreting higher displacement as better throughput.

| Phase | Evidence and unresolved gates |
|---|---|
| 0 | Partial. New contact clocks, resume guards and acceptance report. Synchronized actor start works in two repeats. End results still diverge. |
| 1 | Partial. Rotation-only regression reproduced and corrected. Track count fallback protected. Manual fixture measured release to idle 40.5 ms, stationary 484.3 ms, new stick to first speed 80.7 ms and to threshold 142.4 ms. One desktop run. |
| 2 | Failed crossing acceptance. Visibility ceilings now survive unclipped requests. Escape constraints apply per track. All five crossing trials showed overlap. |
| 3 | Experimental. No collection strategy promotion. [Synthetic replenishment](takeover_endurance.json) produced 27 pickups over 30.004 s from 36 scheduled pieces. Time with search-labelled decisions was 19.216 s. These are physical simulated intake events, not points. Inventory uses scheduled ticks and actual insertion can differ. |
| 4 | Partial. Replay source checks fail closed. Actor-specific abrupt intervals and seven forecast horizons are separated by camera layout. Synthetic seed 1 at 0.5 s produced ordinary/abrupt median errors 0.222/0.788 m front and 0.190/0.618 m front plus rear. Exact ego pose and only matched tracks within 250 ms. No detector or hardware claim. |
| 5 | Hardware pending. Use the existing calibration, comparison and read-only Jetson profiler commands in the hardware inventory. |
| 6 | Partial. Replay validates controller timestamps and bounded Xbox inputs. Follow EXECUTION_PHASE1.md for SDL and WSL. No human trial. |
| 7 | Unverified. The simulation defender actor is a test obstacle. A production selectable defensive strategy was not established by this audit. No new competitive behavior enabled. |
| 8 | Partial. Synthetic field and footprint eligibility regression passes. Full alternate-season physics remains untested. |

Regression checkpoint before the last harness changes had 1129 Python passes and three skips. Real NTCore passed three tests and the bridge smoke passed. Offline decision scenarios passed 27 of 27. Targeted tests covered subsequent edits. Java pristine 123/126, incoming 156/159, updated 158/161. FieldTargetsTest, RobustShotModelTest and ShotEvaluatorFixtureParityTest failed in all three. Existing inspector clock controls passed on line and crossing. Camera simulation uses synthetic detections. Generated media and local trial logs stay outside Git.
