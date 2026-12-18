# Autonomy ownership and audit

Audit baseline d987dc6, successor to 7d218bb and the Phase 1 and 2 branches. Use [Phase 1](PHASE1_REPORT.md), [Phase 2](PHASE2_REPORT.md) and [Phase 3](PHASE3_REPORT.md) for experiment history. Earlier handoff bundles predate motion references.

```mermaid
flowchart LR
  Camera --> Scheduler --> Projection
  SimCamera --> Projection
  PoseHistory --> Projection --> World
  World --> Coverage --> Navigator --> Visibility
  Visibility --> Output --> Transport --> JetsonDrive
  JetsonDrive -->|endpoint| Autopilot --> CTRE
  JetsonDrive -->|motion| MotionReference --> CTRE
  Driver --> SchedulerJava --> JetsonDrive
  CTRE --> MapleSim --> SimCamera
  MapleSim --> Evaluation
  CTRE --> PoseHistory
```

* Camera acquisition and inference own freshness. SimCamera projects synthetic boxes from sampled truth. It bypasses the detector. Replay now requires every configured enabled source to resolve before capture construction. Camera replay does not select a safe network backend by itself.
* The app transforms observations into the blue-origin field frame using external fused pose history. The world model supplies tracks, spatial memory and predicted occupancy. Prediction reports now separate layouts and affected actors. Constant-velocity extrapolation is a hypothesis, especially during turns and occlusion.
* Coverage considers bounded passes through fuel. Navigation checks routes and braking. Experimental tactical escape formerly compared the worst clearance across all robots. A close rear robot could mask decreasing clearance to a forward one. Each track must now independently clear or satisfy the existing escape tolerance.
* The app sends coherent references through direct NT or the UDP bridge. Visibility now retains its computed ceiling even if feedforward already fits. This limits Java position feedback in the requested travel direction. It cannot certify the whole corrected route or cover hazards outside perception.
* Java owns validation, expiration, scheduler cancellation, constraints and CTRE requests. Endpoint mode replans locally. Motion mode tracks field translation and independent yaw. Patch 21 keeps a mismatched track packet from replacing legacy obstacles, and bypasses translation slew only for explicit inhibition. Commanded zero does not mean physical stopping is instantaneous.
* The desktop runs the 20 ms scheduler with a separate 4 ms MapleSim update. Evaluation records sampled physical poses and counts outside the controller. No new simulator, detector, safety thresholds or competition bindings were introduced.

## Performance recovery from f03f2a5

The reference run uses the team profile, default endpoint output and disabled competition activation. The simulation experiments below require explicit motion and coverage flags. Simulated boxes bypass the YOLO scheduler. Camera cones describe exposure poses. WorldModel projects tracks into the shared field frame and stores last observations. App supplies directional visibility limits to the navigator. The drive receiver still owns expiration, driver override, veto and CTRE actuation. No Java change or new command channel.

| Responsibility | Finding | Change or decision |
|---|---|---|
| Visibility | A rotated rectangle changes its leading extent. Raw window lengths differ even for identical grid bounds. Freshness changes could reuse an obsolete mask. | Cache at most eight exact crops within one pose, footprint, timestamp, observation revision and freshness setting. Reconstruct the map when changing resolution. Preserve rounding and false padding. Precompute shifted slices and query batches of up to 64 distances. |
| Tactical rollout | Optional keep-moving recovery samples 24 directions. Previous requests were used even after a veto while the chassis was sliding. | Use current field velocity when supplied. Retain command fallback and independent conservative scalar speed bounds. No change to Java enforcement. |
| Tactical cost | Static and dynamic cost fields repeatedly constructed shifted arrays and relaxed eight edges independently. | Keep separate fields for separate semantics. Use two padded buffers, take minima before adding axial or diagonal costs, and skip unused static fallback. Test against Dijkstra. |
| Route planning | Hysteresis repeated a feasible current route. Independent fallbacks could each receive the original time allowance. | Reuse the current result within a cycle. One optional monotonic deadline covers grid calls. Decision details now report elapsed navigation, search counts and deferrals. |
| Track recovery | A dormant extrapolation biased position on reacquisition. Frame correction rotated velocity without rotating turn history. | Use extrapolation for association only. Restart velocity estimation on return. Transform velocity history with the pose correction. |
| Simulation | One environment variable controlled two unrelated treatments. Replay rendering ran for every completed benchmark. | Separate startup from visibility lifetime. Save experiment switches. Allow rendering after the experiment using retained evidence. |

Keep the virtual controller, real receiver activation and new deadline experiment disabled by default. Static field knowledge, recently seen space and time-indexed tracks have different meanings. Visibility alone cannot certify safe ingress. Do not remove the Java veto or reuse stale solutions for the sake of a deadline. Java still projects speed along the request. A lateral skid requires independent measured-vector testing. Acquisition, bridge, logging, real detector, GPU and module-level costs have not been comprehensively profiled.
