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
