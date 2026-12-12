# Team 7447 held teleop assist

The working bases are Jetson team-integration `b4ddcf29ea6a28e959d747b21afbc5b514746c19` and team main `c2ba38a0694f364879c63880ed584896c09a12b6`. Both matched their remote tips when checked. The separate team branch is `jetson-sim`. The team’s real binding defaults to disabled, with `DRIVER_BUTTON=0`. A selected PathPlanner auto belongs to Robot.autonomousInit. Teleop entry cancels that auto. Pressing and holding assist only works in enabled teleop.

## Ownership and control

Telemetry publishes the CTRE estimate, including the team’s PhotonVision updates. The Jetson aligns capture times, projects detections into this field frame, tracks all alliances, and selects a goal. The raw DesiredMotion is captured before the virtual controller’s geometry authorization. A hard stop, missing plan, translation inhibit without rotation, unavailable perception, localization recovery or invalid pose withholds the goal. The robot still receives an advancing invalid decision. A turn has a current-position endpoint, a stepped heading and a zero translation limit.

Autopilot chooses SHORT_ALIGN at a starting distance up to 0.75 m, PATHFIND otherwise. The latter does not automatically chain into the former. Autopilot uses the explicit blue-field goal on either alliance. Only the ordinary autonomous chooser uses its path flip supplier. The new assist-specific short align sets blue perspective explicitly. The CTRE and PathPlanner controllers still compute velocity. A follower path in the replay is the Jetson plan. Java can take another path.

The receiver must check actual delivery and its actual direction of motion. A Python-only endpoint cannot supply either guarantee. The opt-in receiver bounds the magnitude of Java translation in both modes, without rescaling omega. It tests the requested direction against the published robot discs over an assumed 200 ms plus braking distance at 2 m/s² and a 0.1 m buffer. It permits motion away from a disc. This static projection can stop progress in a crowd. It cannot predict another robot’s acceleration, implement the Jetson detour, reproduce crossing times, or guarantee braking on hardware. Dynamic PathPlanner boxes default off. The original short align has no obstacle input. On interruption the receiver sends zero and clears its limit. A completed child outside 5 cm or 3 degrees is reported as ENDED_SHORT and held stopped until a new goal. An AutoBuilder configuration error can also end a child early.

## Network contract

All coordinates are meters from the blue origin. Yaw is counterclockwise radians. Pose and chassis structs contain three little-endian float64 values. Rates below are requested periods or nominal targets. Actual delivery varies.

|Topic|Producer → reader|NT type, units and cadence|Validity|
|---|---|---|---|
|/DriveState/Pose|CTRE Telemetry → direct or bridge TeamPoseReader|struct:Pose2d x,y,yaw at odometry updates, 10 ms send-all subscription|100 ms external timeout. Team profile requires fresh publications, including identical poses.|
|/DriveState/Speeds|Telemetry → TeamPoseReader|struct:ChassisSpeeds robot vx,vy m/s and omega rad/s, same stream|Paired by NT value time. Rotate vx,vy by pose yaw for field velocity.|
|/DriveState/Timestamp|Telemetry → reader|double, CTRE seconds each update|Diagnostic and pairing tick. Cannot renew a frozen team pose.|
|/FMSInfo/IsRedAlliance|DS/FMS → direct or bridge|boolean on change, forwarded every 100 ms|Unknown before discovery or on link loss. All robot classes remain obstacles.|
|/Jetson/Goal|perception → JetsonDrive|struct:Pose2d every decision, nominal 30 Hz|Invalid may retain last pose or carry NaNs. Require finite, in-field, valid and coherent.|
|/Jetson/GoalValid|perception → JetsonDrive|boolean each cycle|False cancels.|
|/Jetson/Heartbeat|perception → JetsonDrive|int64 cycle number|Must advance, positive, 200 ms expiry measured from NT decision stamp.|
|/Jetson/SpeedLimit|perception → both drive modes|double m/s each cycle|Finite and nonnegative. Required even on turns.|
|/Jetson/Robots|perception → drive guard|double[] x,y,r triples each cycle|Empty means no tracks. Reject malformed or nonpositive radii.|
|/Jetson/GoalReason|perception → diagnostics|string each cycle|Display only.|

The 20 ms robot subscription expects the goal, validity, heartbeat, speed limit and obstacles to share a timestamp. Unchanged values are explicitly repeated. A partially delivered cycle fails closed. Each bridge datagram carries host monotonic creation time. Only the newest increasing decision under 200 ms in a drained batch is forwarded. Its original age is preserved when stamping NT. On the local UDP path the 3.12 bridge runs at a 5 ms target and the 3.10 client checks a 500 ms bridge timeout. The 100 ms pose and 200 ms receiver checks expire independently. Link transitions clear queued pose history in the reader. A received NT value time is converted using the measured ntcore-to-monotonic offset. The two processes share one host clock. See [IPC](IPC.md).

## Patch scope

Patches 1, 2 and 5 concern desktop simulation. Patch 3 introduces the optional binding, patch 4 includes simulator reset and receiver state reporting, and patch 6 validates the current decision, preserves stationary telemetry, and enforces the limit and directional veto. Apply the complete series in order for this demo. The receiver depends on the new SpeedLimit topic and repeated pose publication. Keep both sides version matched. Review hardware braking, button choice and field dimensions before any real binding.

## Earlier audit inventory

The branch already has capture-time projection, recovery probes, confidence and pile regressions, airborne rejection, latency diagnostics and target hysteresis under tests/regression. Round 2 external localization supersedes the old proposal for a combined Odometry/state topic. Remaining evidence includes real exposure timestamps and mount calibration, model recovery on the Jetson, dynamic robot clearance, on-device logging and inference budgets, tag-size and range measurements for independent localization profiles, and hardware operating limits. The old audit leaves M7 undefined. The desktop run does not certify those items.
