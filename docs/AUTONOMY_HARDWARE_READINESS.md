# Hardware readiness

Audit baseline `d987dc6`. Hardware validation is outstanding. The following checks use recorded files, test doubles and synthetic boxes. Keep drive output and competition activation disabled. See [bring-up inventory](HARDWARE_BRINGUP.md) for measurements and [recording format](PHASE4_PREP.md) for the storage layout.

## Inventory

| Component | Evidence and limits | Replacement check |
|---|---|---|
| Pose and tags | Team external fused pose in the blue-origin welded frame. The profile reserves APRILTAG_LEFT and APRILTAG_RIGHT for PhotonVision. Physical B0332 identities remain to be confirmed. | Verify the camera serials with the team. Exclude their devices from all Jetson profiles and capture tools. |
| Front object camera | The default `frc_7447` profile requests `cam0`, B0385 OV9782, MJPG 1280×800 at 60 Hz. Path blank, lens 70° horizontal, robot-frame origin XY, height 0.50 m, pitch 15° down. These are placeholders. | In `frc_perception/config.py::_profile_frc_7447` bind a unique persistent capture path, verify actual format, calibrate distortion and intrinsics at that resolution, then measure the optical center and orientation. Set `mount_placeholder=False` only after verification. |
| Rear object camera | `FRC_SIM_REAR=1` with simulated capture mirrors the front configuration and turns it 180°. The helper copies the front device path and calibration. | Create a separate measured CameraConfig for physical use, including name, device path, exposure, lens, latency and mounting. Verify independent disconnect and recovery. |
| Drivetrain | Team code specifies 0.86 m length, 0.84 m width, 4.94 m/s nominal speed and Autopilot limits 3.5 m/s and 4.5 m/s². | Verify bumper extents and moving mechanism envelope. Measure braking under load in forward, lateral and diagonal travel, including rotation. Acceleration limits do not establish stopping distance. |
| Intake and pieces | The blocked-target reach of 0.43 m derives from half the configured chassis length. Detector width cross-check uses 0.150 m fuel diameter. | Measure mouth offset, usable width, deployment, lateral tolerance, throughput and jam behavior separately. Simulated overlap does not validate physical capture. |
| Compute | Orin Nano Super 8 GB and NVMe are targets. No measurements here. | Record JetPack, engine hash, power mode, clocks, thermal throttling, inference percentiles, RAM and dropped frames with one and two streams. |

Use robot +X forward, +Y left, positive yaw left and positive camera pitch down. Validate extrinsics with surveyed floor marks across the image, using separate points for verification. The placeholder pair covers at most 140° of horizontal bearing at the shared origin before occlusion. Two 110° side sectors remain unseen. Compare real effective visibility at multiple ranges before increasing any clear-space limit.

## Offline diagnostics

From the repository root, supply recording, model and log paths as shell variables. Use fresh output paths. The timing report consumes one complete recording directory. The detector replay consumes one image subdirectory and assigns new timestamps.

```bash
python -m pytest -o addopts= -q tests/test_frame_recording.py tests/test_rear_camera.py tests/test_camera.py tests/test_inference_scheduler.py tests/test_visibility.py tests/test_sim_camera.py
python scripts/camera_timing_report.py "$RECORDING"
python scripts/replay_detector.py "$RECORDING/cam0" --weights "$WEIGHTS" --out boxes.jsonl --device cpu
python scripts/benchmark_detector.py --profile frc_7447 --images "$RECORDING/cam0" --model "$WEIGHTS" --cpu
python scripts/compare_sim_to_real.py --sim "$SIM_LOG" --real "$REAL_LOG" --split held-out --maneuver braking
```

The focused suite passed 83 tests on desktop Python 3.12 at the audit baseline. No weights, labeled captures or vehicle logs were evaluated here. For the last command align elapsed time zero to the same command edge. Use independent pose ground truth and increasing timestamps. Fit on separate calibration runs. Validate heading and lateral residuals against held-out turns, stops and strafes.

At the audit baseline, passing a replay named `front` to the default profile constructed a live ThreadedCamera for `cam0`. The manager now rejects unknown names, omitted streams, simulated backends and special device paths before creating sources. Supply a local file or directory for every enabled camera. This isolates capture only. Network configuration and preflight probes are separate. Use exact enabled camera names for all sources. Confirm replay source selection before starting any capture, including when following older documentation.

## Timing and deployment gates

* Inspect `camera.py::frame_timestamp` provenance. A receive-time fallback cannot independently measure exposure delay. A receive-minus-configured-delay timestamp simply reproduces the configured delay. Validate exposure timing with a shared independent optical timing signal before compensating moving poses.
* Record sequence gaps, reconnect epochs, recorder drops, timestamp reversals and camera skew separately. Compare shared-field tracks across turns, overlap and disconnects. Review identity switches and duplicate tracks against labeled recordings.
* Synthetic simulated boxes bypass YOLO. Compare labeled per-camera precision and recall by range, lighting, occlusion and motion blur before accepting a TensorRT FP16 engine. Use the same held-out inputs and device-specific engine build.
* On a separately authorized offline Jetson benchmark, run `python scripts/sim/jetson_profile.py "$PID" profile.json --seconds 600` against the local inference process. Compare cold and warmed behavior. Keep hardware operation pending independent validation.
