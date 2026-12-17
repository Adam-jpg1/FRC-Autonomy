# Phase 4 preparation: dual cameras and the Jetson

Nothing in this document has been run on a Jetson, a real camera or the
robot. It lists the tools that exist, what each one measures, and the order
to run them in once the hardware is available. No frame rate, latency,
thermal, power or accuracy figure is claimed here.

## 1. What already exists

| Need | Tool | Status |
|---|---|---|
| Camera profiles (front, rear, colour or mono) | `CameraConfig` list in `frc_perception/config.py`; `mirrored_rear_camera()` gives a PLACEHOLDER rear mount; sim arm `FRC_SIM_REAR=1` | rear mount and lens are MUST INPUT |
| Negotiated format and frame age | `scripts/camera_preview.py` | ready |
| Intrinsics and distortion | `scripts/calibrate_intrinsics.py` | ready |
| Range correction against tape marks | `scripts/calibrate_distance.py` | ready |
| Timestamped multi-camera recording | `scripts/record_cameras.py` (new) | ready, untested on hardware |
| Timing, drops, reconnects, camera-to-camera skew | `scripts/camera_timing_report.py` (new), also written as `timing.json` by the recorder | ready |
| Replay a recording through the real pipeline | `--replay NAME=DIR` with a recording directory uses `RecordedSource` (keeps recorded spacing, seq, epoch, latency) | ready |
| Detector latency on images or video | `scripts/benchmark_detector.py` (PyTorch `.pt` or TensorRT `.engine`) | ready |
| Recorded frames through the production scheduler | `scripts/replay_detector.py` | ready |
| Process CPU, memory, `tegrastats`, `nvpmodel` | `scripts/sim/jetson_profile.py PID out.json` (read-only) | ready |
| Deployment | `DEPLOY_JETSON.md` | ready |
| Measurements to supply | `docs/HARDWARE_BRINGUP.md` §1 (rows 1–35) | open |

## 2. Recording format

`frc_perception/frame_recording.py` (standard library only). A recording
directory holds `recording.json` (camera configs at record time),
`index.jsonl` (one line per frame: camera, seq, epoch, capture timestamp,
receive time, timestamp source and uncertainty, file) and lossless PNGs per
camera; mono stays mono. Recording never blocks capture: a bounded queue
feeds a writer thread, and a full queue counts a dropped recording frame
instead of waiting. Encode failures (for example a full disk) are counted
and reported, not raised. Recorder drops are reported separately from
frames the camera or pipeline lost.

## 3. Bring-up order (drive output disabled throughout)

1. One camera at a time: `camera_preview.py` for format, then
   `calibrate_intrinsics.py` at the capture resolution.
2. Both cameras together: `record_cameras.py --seconds 60`, robot still.
   Read `timing.json`: measured rate per camera against the requested
   rate, timing gaps, `seq_missing`, reconnects, receive-minus-capture
   latency, nearest-frame skew between cameras, and recorder drops.
   Repeat with YOLO running in a second process to see the effect of load.
3. The same with the robot pushed by hand through a turn (drive disabled),
   to see motion blur and rolling timestamps.
4. Replay those recordings offline: `python run.py --replay front=DIR
   --replay rear=DIR ...`, then `benchmark_detector.py` and
   `replay_detector.py` on the same frames with `.pt` and with a `.engine`
   built on the Jetson itself.
5. Profile the live process: `scripts/sim/jetson_profile.py`.
6. Only then the receiver-on-blocks and taped-goal steps in
   `docs/HARDWARE_BRINGUP.md`.

## 4. Compute and memory considerations (to measure, not assumed)

- The Orin Nano Super's 8 GB is shared between CPU and GPU. Two camera
  streams, decoded frames, the YOLO model, TensorRT workspace and Python
  all come out of the same pool. Measure resident memory and `tegrastats`
  RAM with both cameras and inference running, warm, after 10 minutes.
- Two cameras double decode and inference work. Options to compare on the
  hardware: one batched inference call for both frames; alternating
  cameras per cycle; a lower resolution or rate for the rear camera.
  Choose by the measured cycle time and missed deadlines, not by
  expectation.
- TensorRT engines are tied to the exact JetPack, TensorRT version and
  GPU; build them on the robot's Jetson. FP16 is the documented default.
- Thermal throttling changes all timing; repeat measurements after
  10 minutes in the robot's enclosure.

## 5. Measurements to collect (in addition to HARDWARE_BRINGUP §1)

| # | Measurement | Tool | Feeds |
|---|---|---|---|
| P4-1 | Delivered rate and timing gaps per camera, both running | `record_cameras.py` | `CameraConfig.fps`, freshness limits |
| P4-2 | Receive-minus-capture latency per camera, and its spread | `timing.json` | `exposure_latency_s`, timestamp uncertainty |
| P4-3 | Front/rear nearest-frame skew | `timing.json` | cross-camera association window |
| P4-4 | Reconnect frequency under vibration and cable strain | `timing.json` reconnects | camera health limits |
| P4-5 | Detector p50/p95/p99 latency, `.pt` vs `.engine`, 1 vs 2 cameras | `benchmark_detector.py` | inference scheduling choice |
| P4-6 | Whole-cycle time and missed deadlines with both cameras | decision logs + `jetson_profile.py` | `navigation.planning_deadline_s` |
| P4-7 | Resident memory, GPU memory, temperature and clocks after 10 min | `jetson_profile.py` (`tegrastats`) | model size and resolution choice |
| P4-8 | Recorder drop rate on the NVMe at full rate | `record_cameras.py` summary | whether to record in matches |
| P4-9 | Rear camera mount, lens and calibration | tape, inclinometer, `calibrate_intrinsics.py` | rear `CameraConfig` |
| P4-10 | Robot detection rate vs range per camera, real images | recordings labelled offline | detector thresholds, `view_clear_range_m` |
