# Perception ↔ NT bridge IPC (version 1)

## Why there are two processes

The Jetson's perception process runs Python 3.10 (JetPack 6.2). pyntcore
2026.2.2 publishes aarch64 wheels only for CPython 3.11–3.14, so
`import ntcore` fails there. The bridge (`nt_bridge/`, Python 3.12) owns
the Jetson's **only** NetworkTables connection. Perception talks to it over
localhost UDP.

On a laptop with Python 3.11+ and pyntcore installed, perception can use
ntcore directly. `networktables.backend` chooses the path:

| value | path |
|---|---|
| `auto` (default) | direct if `import ntcore` works, otherwise the bridge |
| `direct` | ntcore in the perception process |
| `bridge` | always the bridge |

Both paths use the same NT code (`frc_perception.nt_io.NetworkTablesIO`):
the bridge runs it and forwards what it reads, so the two cannot disagree
about topic names, types or timestamps.

## Running the bridge

```bash
cd nt_bridge && uv sync && uv run python -m nt_bridge --profile frc_7447
```

Options: `--server 127.0.0.1` (desktop simulation), `--team 7447`,
`--period 0.005`. It refuses to start without pyntcore and says why.

`python run.py --check` reports whether the bridge is reachable. On the
Jetson platform, an unreachable bridge is a **FAIL**: there is no other way
to read the robot pose, so the pose would stay invalid and no goal would be
published.

## Wire format

One message per UDP datagram, both directions:

```
[4-byte big-endian unsigned length N][N bytes of UTF-8 JSON object]
```

Every object carries `"v": 1` and `"type"`. A datagram with a wrong length,
bad JSON, another version or an unknown type is **counted and dropped**
(`decode_errors`); it never raises into the control loop. Encoders refuse
NaN and infinity (JSON has none); diagnostics payloads replace them with
`null`, and the bridge publishes `null` as NaN again.

Datagrams are capped at 60 000 bytes. Pose samples are batched 64 per
datagram.

Default ports (config `networktables.*`): the bridge listens on
`bridge_port` (5820) and sends to perception on `bridge_perception_port`
(5821), both on `bridge_host` (127.0.0.1).

## Messages

### Bridge → perception

| type | fields | meaning |
|---|---|---|
| `heartbeat` | `seq`, `nt_connected`, `perception_alive`, `forwarded_samples`, `clock_offset_us`, `clock_gap_us`, `clock_max_drift_us`, `clock_drift_alarm`, `clock_measurements` | sent every bridge loop |
| `sim_truth` | `pose`, `fuel`, `robots`, `sequence`, `sample_time` | loopback simulation only, one CameraSample snapshot in the shared host clock |
| `pose_samples` | `samples`: list of rows `[t, x, y, theta]` or `[t, x, y, theta, vx, vy, omega]` | every robot pose sample since the last loop, oldest first |
| `alliance` | `is_red`: `true`, `false` or `null` (unknown) | every 0.1 s |

In a pose row, `t` is the sample's NT value time converted to **Jetson
`time.monotonic()` seconds** (see Clocks). `x`, `y` are metres and `theta`
radians, in the blue-origin field frame. `vx, vy, omega` are the
**robot-relative** chassis speeds (m/s, rad/s) when the speeds stream
supplied them.

### Perception → bridge

| type | fields | NT effect |
|---|---|---|
| `heartbeat` | `seq` | tracked as `perception_alive` |
| `perception_status` | `payload`: the `Perception` table dict | published to `Perception/*`, unchanged |
| `table` | `table`, `payload` | published to that table (e.g. `Perception/viz`, `VirtualControllerStatus`) |
| `jetson_outputs` | `outputs` | the `Jetson/*` goal topics (K10): `topics` (absolute names), `goal` [x, y, θ] (null = NaN), `created_at` (host monotonic seconds), `speed_limit_mps`, `goal_valid`, `goal_reason`, `heartbeat`, `robots` [x0, y0, r0, …]. The bridge encodes `goal` as a `struct:Pose2d` and registers the Pose2d/Translation2d/Rotation2d struct schemas. |

## Connected means

Perception treats NetworkTables as **connected** only when a bridge
heartbeat arrived within `bridge_timeout_s` (0.5 s) **and** that heartbeat
says the bridge's own NT client is connected. Otherwise:

- `read_pose_samples()` returns nothing, so the pose goes invalid on its
  freshness timeout;
- the alliance reads as unknown;
- the receiver expires the last coherent decision after 200 ms. See [Team integration](TEAM_INTEGRATION_PROPOSAL.md).

## Clocks

Inside perception every timestamp is `time.monotonic()` seconds. ntcore
stamps values in its own microsecond time base (`ntcore._now()`), and it
already converts the server's time into that local base for every value it
receives. The bridge measures

```
offset_us = ntcore._now() - time.monotonic() * 1e6
```

by reading both clocks back to back ten times and keeping the reading with
the smallest gap between the calls (the gap bounds the error). It
re-measures every `clock_offset_period_s` (5 s). If the offset drifts by
more than `clock_drift_alarm_us` (1 ms) from its first value, it logs an
error and sets `clock_drift_alarm` in its heartbeat.

A sample's Jetson time is `(value.time - offset_us) / 1e6`. The roboRIO's
and CTRE's clocks are never subtracted from Jetson time.

## Versioning

A change that an old reader would misread bumps `v`. A reader rejects
every other version, so a mismatched pair shows up as `decode_errors` and
a disconnected bridge, never as misread numbers.
