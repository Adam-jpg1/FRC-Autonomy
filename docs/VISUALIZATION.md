# Seeing the decision: snapshots, replay and the live view

## One snapshot per decision

Every control cycle, `PerceptionApp.snapshot()` builds one record (schema
`frc-decision/1`). A run starts with a header (`frc-decision-header/1`) that
carries the run id, profile, config hash, map id and sha256, and the
tag-layout variant. Each snapshot holds:

- `cycle`, timestamp, per-camera frame seq / epoch / measurement time;
- pose and validity, plus its source and age;
- tracks: id, kind, alliance votes, age, observed position, predicted position
  and staleness;
- candidates with their score terms (density, freshness, distance, heading),
  rejection reasons and the selected target;
- the plan **the follower consumed** (plan id, path, clearance, why it was
  replanned);
- the command: requested velocity, published axes, cleared axes, and applied
  axes only when the receiver echoes our heartbeat;
- the stop / inhibit reason;
- visibility wedges (what the cameras could see this cycle);
- counts (all robots vs confirmed opponents vs teammates vs unknown);
- explicit `unknowns` (e.g. "alliance unknown", "no receiver feedback").

The offline demo adds an optional `sim` block with simulated ground truth. It
is for evaluation only and the decision code never reads it.

**Off the critical path.** `DecisionRecorder` uses a bounded queue and a
writer thread. A full queue drops the record and counts it; it never blocks.
Files rotate with a bounded record and file count. `LatestOnlyPublisher`
sends to NetworkTables on its own thread and keeps only the newest snapshot,
so a slow display skips updates instead of delaying the loop.
`tests/test_decision_trace.py` checks that submitting into a stalled disk
returns in under 50 ms for 50 records.

Logs go to `logging.decision_log_dir` (or `$FRC_DECISION_LOG_DIR`).

## Replay inspector (laptop, offline)

```bash
python -m tools.inspector.build logs/decisions -o replay.html
# open replay.html in any browser (self-contained, no network)
```

The inspector shows:

- **Field view:** static structures, field bounds, inflated obstacles, fuel
  and robots (observed vs predicted, stale ones faded, age labels), rejected
  candidates, the selected goal, the consumed plan, the driven trail, your
  footprint and heading, and seen vs unseen space (unseen is dimmed).
- **Panels:** *Why this target?*, *Alternatives rejected*, *What did it
  send?* (requested / published / applied, where applied is shown only with
  receiver feedback), *How old is the evidence?*, and *Unknowns / missing*.
- **Controls:** play / pause, step ±1, scrub, speed, follow live.
  `#cycle=N` jumps to a cycle; `#cycle=auto` jumps to the first `no_route`
  stop.
- **Sim truth:** a separately labelled layer, off by default and present
  only when the log has it.

When the planner finds no route, the banner reads `STOPPED [no_route]` and
there is no plan line.

## Live, read-only

```bash
pip install pyntcore              # laptop
python tools/live_bridge.py --team 1234        # or --server 10.12.34.2
# open http://127.0.0.1:5810/
python tools/live_bridge.py --from-log logs/decisions --rate 1   # rehearse without a robot
```

The bridge subscribes to `Perception/viz` and never publishes. It serves the
same inspector over SSE; "follow live" tracks the newest cycle, and pausing
keeps buffering.

## AdvantageScope

`Perception/viz` also carries numeric arrays that AdvantageScope's 2D field
can display:

| key | contents |
|---|---|
| `robot_pose` | `[x, y, theta]` (pose; check `pose_valid`) |
| `plan_poses` | flattened `[x, y, θ, …]`: the plan the follower consumed |
| `trail_poses` | driven trail |
| `robots_poses`, `fuel_poses` | tracked objects |
| `target_pose` | selected target |
| `cycle`, `plan_id`, `decision`, `stop_reason`, `snapshot_json`, `header_json` | identity and the full record |

These use the legacy numeric-array pose format, not WPILib structs. Recent
AdvantageScope versions accept it, but **no saved layout is included**
because none could be checked against a running AdvantageScope offline. The
inspector covers the panels AdvantageScope cannot show ("why", "rejected",
"evidence age").

All rendering happens on the laptop. The Jetson only publishes numbers and
JSON.
