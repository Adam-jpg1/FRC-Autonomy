# Seeing the decision: snapshots, replay and the live view

## One snapshot per decision

Every control cycle, `PerceptionApp.snapshot()` builds one record (schema
`frc-decision/2`; `/1` logs still load). A run starts with a header (`frc-decision-header/1`) that
carries the run id, profile, config hash, map id and sha256, and the
tag-layout variant. Each snapshot holds:

- `cycle`, timestamp, per-camera frame seq / epoch / measurement time;
- pose and validity, plus its source and age;
- tracks: id, kind, alliance votes, age, observed position, predicted position
  and staleness;
- candidates with their score terms (density, freshness, distance, heading),
  rejection reasons and the selected target;
- the plan (plan id, path, clearance, why it was replanned) and, in
  `navigation.follower.path`, the exact path the follower consumed;
- pose `last_trusted` (position, evidence time and age) and odometry / tag
  ages; an invalid pose has `x`/`y`/`theta` = null;
- `navigation.authorization` (map gate) and terrain limits;
- the command: requested velocity, published axes, cleared axes, the
  receiver acknowledgement (`acknowledged` / `previous` / `stale` / `none`
  with the echoed heartbeat) and measured odometry velocity when fresh;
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

## The decision view (laptop): Drive and Field

One self-contained page, `tools/inspector/inspector.html`, renders both the
offline replay and the live view with the same code, transforms and data
semantics. It reads records of schema `frc-decision/1` and `frc-decision/2`
(older logs still open; an unknown schema is counted and reported, never
silently dropped).

```bash
python scripts/offline_demo.py --open                 # run the demo, write and open demo_output/replay.html
python -m tools.inspector.build logs/decisions -o replay.html   # any decision log
```

**Drive (default).** A white, rover-centred view from slightly behind and
above. Forward is always screen-up and the rover's left is screen-left; the
world turns around the rover (no smoothing, so ±180° is just a 2° turn).
Zoom with the +/− buttons or the mouse wheel; zoom never changes on its own.

- **Route:** the blue ribbon is `navigation.follower.path` of the displayed
  cycle, exactly as the follower consumed it, ending in a ring at the actual
  target (with an arrow for a required arrival heading). The page never
  plans or re-plans. No route is drawn while the pose is untrusted.
- **Intent:** a curved arrow for rotation in place (direction from the
  requested ω), a bar in front of the bumper for hold / stop (amber when
  translation is inhibited, green when arrived).
- **Trail:** short (4 s), dotted, grey; gaps where the pose was not trusted.
- **Fuel:** small balls at the tracked position, sized from
  `detector.fuel_diameter_m` (labelled "size assumed" until it is set).
- **Robots:** a round footprint, because no orientation is recorded for
  other robots. Neutral grey = alliance unknown (every mono camera);
  red/blue accent only for a *confirmed* alliance. Seen now = solid body;
  aging = flat dashed footprint with "last seen N s ago"; expired = outline.
  A dashed arrow is the tracker's 1 s velocity extrapolation, not a
  measurement. "not avoided" marks a track the planner did not use.
- **Map structures** are flat-shaded blocks labelled "from map"; terrain
  zones are tan; walls are low grey kerbs.
- **Seen vs unseen:** the camera wedge is lighter; everything else is
  hatched. Hatched means *unknown*, not clear. With an invalid pose nothing
  counts as seen.
- **Pose lost:** the rover is drawn as a dashed amber ghost at the record's
  `pose.last_trusted`, labelled with its evidence age. If no trusted pose
  ever existed the page says "Unlocalized" and draws no rover at all.

**Field** (secondary button): the whole field top-down with the same
objects, route and labels.

**Status line.** One sentence generated only from the record, e.g.
"Approaching fuel · 3.1 m", "Replanning · robot crossing ahead",
"Holding · no clear route", "Pose lost · translation inhibited". "Crossing"
is used only when the planner obstacle that invalidated the previous path
belongs to a moving track. Amber = degraded information (pose lost, map
unverified, deadline missed); red = fault (stale or mismatched receiver
feedback). Badges: REPLAY / LIVE · read-only, SYNTHETIC, "Reviewing
history" + "Return to live".

**Decision details** drawer (button or `d`): (1) what was observed: frames,
tracks with observed / predicted positions, evidence ages and frame ids,
counts, localization source and ages, last trusted pose; (2) the target, its
score terms, plan id, clearance, replan reason, follower phase; (3) every
rejected candidate and why; (4) requested (m/s, rad/s, frame) → published
axes with heartbeat → receiver status → measured odometry velocity. Feedback
for an earlier heartbeat is shown as **previous feedback**, never as the
acknowledgement of the current command. Also map authorization, terrain
limit, timing, unknowns, run / config / map identity, units and frames.

**Layers** (off by default unless noted): driven trail (on), unseen hatch
(on), labels (on), rejected candidates, score terms, planner inflation and
predicted obstacle circles (shown automatically during a `no_route` hold),
camera coverage outline, and SIM ground truth (purple outlines, evaluation
only; never fills perception gaps).

**Controls** (fit 1366×768): first, step ±1 (←/→), play/pause (space),
speed 0.25–4×, scrubber with event ticks (blue replan, black no-route,
amber pose dropout), and jump to previous/next Replan / No-route stop /
Pose dropout / Any stop. URL hash: `#cycle=N`, `view=field`, `drawer=1`,
`zoom=1.5`, `layers=truth,-trail`. Without a hash the page opens on the
first cycle that has a valid pose and a route; ⏮ goes to the start.

**What "age" means.** `pose.odometry_age_s` = cycle time − the roboRIO
odometry sample time (aligned clock); `last_trusted.age_s` = cycle time −
the time of the evidence the last valid pose was built on. The old
inspector's "age 0.0 ms" subtracted the pose estimate's own timestamp from
the cycle time, which are the same number, so it was always zero.

**Verification.** `node tools/inspector/browser_check.js <replay.html>
<log dir> [--live URL]` drives the real page in Chromium (run by
`tests/test_offline_demo.py` and `offline_demo.py --browser-check`).

## Live, read-only

```bash
pip install pyntcore              # laptop
python tools/live_bridge.py --team 1234        # or --server 10.12.34.2
# open http://127.0.0.1:5810/
python tools/live_bridge.py --from-log logs/decisions --rate 1   # rehearse without a robot
```

The bridge subscribes to `Perception/viz` and never publishes. A browser
that connects (or reconnects) first receives the bridge's bounded history
(last 1500 records of the current run), so the trail and last trusted pose
match the replay. Records are de-duplicated by run and cycle. Scrubbing or
pausing switches to "Reviewing history"; "Return to live" follows the newest
cycle again. A slow browser drops updates in the bridge's per-client queue;
nothing flows back to the Jetson.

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

## MapleSim recordings

Run the launcher in [SIM_FUTURE.md](SIM_FUTURE.md). The output directory now contains replay.html, metrics.json, events.json, raw trial.json, process logs, resource samples and the asynchronous decision JSONL. Add `--video` with Node Playwright and Chromium installed to capture replay.webm. Use a fresh output folder. Add `--compare /path/to/earlier/trial-directory` for comparison.html and keep both trial folders in the same relative locations. Use matching starts, station, actors and scenario flags. Only seed and fixture are checked automatically.

Drive follows the estimate. Use Field for overhead review, or Orbit and horizontal dragging for a different azimuth. Layers lets you follow an actor, disable simulator truth, or supply a local video whose time zero matches the assist request. The sample video is a screen recording. No hardware camera feed accompanies these synthetic detections.

The original inspector remains the renderer. The blue ribbon is the exact Jetson follower polyline. Green is the sampled Field2d Active Path array in meters with heading in degrees, published by PathPlannerLogging. A short alignment may have no path. Neither route is the executed trail. Gray dots follow the estimate and purple shows MapleSim travel. The green bar on the front indicates running rollers on the in-frame intake. No extension encoder was recorded. With truth enabled the solid actors and yellow pieces are physical, with dashed outlines for tracked observations. Structure drawings are illustrative and never change planner geometry.

After the children exit, the builder joins each active-period decision to the most recent observer poll on the same monotonic clock, within 100 ms. This bounds poll age only. NT topics update independently, and inventory is sampled every fifth poll. A route or state can lag the corresponding Java command. Goal and accepted decision ages include queueing and sampling. The speed derivative is a finite difference of body-frame speed components. The raw decision log retains warmup and shutdown. The bounded recorder can drop cycles under pressure. Check recorded_cycles and cycle_gaps in metrics.json. Explicit `--no-decision-log` benchmarks and legacy trials without a common clock use labeled NT samples only. The renderer does not infer a planner path from a target.

Rebuild from the repository root with `python scripts/sim/replay.py TRIAL/trial.json --out TRIAL/replay.html`. New graphics, comparisons and optional video run on the desktop after the control loop. Verify the supplied evidence tree with `node tools/inspector/physics_check.js /workspace/visual/runs`.
