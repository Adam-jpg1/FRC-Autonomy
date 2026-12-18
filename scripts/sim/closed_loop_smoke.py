"""Exercise held teleop assist against a local, patched Java physics simulator."""
import argparse
import json
import math
import os
from pathlib import Path
import secrets
import struct
import time

import ntcore


def pose(raw):
    values = struct.unpack("<ddd", raw) if len(raw) == 24 else ()
    return values if values and all(map(math.isfinite, values)) else None


def wait(label, ready, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if ready():
            return
        time.sleep(.02)
    raise TimeoutError(label)


def run(args):
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        raise ValueError("trial duration must be positive and finite")
    if args.stick_held and (not args.manual or args.no_assist):
        raise ValueError("--stick-held requires held assist and --manual")
    pad = None
    capture = []
    if args.gamepad:
        from gamepad import Gamepad
        if (not os.environ.get("FRC_SIM_SESSION") or args.driver_log or args.auto or args.no_intake
                or args.manual or args.no_assist or args.blocked):
            raise ValueError("gamepad requires an isolated simulation trial")
        pad = Gamepad()
    driver = None
    if args.driver_log:
        from gamepad import read_recording
        if (not os.environ.get("FRC_SIM_SESSION") or args.no_assist or args.auto
                or args.manual or args.no_intake or args.blocked):
            raise ValueError("driver replay requires an isolated simulation trial")
        driver = read_recording(args.driver_log, args.seconds)
    nt = ntcore.NetworkTableInstance.create()
    nt.setServer("127.0.0.1", 5810)
    nt.startClient4("7447-local-trial")
    h = nt.getTable("Sim").getSubTable("Harness")
    sim = nt.getTable("Sim")
    jetson = nt.getTable("Jetson")
    axes = h.getDoubleArrayTopic("Axes").publish()
    buttons = h.getIntegerTopic("Buttons").publish()
    enabled = h.getBooleanTopic("Enabled").publish()
    active = h.getBooleanTopic("Active").publish()
    mode = h.getStringTopic("Mode").publish()
    station = h.getStringTopic("Station").publish()
    start = h.getDoubleArrayTopic("ResetPose").publish()
    reset = h.getIntegerTopic("ResetSeq").publish()
    reset_field = sim.getIntegerTopic("ResetFieldSeq").publish()
    ack = h.getIntegerTopic("ResetAck").subscribe(0)
    field_ack = sim.getIntegerTopic("ResetFieldAck").subscribe(0)
    applied = h.getIntegerTopic("Applied").subscribe(0)
    hold = sim.getBooleanTopic("HoldJetsonDrive").publish()
    actor_spec = sim.getSubTable("Actors").getStringTopic("Config").publish()
    actor_seq = sim.getSubTable("Actors").getIntegerTopic("Seq").publish()
    # FRC_SIM_ACTOR_GO=1: actors hold at their starts until released on the
    # same flush that enables the trial (needs team patch 0020).
    actor_go = sim.getSubTable("Actors").getIntegerTopic("Go").publish()
    # Observe small telemetry topics at the robot period when requested.
    # Keep the large field inventory streams at their existing cadence.
    sample_options = (ntcore.PubSubOptions(periodic=.02),) if args.sample_20ms else ()
    truth = sim.getRawTopic("TruePose").subscribe("struct:Pose2d", b"", *sample_options)
    estimated = nt.getRawTopic("/DriveState/Pose").subscribe("struct:Pose2d", b"", *sample_options)
    hopper = sim.getIntegerTopic("FuelInHopper").subscribe(-1, *sample_options)
    collected = sim.getIntegerTopic("FuelCollected").subscribe(-1, *sample_options)
    intake = sim.getBooleanTopic("IntakeRunning").subscribe(False, *sample_options)
    override = sim.getBooleanTopic("IntakeAlwaysOn").subscribe(False)
    beat = jetson.getIntegerTopic("Heartbeat").subscribe(-1)
    goal = jetson.getRawTopic("Goal").subscribe("struct:Pose2d", b"", *sample_options)
    valid = jetson.getBooleanTopic("GoalValid").subscribe(False, *sample_options)
    reason = jetson.getStringTopic("GoalReason").subscribe("", *sample_options)
    fast = ntcore.PubSubOptions(periodic=.01)
    latency = nt.getDoubleTopic("/Perception/perception_latency_ms").subscribe(-1., fast)
    decision_age = nt.getDoubleTopic("/SmartDashboard/JetsonDrive/DecisionAgeMs").subscribe(-1., fast)
    vision = sim.getBooleanTopic("DisableVision").publish()
    state = nt.getStringTopic("/SmartDashboard/JetsonDrive/State").subscribe("", fast)
    request = nt.getDoubleArrayTopic("/SmartDashboard/JetsonDrive/Translation").subscribe(
        [], ntcore.PubSubOptions(periodic=.01, sendAll=True, pollStorage=64))
    lifecycle = nt.getDoubleArrayTopic("/SmartDashboard/JetsonDrive/Lifecycle").subscribe(
        [], ntcore.PubSubOptions(periodic=.01, sendAll=True, pollStorage=64))
    motion = os.getenv("FRC_SIM_MOTION")
    queue = ntcore.PubSubOptions(periodic=.01, sendAll=True, pollStorage=64)
    reference = nt.getDoubleArrayTopic("/SmartDashboard/JetsonDrive/Reference").subscribe([], queue)
    stages = nt.getDoubleArrayTopic("/Sim/DecisionStages").subscribe([], queue)
    execution = nt.getDoubleArrayTopic("/SmartDashboard/JetsonDrive/Execution").subscribe([], fast)
    active_path = nt.getDoubleArrayTopic("/SmartDashboard/PathPlanner/Field/Active Path").subscribe([], fast)
    control = nt.getStringTopic("/SmartDashboard/Autopilot/Mode").subscribe("", *sample_options)
    selector = nt.getStringTopic("/SmartDashboard/Auto Chooser/selected").publish()
    selected = nt.getStringTopic("/SmartDashboard/Auto Chooser/active").subscribe("")
    chooser_options = nt.getStringArrayTopic("/SmartDashboard/Auto Chooser/options").subscribe([])
    actors_applied = sim.getSubTable("Actors").getStringTopic("Applied").subscribe("")
    viewport = nt.getTable("Perception").getSubTable("viz")
    plan = viewport.getDoubleArrayTopic("plan_poses").subscribe([])
    targets = viewport.getDoubleArrayTopic("target_pose").subscribe([])
    observations = viewport.getDoubleArrayTopic("fuel_poses").subscribe([])
    pieces = sim.getDoubleArrayTopic("Fuel").subscribe([])
    robots = sim.getDoubleArrayTopic("Robots").subscribe([])
    drivespeed = nt.getRawTopic("/DriveState/Speeds").subscribe("struct:ChassisSpeeds", b"", *sample_options)
    session = sim.getStringTopic("Session").subscribe("")
    driver_events = {name: nt.getDoubleTopic("/SmartDashboard/SimDriver/"+name).subscribe(-1., fast)
                     for name in ("AxesRead", "DsApplied", "DefaultRequest")}
    drive_time = nt.getDoubleTopic("/DriveState/Timestamp").subscribe(-1., *sample_options)
    ticks = sim.getIntegerTopic("PhysicsTicks").subscribe(0, *sample_options)
    freeze = sim.getBooleanTopic("FreezeCamera").publish()
    fixture = os.environ.get("FRC_SIM_FIXTURE", "standard")
    seq = secrets.randbits(51) + 1
    rows = []
    from fixtures import FUEL
    result = dict(architecture=os.getenv("FRC_SIM_EXECUTION"), stimulus=motion, refine=os.getenv("FRC_SIM_REFINE")=="1", swerve=os.getenv("FRC_SIM_SWERVE")=="1", rear=os.getenv("FRC_SIM_REAR")=="1",
                  stable=os.getenv("FRC_SIM_STABLE")=="1", coverage=os.getenv("FRC_SIM_COVERAGE") == "1", continuity=os.getenv("FRC_SIM_CONTINUITY") == "1", sample_20ms=args.sample_20ms, driver="live SDL" if pad else "recorded axes" if driver else "assist",
                  sensor=os.environ.get("FRC_SENSOR_TEST","normal"),
                  trajectory=os.environ.get("FRC_SIM_TRAJECTORY")=="1",
                  adaptive=os.environ.get("FRC_SIM_ADAPTIVE")=="1",
                  sweeps=os.environ.get("FRC_SIM_SWEEPS")=="1",
                  camera_seed=int(os.environ.get("FRC_CAMERA_SEED", "0")),
                  start=args.start, station=args.station, actors=args.actors, seconds=args.seconds,
                  fixture=fixture, seed=args.seed, reset_seq=seq, passed=False)
    try:
        wait("simulation telemetry", lambda: pose(truth.get()) and collected.get() >= 0, 60)
        if os.environ.get("FRC_SIM_SESSION"):
            wait("runner session identity", lambda: session.get() == os.environ["FRC_SIM_SESSION"], 5)
        first_beat = beat.get()
        fresh = os.environ.get("FRC_SIM_FRESH_PERCEPTION") == "1"
        result["fresh_perception"] = fresh
        if not fresh:
            wait("new perception decision", lambda: beat.get() > max(0, first_beat), 25)
        vision.set(args.blackout)
        active.set(True)
        enabled.set(False)
        axes.set([0.] * 6)
        buttons.set(0)
        hold.set(False)
        station.set(args.station)
        mode.set("teleop")
        hold_actors = os.environ.get("FRC_SIM_ACTOR_GO") == "1"
        result["actor_go"] = hold_actors
        spec = {"seed": args.seed, "actors": args.actors}
        if hold_actors:
            spec["hold_until_go"] = True
        spec = json.dumps(spec)
        actor_spec.set(spec)
        actor_seq.set(seq)
        nt.flush()
        # Bench the default defender before placing a test piece near it.
        wait("actor configuration", lambda: actors_applied.get() == spec, 3)
        if pad:
            wait("Start on neutral gamepad", pad.ready, 60)
        start.set(args.start)
        reset_field.set(seq)
        reset.set(seq)
        nt.flush()
        wait("field and pose reset acknowledgments",
             lambda: ack.get() == seq and field_ack.get() == seq and collected.get() == 0, 6)
        wait("physical start pose", lambda: math.dist(pose(truth.get())[:2], args.start[:2]) < .15, 3)
        if fixture != "standard":
            wait("fixture inventory", lambda: len(pieces.get()) == (0 if fixture == "empty" else 3*len(FUEL.get(fixture, [None]))), 4)
        if args.settle:
            # Allow the JVM to warm up with the same inventory. Restore every
            # fixture and actor before starting the measured interval.
            previous_time, previous_ticks = time.monotonic(), ticks.get()
            def steady():
                nonlocal previous_time, previous_ticks
                elapsed = time.monotonic()-previous_time
                if elapsed < 1.5:
                    return False
                ratio = (ticks.get()-previous_ticks)*.004/elapsed
                previous_time, previous_ticks = time.monotonic(), ticks.get()
                return .95 < ratio < 1.05
            wait("steady physics before final reset", steady, 45)
            seq += 1
            result["reset_seq"] = seq
            actor_seq.set(seq)
            reset_field.set(seq)
            reset.set(seq)
            nt.flush()
            wait("warm reset", lambda: ack.get()==seq and field_ack.get()==seq and collected.get()==0,6)
            wait("warm start pose", lambda: math.dist(pose(truth.get())[:2],args.start[:2])<.15,3)
            if fixture!="standard":
                wait("warm inventory",lambda: len(pieces.get())==(0 if fixture=="empty" else
                     3*len(FUEL.get(fixture,[None]))),4)
        first_beat = beat.get()
        if fresh:
            # Session-scoped signal carries no fixture data to the sensor process.
            (args.out.parent / ("ready-" + os.environ["FRC_SIM_SESSION"])).touch(exist_ok=False)
            wait("new perception decision", lambda: beat.get() > max(0, first_beat), 25)
            first_beat = beat.get()
        wait("fresh post-reset decision", lambda: pose(estimated.get()) and
             math.dist(pose(estimated.get())[:2], args.start[:2]) < .2 and beat.get() > first_beat + 4, 5)
        result["sync_reset"] = os.environ.get("FRC_SIM_ALIGN_RESET") == "1"
        if result["sync_reset"]:
            def yaw_ready():
                measured = pose(estimated.get())
                return measured and abs(math.remainder(measured[2]-args.start[2], math.tau)) < math.radians(1)
            wait("post-reset estimated yaw", yaw_ready, 2)
        if args.auto:
            wait("team auto chooser options", lambda: args.auto in chooser_options.get(), 4)
            selector.set(args.auto)
            wait("active chooser selection", lambda: selected.get() == args.auto, 4)
            mode.set("auto")
            enabled.set(True)
            nt.flush()
            def auto_motion():
                speed = pose(drivespeed.get())
                if state.get() == "FOLLOWING":
                    raise AssertionError("Jetson assist in autonomous")
                return speed and math.hypot(*speed[:2]) > .25
            wait("team autonomous wheel motion", auto_motion, 8)
            result["auto_speeds"] = pose(drivespeed.get())
            result["team_auto"] = selected.get()
            if state.get() == "FOLLOWING":
                raise AssertionError("Jetson assist in autonomous")
            mode.set("teleop")
        if pad:
            if any(abs(v)>.1 for v in pad.read()):
                raise ValueError("release sticks and trigger before enabling")
            driver = [dict(t=0., axes=[0.]*6)]
            capture.extend(driver)
        enabled.set(True)
        index = 0
        axes.set(driver[0]["axes"] if driver else [0., 0., float(not args.no_intake), 0., 0., 0.])
        hold.set(not args.no_assist and not driver)
        if hold_actors:
            actor_go.set(seq)
        nt.flush()
        initial_ticks = ticks.get()
        t0 = time.monotonic()
        result["start_monotonic_s"] = t0
        result.update(duration_clock="physics" if args.physics_duration else "host", initial_ticks=initial_ticks)
        def active_window():
            elapsed = time.monotonic()-t0
            if args.physics_duration:
                if elapsed > 6*args.seconds+2:
                    raise TimeoutError("physics clock stalled")
                return .004*(ticks.get()-initial_ticks) < args.seconds
            return elapsed < args.seconds
        while active_window():
            t = time.monotonic() - t0
            if driver:
                elapsed = .004*(ticks.get()-initial_ticks) if args.physics_duration else t
                if pad and elapsed > capture[-1]["t"] and elapsed <= args.seconds:
                    capture.append(dict(t=elapsed, axes=pad.read()))
                    driver = capture
                while index+1<len(driver) and driver[index+1]["t"]<=elapsed:
                    index += 1
                axes.set(driver[index]["axes"])
                if state.get()=="FOLLOWING":
                    raise AssertionError("assist during driver replay")
            p = pose(truth.get())
            if not nt.isConnected() or p is None or collected.get() < 0 or override.get():
                raise RuntimeError("missing telemetry or unexpected intake override")
            if args.freeze_at is not None and t >= args.freeze_at and "freeze_s" not in result:
                freeze.set(True)
                nt.flush()
                result["freeze_s"] = t
            if ((args.bridge_dropout or args.bridge_stall) and "cut_s" not in result and state.get() == "FOLLOWING"
                    and math.dist(p[:2], args.start[:2]) > .25):
                result["cut_s"] = t
                (args.out.parent / "drop.request").touch()
            if args.reset_moving and "moving_reset_s" not in result and math.dist(p[:2], args.start[:2]) > .35:
                reset.set(seq + 1)
                nt.flush()
                result["moving_reset_s"] = t
            tick_sample = ticks.getAtomic()
            rows.append(dict(t=t, references=[e.value for e in reference.readQueue()],
                             stages=[e.value for e in stages.readQueue()], java_requests=[e.value for e in request.readQueue()], lifecycle=[e.value for e in lifecycle.readQueue()], execution=execution.get(), tick_nt_us=tick_sample.time, tick_server_us=tick_sample.serverTime,
                             nt_read_us=ntcore._now(), drive_timestamp=drive_time.get(), java_path_deg=active_path.get(), perception_latency_ms=latency.get(), ticks=tick_sample.value,
                             java_age_ms=decision_age.get(), goal_age_ms=(ntcore._now()-goal.getLastChange())/1000,
                             plan=plan.get(), target=targets.get(), observations=observations.get(),
                             fuel=pieces.get() if len(rows)%5 == 0 else None, robots=robots.get(),
                             speeds=pose(drivespeed.get()), truth=p, estimate=pose(estimated.get()), goal=pose(goal.get()),
                             valid=valid.get(), reason=reason.get(), heartbeat=beat.get(),
                             state=state.get(), mode=control.get(), collected=collected.get(),
                             intake=intake.get(),hopper=hopper.get()))
            time.sleep(.02)
        result["end_ticks"] = ticks.get()
        result["end_host_s"] = time.monotonic()-t0
        result["elapsed_physics_s"] = .004*(result["end_ticks"]-initial_ticks)
        distance = max(math.dist(r["truth"][:2], args.start[:2]) for r in rows)
        pickups = [r for r in rows if r["collected"] > 0]
        result.update(max_displacement_m=distance, collected=rows[-1]["collected"],
                      time_to_first_pickup_s=pickups[0]["t"] if pickups else None,
                      valid_fraction=sum(r["valid"] for r in rows) / len(rows))
        result["physics_realtime_factor"] = (ticks.get()-initial_ticks)*.004/rows[-1]["t"]
        from trial_clock import qualify
        result["clock_quality"] = qualify(rows)
        if ticks.get() <= initial_ticks or not any(r["estimate"] for r in rows):
            raise AssertionError("missing physics or odometry")
        if args.freeze_at is not None:
            tail = [r for r in rows if r["t"] > args.freeze_at + 1]
            if not tail or any(r["valid"] or r["state"] == "FOLLOWING" for r in tail):
                raise AssertionError("camera freeze failed to inhibit assist")
        if args.bridge_stall:
            if "cut_s" not in result:
                raise AssertionError("no active command for bridge pause")
            during = [r for r in rows if .35 < r["t"] - result["cut_s"] < .6]
            if not during or any(r["state"] == "FOLLOWING" for r in during):
                raise AssertionError("assist still active during stalled bridge")
            if rows[-1]["heartbeat"] <= during[-1]["heartbeat"]:
                raise AssertionError("bridge did not recover")
        if args.bridge_dropout:
            cut = float((args.out.parent / "drop.time").read_text()) - t0
            after = [r for r in rows if r["t"] >= cut]
            if not after or after[0]["state"] != "FOLLOWING":
                raise AssertionError("assist already inactive at bridge termination")
            idle = next((r for r in after if r["state"] == "IDLE"), None)
            if idle:
                result["cut_to_idle_ms"] = (idle["t"] - cut)*1000
            if not idle or any(r["state"] == "FOLLOWING" for r in after if r["t"] > idle["t"]):
                raise AssertionError("bridge loss did not cancel assist")
        if args.reset_moving and ack.get() != seq + 1:
            raise AssertionError("reset during motion unacknowledged")
        if args.blocked and (distance > .2 or pickups):
            raise AssertionError("unexpected motion or pickup against parked blocker")
        expect_drive = not (driver or args.blocked or args.no_assist or fixture == "empty"
                            or args.freeze_at is not None or args.bridge_dropout or args.bridge_stall)
        if motion:
            if distance < .10 or not any(r["references"] for r in rows):
                raise AssertionError("missing executed motion or reference trace")
            if motion == "invalid" and any(r["state"]=="FOLLOWING" for r in rows if r["t"]>1.5):
                raise AssertionError("invalid reference retained authority")
        elif fixture == "empty" and not args.no_assist and not driver:
            if result["adaptive"]:
                if distance < .25 or not any(r["mode"] == "PATHFIND" for r in rows):
                    raise AssertionError("mobile search did not execute")
            elif distance > .2 or max(abs(r["truth"][2]-args.start[2]) for r in rows) < .25:
                raise AssertionError("expected stationary search rotation")
        if args.no_assist and fixture == "single" and pickups:
            raise AssertionError("unexpected pickup while released")
        if args.no_assist and distance > .15:
            raise AssertionError("robot moved with assist released")
        if expect_drive and not any(r["state"] == "FOLLOWING" for r in rows):
            raise AssertionError("no running Jetson command")
        if expect_drive and distance < .15:
            raise AssertionError("assist did not move robot")
        if args.no_intake and (pickups or any(r["intake"] for r in rows)):
            raise AssertionError("pickup or roller activity with intake released")
        if expect_drive and not args.no_intake and not (pickups and any(r["intake"] for r in rows)):
            raise AssertionError("no physical pickup through driver intake binding")
        if args.stick_held:
            result["stick_publish_host_s"] = time.monotonic()
            before_input = driver_events["DsApplied"].get()
            axes.set([0., -.45, 0., 0., 0., 0.])
            nt.flush()
            wait("stick applied while assist held",lambda:driver_events["DsApplied"].get()>before_input,2)
        following_at_release = state.get() == "FOLLOWING"
        hold.set(False)
        nt.flush()
        released = time.monotonic()
        if (not args.no_assist or args.manual) and not driver:
            if args.no_assist:
                # An unscheduled JetsonDrive has never published its end state.
                if any(row["state"] == "FOLLOWING" for row in rows):
                    raise AssertionError("unassisted control unexpectedly scheduled assist")
            else:
                wait("assist cancelled on release", lambda: state.get() == "IDLE", 2)
            if following_at_release:
                result["release_to_observed_idle_ms"] = 1000*(time.monotonic()-released)
            if args.manual:
                def translation_speed():
                    speeds = pose(drivespeed.get())
                    return math.hypot(*speeds[:2]) if speeds else math.inf
                if args.stick_held:
                    manual = result["stick_publish_host_s"]
                    wait("first default translating request",lambda:driver_events["DefaultRequest"].get()
                         >= driver_events["DsApplied"].get()>0,3)
                else:
                    wait("drivetrain stationary", lambda: translation_speed() < .08, 4)
                    result["release_to_stationary_ms"] = 1000*(time.monotonic()-released)
                    manual = time.monotonic()
                    axes.set([0., -.45, 0., 0., 0., 0.])
                    nt.flush()
                result["stick_publish_host_s"] = manual
                result["stick_publish_ticks"] = ticks.get()
                def response():
                    speed = translation_speed()
                    if math.isfinite(speed) and speed > .08:
                        result.setdefault("stick_to_first_observed_speed_ms", (time.monotonic()-manual)*1000)
                        result.setdefault("first_speed_ticks", ticks.get())
                    return .25 < speed < math.inf
                wait("driver control resumes", response, 3)
                result["driver_fpga_s"] = {name: sub.get() for name,sub in driver_events.items()}
                if state.get() == "FOLLOWING":
                    raise AssertionError("assist resumed during manual takeover")
                result["stick_to_motion_ms"] = 1000*(time.monotonic()-manual)
        errors = sorted(math.dist(r["truth"][:2], r["estimate"][:2]) for r in rows if r["estimate"])
        ages = sorted(r["goal_age_ms"] for r in rows if r["heartbeat"] > 0)
        frame_ages = sorted(r["perception_latency_ms"] for r in rows if r["perception_latency_ms"] > 0)
        java_ages = sorted(r["java_age_ms"] for r in rows
                           if r["java_age_ms"] >= 0 and r["state"] == "FOLLOWING")
        result["goal_changes"] = sum(a["goal"] != b["goal"] for a, b in zip(rows, rows[1:]))
        for name, values in (("observed_goal_age_ms", ages), ("pose_error_m", errors),
                             ("perception_latency_ms", frame_ages), ("sampled_accepted_age_ms", java_ages)):
            if values:
                result[name] = {str(q): values[round((len(values)-1)*q/100)] for q in (50,95,99,100)}
        result["pieces_per_minute"] = result["collected"]*60/rows[-1]["t"]
        if capture:
            from gamepad import validate_recording
            validate_recording(capture, args.seconds)
        result["passed"] = True
    except BaseException as exc:
        # Recorded so a failed trial can be classified later (benchmark
        # manifests keep failed trials instead of dropping them).
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            if os.environ.get("FRC_SIM_SESSION") and session.get() != os.environ["FRC_SIM_SESSION"]:
                raise RuntimeError("simulator session mismatch")
            vision.set(False)
            freeze.set(False)
            before = applied.get()
            hold.set(False)
            axes.set([0.] * 6)
            buttons.set(0)
            enabled.set(False)
            nt.flush()
            if before and nt.isConnected():
                wait("disable applied", lambda: applied.get() >= before + 2, 2)
            active.set(False)
            nt.flush()
        finally:
            nt.stopClient()
            ntcore.NetworkTableInstance.destroy(nt)
            if capture:
                with args.out.with_name("driver.json").open("x") as stream:
                    json.dump(capture,stream)
            args.out.write_text(json.dumps(dict(metrics=result, rows=rows), allow_nan=False))


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--driver-log", type=Path)
    p.add_argument("--gamepad", action="store_true", help="live SDL Xbox axes, no assist")
    p.add_argument("--settle", action="store_true")
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--start", type=float, nargs=3, default=[6., 3.8, 0.])
    p.add_argument("--station", choices=["Blue1", "Red1"], default="Blue1")
    p.add_argument("--sample-20ms", action="store_true", help="request 20 ms small-topic telemetry from desktop NT")
    p.add_argument("--physics-duration", action="store_true", help="end at requested tick span, retaining live watchdogs; use clock_quality for eligibility")
    p.add_argument("--stick-held", action="store_true", help="apply driver input before assist release (use with --manual)")
    p.add_argument("--manual", action="store_true")
    p.add_argument("--blocked", action="store_true", help="expect no translation or pickup")
    p.add_argument("--blackout", action="store_true", help="pause simulated tag cameras")
    p.add_argument("--bridge-stall", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--bridge-dropout", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--reset-moving", action="store_true")
    p.add_argument("--freeze-at", type=float)
    p.add_argument("--auto", help="team auto chooser name to run before teleop")
    p.add_argument("--actors", type=json.loads, default=[])
    p.add_argument("--no-assist", action="store_true")
    p.add_argument("--no-intake", action="store_true")
    return p


if __name__ == "__main__":
    run(arguments().parse_args())
