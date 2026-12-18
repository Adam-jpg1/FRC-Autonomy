"""Start an isolated local Java/NT4 physics trial and retain its process logs."""
import argparse
import contextlib
import fcntl
import json
import tempfile
import uuid
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def perception_settings(env, fresh):
    # FRC_SIM_FRESH is a duration consumed by run.py, including for old revisions.
    env["FRC_SIM_FRESH_PERCEPTION"] = str(int(fresh))
    return {k: env.get(k) for k in (
        "FRC_SIM_FRESH_PERCEPTION", "FRC_SIM_FRESH", "FRC_SIM_VISIBILITY",
        "FRC_SIM_ROUTE_BUDGET", "FRC_SIM_KEEP", "FRC_SIM_LOOK",
        "FRC_SIM_SPLIT_YAW", "FRC_SIM_REAR", "FRC_SIM_REAR_HFOV")}


def stop(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=6)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        pass


def main():
    from sim.fixtures import FUEL
    from sim.benchmark_storage import check_space
    from sim.worker_usage import sample as worker_usage
    from sim.motion_fixture import CASES
    p = argparse.ArgumentParser()
    p.add_argument("--execution", choices=["endpoint", "rolling", "motion"], default="endpoint")
    p.add_argument("--trace-execution", action="store_true")
    p.add_argument("--fresh-perception", action="store_true",
                   help="start perception only after synchronized fixture reset (direct NT)")
    p.add_argument("--sync-reset", action="store_true", help="confirm disabled warm-reset yaw before enabling")
    p.add_argument("--motion", choices=CASES)
    p.add_argument("--continuity", action="store_true", help="enable bounded short-finish recovery in local Java simulation")
    p.add_argument("--refine", action="store_true", help="camera-aware search and compatible goals")
    p.add_argument("--swerve", action="store_true", help="enable independent intake headings with coverage")
    p.add_argument("--stable", action="store_true", help="use compatible pass retention")
    p.add_argument("--rear", action="store_true", help="second synthetic color camera")
    p.add_argument("--coverage", action="store_true", help="experimental multi-pass collection and execution feedback")
    p.add_argument("--trajectory", action="store_true", help="previous Phase 3A.2 corridors")
    p.add_argument("--density", action="store_true", help="legacy pocket and stationary search reference")
    p.add_argument("--adaptive", action="store_true", help="adaptive pockets, passes and neutral-zone search")
    p.add_argument("--sweeps", action="store_true", help="opt into rolling collection in simulation")
    p.add_argument("--limited-jit",action="store_true",help="test C1-only JVM on constrained desktops")
    p.add_argument("--sensor",choices=["normal","delay","noise","false-positive","drops"],default="normal")
    p.add_argument("--camera-seed", type=int, default=0)
    p.add_argument("--jetson-repo", type=Path, default=ROOT)
    p.add_argument("--team-repo", required=True, type=Path)
    p.add_argument("--bridge-python", default=sys.executable)
    p.add_argument("--perception-python", default=sys.executable)
    p.add_argument("--nt", choices=["direct", "bridge"], default="bridge")
    fault = p.add_mutually_exclusive_group()
    fault.add_argument("--kill-bridge", action="store_true")
    fault.add_argument("--stall-bridge", action="store_true", help="pause bridge forwarding for 600 ms")
    p.add_argument("--no-decision-log", action="store_true")
    p.add_argument("--compare", type=Path, help="previous trial folder with replay.html")
    p.add_argument("--evidence", choices=("fast", "diagnostic", "full"), default="full",
                   help="gzip decisions, retain raw decisions, or render inspector. Failures render automatically.")
    p.add_argument("--video", action="store_true", help="record inspector with Playwright after shutdown")
    p.add_argument("--fixture", choices=["standard", "single", "wall", "empty", *FUEL], default="standard")
    p.add_argument("--out", required=True, type=Path)
    a, scenario = p.parse_known_args()
    if sum((a.coverage, a.trajectory, a.density, a.sweeps, a.adaptive)) > 1:
        p.error("choose one collection policy")
    if (a.kill_bridge or a.stall_bridge) and a.nt != "bridge":
        p.error("bridge faults require --nt bridge")
    if a.nt == "direct":
        probe = subprocess.run(
            [a.perception_python, "-c", "import ntcore"], timeout=10, capture_output=True
        )
        if probe.returncode:
            p.error("direct mode needs pyntcore in --perception-python before starting Java")
    a.out.mkdir(parents=True, exist_ok=False)
    owner = os.environ.get("FRC_BENCH_OWNER")
    if owner:
        (a.out / ".benchmark-owner").write_text(owner)
        reserve = int(os.environ["FRC_BENCH_RESERVE"])
        log_limit = int(os.environ["FRC_BENCH_LOG"])
    team = a.team_repo.resolve()
    source_map = team / "src/main/deploy/pathplanner/navgrid.json"
    jetson = a.jetson_repo.resolve()
    local_map = jetson / "data/fields/navgrid_7447.json"
    if not local_map.is_file() or local_map.read_bytes() != source_map.read_bytes():
        p.error("missing or outdated team map, run scripts/sync_navgrid.py --team-repo " + str(team))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (jetson / "nt_bridge", jetson))))
    if (a.swerve or a.stable) and not a.coverage:
        p.error("--stable and --swerve require --coverage")
    if a.refine and not (a.swerve or a.stable):
        p.error("--refine requires --stable or --swerve")
    if a.motion:
        if a.fixture != "empty" or a.nt != "direct" or scenario not in ([], ["--blackout"]):
            p.error("use --fixture empty --nt direct with no scenario overrides for motion tests")
        a.no_decision_log = True
        seconds = 4.0
        if a.motion.startswith("traj:"):
            from sim.trajectory_fixtures import duration
            seconds = duration(a.motion[5:]) + 1.5
            env["FRC_SIM_FIXTURE_LOG"] = str(a.out.resolve() / "fixture.jsonl")
        scenario += ["--start","8","4","0","--no-intake","--sample-20ms","--settle",
                     "--physics-duration","--seconds",str(seconds)]
        a.trace_execution = True
    env["FRC_SIM_EXECUTION"] = a.execution
    if a.sync_reset and "--settle" not in scenario:
        p.error("--sync-reset needs --settle")
    env["FRC_SIM_ALIGN_RESET"] = str(int(a.sync_reset))
    env["FRC_SIM_TRACE"] = str(int(a.trace_execution))
    env["FRC_SIM_MOTION"] = a.motion or ""
    env["FRC_SIM_REFINE"] = str(int(a.refine))
    env["FRC_SIM_SWERVE"] = str(int(a.swerve))
    env["FRC_SIM_STABLE"] = str(int(a.stable or a.swerve))
    env["FRC_SIM_REAR"] = str(int(a.rear))
    env.pop("FRC_SIM_WAVES", None)
    trajectory = a.trajectory or a.coverage
    env["FRC_SIM_COVERAGE"] = "1" if a.coverage else "0"
    env["FRC_SIM_CONTINUITY"] = "1" if a.coverage or a.continuity or a.motion or a.trace_execution or a.execution=="rolling" else "0"
    env["FRC_SIM_TRAJECTORY"] = "1" if trajectory else "0"
    env["FRC_SIM_SWEEPS"] = "1" if a.sweeps or a.adaptive or trajectory else "0"
    env["FRC_SIM_ADAPTIVE"] = "1" if not (a.sweeps or a.density) else "0"
    env["FRC_SENSOR_TEST"] = a.sensor
    env["FRC_CAMERA_SEED"] = str(a.camera_seed)
    env["FRC_SIM_FIXTURE"] = a.fixture
    env["FRC_SIM_DECISIONS"] = "off" if a.no_decision_log else str(a.out.resolve() / "decisions")
    (a.out / "command.json").write_text(json.dumps(sys.argv))
    env["FRC_SIM_SESSION"] = uuid.uuid4().hex
    if a.fresh_perception and (a.motion or a.nt != "direct" or not a.sync_reset
                               or env.get("FRC_SIM_ACTOR_GO") != "1"):
        p.error("--fresh-perception requires direct sensor mode, --sync-reset and FRC_SIM_ACTOR_GO=1")
    settings = perception_settings(env, a.fresh_perception)
    # Older revisions write to their own default directory. Copy only the
    # new log whose monotonic interval overlaps this trial.
    default_logs = jetson / "logs/decisions"
    existing = set(default_logs.glob("decisions-*.jsonl"))
    env["PYTHONUNBUFFERED"] = "1"
    if a.limited_jit:
        env.setdefault("JAVA_TOOL_OPTIONS", "-XX:TieredStopAtLevel=1 -XX:+UseSerialGC")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
    (a.out / "runtime.json").write_text(json.dumps({"simulation": settings, "evidence": a.evidence, "limited_jit": "TieredStopAtLevel=1" in env.get("JAVA_TOOL_OPTIONS", "")}))
    with contextlib.ExitStack() as cleanup:
        def start(name, cmd, cwd=jetson):
            log = cleanup.enter_context((a.out / (name + ".log")).open("w"))
            child_env = env.copy()
            if name == "java" and a.fixture in FUEL:
                child_env.update(FRC_SIM_FIXTURE="custom", FRC_SIM_XY=";".join(
                    f"{x},{y}" for x, y in FUEL[a.fixture]))
            if name == "java" and a.fixture == "waves":
                from sim.fixtures import WAVES
                child_env["FRC_SIM_WAVES"] = ";".join(f"{t},{x},{y}" for t,x,y in WAVES)
            if name == "perception":
                child_env.pop("FRC_SIM_FIXTURE", None)
            proc = subprocess.Popen(cmd, cwd=cwd, env=child_env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            cleanup.callback(stop, proc)
            return proc
        lock = cleanup.enter_context((Path(tempfile.gettempdir()) / "7447-sim-5810.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic() + 8
        while True:
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", 5810)) != 0:
                    break
            if time.monotonic() >= deadline:
                raise RuntimeError("another NT server is listening on 5810")
            time.sleep(.1)
        robot = start("java", ["bash", "gradlew", "--console=plain", "-PheadlessSim",
                               "simulateJava"], team)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if robot.poll() is not None:
                raise RuntimeError("Java simulation exited during startup")
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", 5810)) == 0:
                    break
            time.sleep(.1)
        else:
            raise TimeoutError("local robot NT4 server")
        common = ["--profile", "frc_7447", "--server", "127.0.0.1"]
        children = [robot]
        if a.nt == "bridge":
            children.append(start("bridge", [a.bridge_python, "-m", "nt_bridge", "--sim-truth", *common]))
        if a.kill_bridge:
            scenario.append("--bridge-dropout")
        if a.stall_bridge:
            scenario.append("--bridge-stall")
        program = ([a.perception_python, str(ROOT/"scripts/sim/motion_fixture.py"), a.motion]
                   if a.motion else [a.perception_python, "run.py", "--sim-camera", "--nt", a.nt, *common])
        pending = a.fresh_perception
        if not pending:
            children.append(start("perception", program))
        trial = start("smoke", [a.bridge_python, str(ROOT / "scripts/sim/closed_loop_smoke.py"),
                                "--out", str(a.out.resolve() / "trial.json"), *scenario])
        samples = cleanup.enter_context((a.out / "resources.jsonl").open("w"))
        deadline = time.monotonic() + 240
        while trial.poll() is None:
            if owner:
                check_space(a.out, reserve, log_limit)
            if pending and (a.out / ("ready-" + env["FRC_SIM_SESSION"])).exists():
                children.append(start("perception", program))
                pending = False
            if a.stall_bridge and (a.out / "drop.request").exists():
                bridge = children[1]
                bridge.send_signal(signal.SIGSTOP)
                try:
                    time.sleep(.6)  # intentional fault duration, only the bridge process is stopped
                finally:
                    bridge.send_signal(signal.SIGCONT)
                a.stall_bridge = False
            if a.kill_bridge and (a.out / "drop.request").exists():
                (a.out / "drop.time").write_text(str(time.monotonic()))
                stop(children.pop(1))
                a.kill_bridge = False
            # Linux process accounting for the perception interpreter, including its threads.
            if not pending:
                proc = Path("/proc") / str(children[-1].pid)
                try:
                    stat = (proc / "stat").read_text().split()
                    rss = int((proc / "statm").read_text().split()[1])
                    samples.write(json.dumps(dict(t=time.monotonic(),worker=worker_usage(),
                        cpu_s=(int(stat[13])+int(stat[14])) / os.sysconf("SC_CLK_TCK"),
                        rss_bytes=rss * os.sysconf("SC_PAGE_SIZE"))) + "\n")
                except FileNotFoundError:
                    pass
            if any(child.poll() is not None for child in children):
                raise RuntimeError("simulation process exited during trial")
            if time.monotonic() > deadline:
                raise TimeoutError("trial")
            time.sleep(.1)
        if "Unhandled exception" in (a.out / "java.log").read_text(errors="replace"):
            raise RuntimeError("unhandled Java exception during simulation")
    report = a.out / "trial.json"
    if report.exists() and json.loads(report.read_text())["rows"]:
        if not a.no_decision_log and not (a.out / "decisions").exists():
            import shutil
            start_time = json.loads(report.read_text())["metrics"]["start_monotonic_s"]
            for log in set(default_logs.glob("decisions-*.jsonl")) - existing:
                with log.open() as stream:
                    next(stream, None)
                    if any(abs(json.loads(line)["t"] - start_time) < .1 for line in stream):
                        (a.out / "decisions").mkdir(exist_ok=True)
                        shutil.copy2(log, a.out / "decisions")
        if a.evidence != "full" and not (a.video or a.compare):
            from sim.acceptance import evaluate
            verdict = evaluate(a.out, trial.returncode)
            if verdict["classification"] == "qualified_smoke" and not trial.returncode:
                if a.evidence == "fast":
                    from sim.benchmark_storage import compress
                    for log in (a.out / "decisions").glob("*.jsonl"):
                        compress(log)
                return trial.returncode
        page = a.out / "replay.html"
        subprocess.run([a.perception_python, ROOT / "scripts/sim/replay.py", report, "--out", page,
                        *(["--compare", a.compare, "--physics-compare"] if a.compare else [])], check=True, timeout=90)
        if a.video:
            subprocess.run(["node", ROOT / "tools/inspector/physics_video.js", page, a.out/"replay.webm"], check=True, timeout=max(180, len(json.loads(report.read_text())["rows"])*2))
    return trial.returncode


if __name__ == "__main__":
    sys.exit(main())
