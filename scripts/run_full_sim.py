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
    p = argparse.ArgumentParser()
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
    p.add_argument("--video", action="store_true", help="record inspector with Playwright after shutdown")
    p.add_argument("--fixture", choices=["standard", "single", "wall", "empty"], default="standard")
    p.add_argument("--out", required=True, type=Path)
    a, scenario = p.parse_known_args()
    if (a.kill_bridge or a.stall_bridge) and a.nt != "bridge":
        p.error("bridge faults require --nt bridge")
    a.out.mkdir(parents=True, exist_ok=False)
    team = a.team_repo.resolve()
    source_map = team / "src/main/deploy/pathplanner/navgrid.json"
    jetson = a.jetson_repo.resolve()
    local_map = jetson / "data/fields/navgrid_7447.json"
    if not local_map.is_file() or local_map.read_bytes() != source_map.read_bytes():
        p.error("missing or outdated team map, run scripts/sync_navgrid.py --team-repo " + str(team))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (jetson / "nt_bridge", jetson))))
    env["FRC_SIM_FIXTURE"] = a.fixture
    env["FRC_SIM_DECISIONS"] = "off" if a.no_decision_log else str(a.out.resolve() / "decisions")
    (a.out / "command.json").write_text(json.dumps(sys.argv))
    env["FRC_SIM_SESSION"] = uuid.uuid4().hex
    # Older revisions write to their own default directory. Copy only the
    # new log whose monotonic interval overlaps this trial.
    default_logs = jetson / "logs/decisions"
    existing = set(default_logs.glob("decisions-*.jsonl"))
    env["PYTHONUNBUFFERED"] = "1"
    with contextlib.ExitStack() as cleanup:
        def start(name, cmd, cwd=jetson):
            log = cleanup.enter_context((a.out / (name + ".log")).open("w"))
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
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
        children.append(start("perception", [a.perception_python, "run.py", "--sim-camera",
                                              "--nt", a.nt, *common]))
        trial = start("smoke", [a.bridge_python, str(ROOT / "scripts/sim/closed_loop_smoke.py"),
                                "--out", str(a.out.resolve() / "trial.json"), *scenario])
        samples = cleanup.enter_context((a.out / "resources.jsonl").open("w"))
        deadline = time.monotonic() + 240
        while trial.poll() is None:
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
            proc = Path("/proc") / str(children[-1].pid)
            try:
                stat = (proc / "stat").read_text().split()
                rss = int((proc / "statm").read_text().split()[1])
                samples.write(json.dumps(dict(t=time.monotonic(),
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
        page = a.out / "replay.html"
        subprocess.run([a.perception_python, ROOT / "scripts/sim/replay.py", report, "--out", page,
                        *(["--compare", a.compare] if a.compare else [])], check=True, timeout=90)
        if a.video:
            subprocess.run(["node", ROOT / "tools/inspector/record.js", page], check=True, timeout=120)
    return trial.returncode


if __name__ == "__main__":
    sys.exit(main())
