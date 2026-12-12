"""Closed-loop smoke run against the team's robot code in WPILib simulation (simulation only).

Needs: the robot sim (`./gradlew simulateJava` on the team repo's jetson-sim branch), the NT
bridge with --sim-truth, and perception with --sim-camera, all on 127.0.0.1. Python 3.12 with
pyntcore. Resets the field, places our robot, enables teleop, holds the intake trigger and the
sim-only Jetson-drive button, and logs goals, Autopilot mode and fuel collected.

Usage: closed_loop_smoke.py STATION X,Y,HEADING SECONDS ACTORS_JSON OUT.json
Superseded by scripts/run_full_sim.py once that exists; kept as the minimal reproduction.
"""
import json, math, struct, sys, time
import ntcore
station = sys.argv[1] if len(sys.argv) > 1 else "Blue1"
start = [float(v) for v in (sys.argv[2].split(",") if len(sys.argv) > 2 else "6.0,1.5,0.0".split(","))]
hold_s = float(sys.argv[3]) if len(sys.argv) > 3 else 25.0
actors = sys.argv[4] if len(sys.argv) > 4 else '{"seed": 1, "actors": []}'
inst = ntcore.NetworkTableInstance.create(); inst.setServer("127.0.0.1", 5810); inst.startClient4("closed-loop")
h = inst.getTable("Sim").getSubTable("Harness")
P = {n: getattr(h, f"get{t}Topic")(n).publish() for n, t in
     [("Active","Boolean"),("Enabled","Boolean"),("Mode","String"),("Station","String"),("Axes","DoubleArray"),
      ("Buttons","Integer"),("ResetPose","DoubleArray"),("ResetSeq","Integer")]}
hold = inst.getBooleanTopic("/Sim/HoldJetsonDrive").publish()
acfg = inst.getStringTopic("/Sim/Actors/Config").publish(); aseq = inst.getIntegerTopic("/Sim/Actors/Seq").publish()
sub = lambda t, d: inst.getTopic(t)
true = inst.getRawTopic("/Sim/TruePose").subscribe("struct:Pose2d", b"")
goal = inst.getRawTopic("/Jetson/Goal").subscribe("struct:Pose2d", b"")
gvalid = inst.getBooleanTopic("/Jetson/GoalValid").subscribe(False)
greason = inst.getStringTopic("/Jetson/GoalReason").subscribe("")
hb = inst.getIntegerTopic("/Jetson/Heartbeat").subscribe(-1)
mode = inst.getStringTopic("/SmartDashboard/Autopilot/Mode").subscribe("?")
jstate = inst.getStringTopic("/SmartDashboard/JetsonDrive/State").subscribe("?")
collected = inst.getDoubleTopic("/Sim/FuelCollected").subscribe(-1)
collected_i = inst.getIntegerTopic("/Sim/FuelCollected").subscribe(-1)
def p(raw): return struct.unpack("<ddd", raw) if len(raw) == 24 else None
time.sleep(1.5)
acfg.set(actors); aseq.set(int(time.time()))
inst.getIntegerTopic("/Sim/ResetFieldSeq").publish().set(int(time.time()))
P["Active"].set(True); P["Mode"].set("teleop"); P["Station"].set(station); P["Axes"].set([0]*6); P["Buttons"].set(0)
P["ResetPose"].set(start); P["ResetSeq"].set(int(time.time())); time.sleep(0.8); P["Enabled"].set(True); time.sleep(1.0)
def fc():
    v = collected.get();  return v if v >= 0 else collected_i.get()
print(f"start true={tuple(round(v,2) for v in p(true.get()) or ())} collected={fc()} hb={hb.get()}", flush=True)
# Driver: hold the left trigger (team binding: intake roller on) and the Jetson-drive button.
P["Axes"].set([0, 0, 1.0, 0, 0, 0]); hold.set(True)
t0 = time.time(); first = None; c0 = fc(); log = []
while time.time() - t0 < hold_s:
    t = time.time() - t0; c = fc(); g = p(goal.get()); tp = p(true.get())
    if first is None and c > c0: first = t
    row = dict(t=round(t,2), true=[round(v,2) for v in tp] if tp else None, goal=[round(v,2) for v in g] if g else None,
               valid=gvalid.get(), reason=greason.get(), hb=hb.get(), mode=mode.get(), jd=jstate.get(), collected=c)
    log.append(row)
    if int(t*2) != int((t-0.25)*2): print(json.dumps(row), flush=True)
    time.sleep(0.25)
hold.set(False); P["Axes"].set([0]*6); time.sleep(0.5); P["Enabled"].set(False)
print(f"RESULT collected {fc()-c0} in {hold_s:.0f}s; first fuel after {first}s", flush=True)
json.dump(log, open(sys.argv[5] if len(sys.argv) > 5 else "/dev/null", "w"))
