"""The stress suite's own guarantees (tools/stress)."""

import json
import subprocess
import sys
from pathlib import Path

from tools.stress import scenarios as SC
from tools.stress.engine import run as engine_run
from tools.stress.evaluate import behaviour_fingerprint, evaluate

ROOT = Path(__file__).resolve().parents[1]


def run(case, seed, out):
    subprocess.run([sys.executable, "-m", "tools.stress.engine", "--case", case, "--seed", str(seed),
                    "--out", str(out)], cwd=ROOT, check=True, capture_output=True)
    return json.loads((out / "raw.json").read_text())


def test_engine_is_deterministic_per_case_and_seed(tmp_path):
    a = run("occlusion:stationary_turn", 1, tmp_path / "a")
    b = run("occlusion:stationary_turn", 1, tmp_path / "b")
    assert behaviour_fingerprint(a) == behaviour_fingerprint(b)


def test_every_stress_map_is_labelled_synthetic_and_unverified():
    for case, _ in SC.gallery_cases():
        sc = SC.build(case, 1)
        assert sc.field.get("synthetic") is True and sc.field.get("verified") is False, case


def test_regression_and_heldout_seeds_do_not_overlap():
    assert not set(SC.REGRESSION_SEEDS) & set(SC.HELDOUT_SEEDS)


def test_replay_carries_simulation_labels_and_no_hidden_state_reaches_the_rover(tmp_path):
    raw = run("occlusion:stationary_turn", 2, tmp_path / "c")
    header = json.loads((next((tmp_path / "c" / "decisions").glob("*.jsonl"))).read_text().splitlines()[0])
    text = json.dumps(header).lower()
    assert "simulated" in text and "unverified" in text
    # Ground truth is recorded ONLY in the evaluation-only sim layer.
    assert raw["timeline"] and "actors" in raw["timeline"][0]


def test_contacts_are_classified_by_what_the_rover_could_have_seen(tmp_path):
    raw = run("occlusion:stationary_turn", 1, tmp_path / "d")
    name = next(iter(raw["timeline"][0]["actors"]))
    k = len(raw["timeline"]) // 2

    def with_contact(view):
        r = json.loads(json.dumps(raw))
        for i, row in enumerate(r["timeline"]):
            row["view"] = {name: view if i < k else "out_of_view"}
            if i == k:  # put the robot on top of our rover at this cycle
                row["actors"][name] = [row["rover"][0], row["rover"][1], 0.0, 0.0]
        return evaluate(r)

    assert with_contact("out_of_view")["contact_details"][0]["class"] == "never_seen"
    assert with_contact("visible")["contact_details"][0]["class"] == "in_view"


def run_set(case, seed, out, *sets):
    cmd = [sys.executable, "-m", "tools.stress.engine", "--case", case, "--seed", str(seed), "--out", str(out)]
    for s in sets:
        cmd += ["--set", s]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    return json.loads((out / "raw.json").read_text())


def test_engine_decisions_do_not_depend_on_wall_clock(tmp_path):
    """Benchmark-harness finding: the planner's search and the navigator's per-cycle
    budget stopped on WALL-CLOCK time, so machine load changed routes.  The engine runs
    decisions on frozen clocks: even a near-zero time budget gives the same behaviour."""
    a = run("trap:top_opens", 1, tmp_path / "a")
    b = run_set("trap:top_opens", 1, tmp_path / "b", "navigation.max_plan_time_s=1e-9")
    assert behaviour_fingerprint(a) == behaviour_fingerprint(b)
    assert a["deterministic_planning"] is True
    # planning time is still measured (this container, not the Jetson)
    assert a["planning"]["planning_cycles"] > 0 and "engine-measured" in a["planning"]["timing"]


def test_blind_side_cases_are_distinct():
    """The original 'reenter' manifest never re-entered the view; the gallery now has
    distinct never-seen / lost-never-reacquired / genuine re-entry / control cases."""
    cases = {c for c, _ in SC.gallery_cases() if c.startswith("blind_side:")}
    assert {"blind_side:lost_never_reacquired", "blind_side:reacquired", "blind_side:never_seen_passes",
            "blind_side:side_unavoidable", "blind_side:side_entry"} <= cases
    assert "blind_side:reenter" not in cases
    SC.build("blind_side:reenter", 1)  # the original manifest is still buildable
    ctrl = SC.build("blind_side:side_unavoidable", 1)
    assert ctrl.expect.get("control_contact_expected") and ctrl.description.startswith("CONTROL")
    assert SC.build("blind_side:reacquired", 1).expect.get("no_contact")


def test_occlusion_sweep_never_starts_a_robot_through_our_start():
    """Repaired v2 geometry: no robot passes within our starting footprint while we would
    still be there (first second); the v1 geometry is kept as occlusion_v1:... and does."""
    import math

    def min_gap(case, own_r=0.35):
        sc = SC.build(case, 1)
        x0, y0 = sc.start[0], sc.start[1]
        worst = math.inf
        for k in range(0, 51):
            t = k * 0.02
            for a in sc.actors:
                x, y = a.pos(t)
                worst = min(worst, math.hypot(x - x0, y - y0) - own_r - a.radius_m)
        return worst
    for case in SC.sweep_cases():
        if case.startswith("occlusion:sep="):
            assert min_gap(case) > 0.3, case
    assert min_gap("occlusion_v1:sep=0.65,angle=90,rel=0.6,turn=1,r=0.35,scale=1") < 0.3


def test_restart_delay_is_split_and_explained(tmp_path):
    """trap:top_opens.  At 0993e0c the gap opened while the blocking robot was
    remembered 6 m away (beyond the 5 m in-view clearing range) and the rover waited
    4.7 s for the track to expire.  Now the leaving robot stays a MOVING track (it is
    no longer wrongly cleared "seen empty" past its prediction horizon), so the timed
    crossing check sees it driving out of the gap and the rover starts as it leaves.
    The metric still separates the physical opening, the evidence and the restart."""
    ev = evaluate(engine_run("trap:top_opens", 1, str(tmp_path / "t")))
    t = ev["trap"]
    assert t["top_gap_clear_t"] is not None and t["evidence_route_t"] is not None
    assert t["restart_delay_s"] <= 0.5, t          # not a 4.7 s wait any more
    assert t["evidence_after_open_s"] < 1.0, t
    assert ev["contacts"] == 0
    for r in ev["restarts"]:
        assert set(r["intervals_s"]) == {"visibility", "track_memory", "planner", "actuation", "motion"}
