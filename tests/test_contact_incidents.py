"""Contact incidents: debounced, classified contact episodes (evaluation only)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))
from contact_metrics import contact_incidents, trial_contacts  # noqa: E402

# Our half-length along x is 0.43 and the other robot's is 0.43, so centres
# 0.86 m apart along x touch exactly.
TOUCH = 0.86
DT = 0.02


def _rows(n, ours, theirs):
    """ours(t) -> (x, y, h); theirs(t) -> list of (x, y, h)."""
    rows = []
    for k in range(n):
        t = k * DT
        flat = []
        for rx, ry, rh in theirs(t):
            flat += [rx, ry, rh, 0.0]
        rows.append({"t": t, "truth": list(ours(t)), "robots": flat})
    return rows


def test_flickering_sustained_contact_is_one_pinning_incident():
    # Both robots stationary, touching; clearance flickers +-1 mm for 2 s.
    def theirs(t):
        k = round(t / DT)
        return [(TOUCH + (0.001 if k % 2 else -0.001), 0.0, 0.0)]
    rows = _rows(100, lambda t: (0.0, 0.0, 0.0), theirs)
    old = trial_contacts(rows)
    assert old["contacts"] > 10  # the raw episode count the old metric reports
    inc = contact_incidents(rows)
    assert len(inc) == 1
    assert inc[0]["class"] == "sustained_pinning"
    assert inc[0]["initiator"] == "unclear"
    assert inc[0]["duration_s"] >= 1.9


def test_driving_into_parked_robot_is_planner_induced():
    # We drive at 1 m/s into a parked robot and keep pushing for 0.3 s.
    start = TOUCH - 0.5  # we start 0.5 m short of touching... from the left

    def ours(t):
        return (min(-0.5 + 1.0 * t, 0.02), 0.0, 0.0)
    rows = _rows(50, ours, lambda t: [(TOUCH, 0.0, 0.0)])
    inc = contact_incidents(rows)
    assert len(inc) == 1, inc
    i = inc[0]
    assert i["initiator"] == "us"
    assert i["class"] == "planner_induced"
    assert 0.8 <= i["our_speed_mps"] <= 1.2
    assert i["their_speed_mps"] < 0.1
    assert i["min_clearance_m"] < 0
    assert start  # keeps the setup explicit


def test_robot_brushing_our_stopped_rover_is_incidental_and_theirs():
    # The other robot drives past and clips our stopped rover for ~0.1 s.
    def theirs(t):
        # approaches along x at 1 m/s, touches briefly, retreats.
        if t < 0.5:
            return [(TOUCH + 0.5 - 1.0 * t, 0.0, 0.0)]
        if t < 0.6:
            return [(TOUCH - 0.01, 0.0, 0.0)]
        return [(TOUCH + 0.3, 0.0, 0.0)]
    rows = _rows(60, lambda t: (0.0, 0.0, 0.0), theirs)
    inc = contact_incidents(rows)
    assert len(inc) == 1
    assert inc[0]["initiator"] == "them"
    assert inc[0]["class"] == "incidental"


def test_two_separated_contacts_are_two_incidents():
    def theirs(t):
        touching = (0.2 <= t < 0.4) or (1.6 <= t < 1.8)
        return [(TOUCH - 0.01 if touching else TOUCH + 0.4, 0.0, 0.0)]
    rows = _rows(120, lambda t: (0.0, 0.0, 0.0), theirs)
    assert len(contact_incidents(rows)) == 2


def test_trial_contacts_keeps_old_fields_and_adds_incident_counts():
    def theirs(t):
        k = round(t / DT)
        return [(TOUCH + (0.001 if k % 2 else -0.001), 0.0, 0.0)]
    c = trial_contacts(_rows(100, lambda t: (0.0, 0.0, 0.0), theirs))
    for key in ("min_clearance_m", "contacts", "contact_s", "initiated_by_us"):
        assert key in c
    assert c["incidents"] == 1
    assert c["incidents_pinning"] == 1
    assert c["incidents_planner"] == 0
    assert c["incidents_incidental"] == 0
