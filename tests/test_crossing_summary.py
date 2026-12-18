import json
from pathlib import Path

import pytest

from scripts.sim.crossing_summary import outcome, summarize


def test_original_counts_are_preserved():
    path = Path(__file__).resolve().parents[1] / "docs/crossing_audit.json"
    rows = json.loads(path.read_text())
    before = json.dumps(rows)
    counts = summarize(rows)["counts"]
    assert json.dumps(rows) == before
    assert counts == dict(total_attempts=15, valid_attempts=15, infrastructure_failures=0,
                          timing_failures=0, functional_failures=6, smoke_passes=9,
                          collection_successes=9, contact_trials=10, smoke_passes_with_contact=4,
                          unknown_incident_counts=0, collision_incidents=13,
                          verified_avoidable=0, verified_unavoidable_external=0,
                          unclassified=13, safety_accepted=5, fully_accepted=5)


CLEAN = dict(name="fresh", passed=True, qualified=True, incidents=0, contact_s=0,
             clearance_m=.2, pickups={"final": 1}, classification="qualified_smoke", exit=0)


@pytest.mark.parametrize("change", [
    dict(exit=1), dict(classification="contact_review"), dict(contact_s=None), dict(clearance_m=None), dict(clearance_m=-.01),
    dict(clearance_m=float("nan")), dict(classification="incomplete_actors"),
    dict(incidents=None), dict(contact_s=.01), dict(pickups={}), dict(qualified=None),
])
def test_incomplete_evidence_fails_closed(change):
    result = outcome({**CLEAN, **change})
    assert not result["infrastructure_success"]
    assert not result["accepted"]


def test_separate_outcomes():
    rows = [CLEAN, dict(CLEAN, qualified=False, classification="unqualified"),
            dict(CLEAN, pickups={"final": 0}), dict(name="timeout", classification="infrastructure")]
    report = summarize(rows)
    assert [r["accepted"] for r in report["attempts"]] == [True, False, False, False]
    assert report["counts"]["timing_failures"] == report["counts"]["infrastructure_failures"] == 1
    assert report["counts"]["safety_accepted"] == 2


def test_no_contact_waiver_or_automatic_attribution():
    contact = dict(CLEAN, incidents=2, contact_s=.22, clearance_m=-.01,
                   classification="contact_review", incidents_planner=2)
    assert outcome(contact)["responsibility"] == ["unresolved"] * 2
    contact["incident_reviews"] = [dict(verdict="avoidable")]
    with pytest.raises(ValueError):
        outcome(contact)
    contact["incident_reviews"].append(dict(verdict="unavoidable_external", evidence="review.md#2"))
    assert outcome(contact)["responsibility"] == ["unresolved", "unavoidable_external"]
    assert not outcome(contact)["accepted"]
