"""Acceptance gate for crossing trials that require a pickup and sampled actors.

Input is a JSON list from acceptance.py or docs/crossing_audit.json. The
archived smoke failures with exit 1 had completed traces and failed pickup
assertions. For new runs use acceptance.py, which also checks the error type,
actor presence and launcher status. No attribution from onset speed alone.
A sampled contact always fails this gate, even after independent review.
"""
import argparse
import json
import math
from pathlib import Path


def outcome(row):
    name = row["name"]
    passed = row.get("passed")
    incidents = row.get("incidents")
    if type(incidents) is not int or incidents < 0:
        incidents = None
    duration = row.get("union_s", row.get("contact_s"))
    clearance = row.get("min_clearance_m", row.get("clearance_m"))
    pickups = row.get("pickups")
    if isinstance(pickups, dict):
        pickups = pickups.get("final")
    collected = pickups > 0 if type(pickups) is int and pickups >= 0 else None
    status = row.get("classification")
    evidence = (incidents is not None and collected is not None
                and type(duration) in (int, float) and math.isfinite(duration) and duration >= 0
                and type(clearance) in (int, float) and math.isfinite(clearance)
                and (clearance < 0) == bool(incidents)
                and (duration == 0 or incidents > 0)
                and type(row.get("qualified")) is bool)
    if status is None:  # historical crossing audit
        evidence = (evidence and len(row.get("episodes", [])) == incidents
                    and type(row.get("raw_contacts")) is int
                    and row["raw_contacts"] >= incidents
                    and bool(row["raw_contacts"]) == bool(incidents))
    else:
        if passed is False:
            expected = "assertion"
        elif not row.get("qualified"):
            expected = "unqualified"
        else:
            expected = "contact_review" if incidents else "qualified_smoke"
        evidence = evidence and status == expected
    process = ((passed is True and row.get("exit") == 0)
               or (passed is False and row.get("exit") == 1
                   and status in (None, "assertion")))
    infrastructure = evidence and process
    timed = row.get("qualified") is True
    clear = incidents == 0 if evidence else None
    safe = infrastructure and timed and clear is True
    # Optional incident-level manual reviews require a citation for each verdict.
    reviews = row.get("incident_reviews", [])
    if reviews and len(reviews) != incidents:
        raise ValueError(f"{name}: incident review count mismatch")
    reviews = reviews or [{} for _ in range(incidents or 0)]
    decisions = [r["verdict"] if r.get("verdict") in ("avoidable", "unavoidable_external")
                 and str(r.get("evidence") or "").strip() else "unresolved" for r in reviews]
    return dict(name=name, infrastructure_success=infrastructure,
                timing_qualified=row.get("qualified"), functional_success=passed,
                collection_success=collected, collision_free=clear, incidents=incidents,
                responsibility=decisions, safety_accepted=safe,
                accepted=safe and passed is True and collected is True)


def summarize(rows):
    attempts = [outcome(row) for row in rows]
    valid = [a for a in attempts if a["infrastructure_success"]]
    verdicts = [v for a in attempts for v in a["responsibility"]]
    counts = dict(
        total_attempts=len(attempts), infrastructure_failures=len(attempts)-len(valid),
        timing_failures=sum(not a["timing_qualified"] for a in valid),
        valid_attempts=sum(a["timing_qualified"] for a in valid),
        functional_failures=sum(not a["functional_success"] for a in valid),
        smoke_passes=sum(a["functional_success"] is True for a in attempts),
        collection_successes=sum(a["collection_success"] is True for a in attempts),
        contact_trials=sum(bool(a["incidents"]) for a in attempts),
        smoke_passes_with_contact=sum(a["functional_success"] is True and bool(a["incidents"])
                                      for a in attempts),
        unknown_incident_counts=sum(a["incidents"] is None for a in attempts),
        collision_incidents=len(verdicts), verified_avoidable=verdicts.count("avoidable"),
        verified_unavoidable_external=verdicts.count("unavoidable_external"),
        unclassified=verdicts.count("unresolved"),
        safety_accepted=sum(a["safety_accepted"] for a in attempts),
        fully_accepted=sum(a["accepted"] for a in attempts))
    return dict(counts=counts, attempts=attempts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    report = summarize(json.loads(parser.parse_args().results.read_text()))
    print(json.dumps(report, indent=2, allow_nan=False))
    counts = report["counts"]
    raise SystemExit(int(not counts["total_attempts"]
                         or counts["fully_accepted"] != counts["total_attempts"]))
