"""Classify recorded attempts without granting a safety pass from pickup count."""
import argparse
import json
from pathlib import Path

if __package__:
    from .contact_metrics import trial_contacts
    from .collection_curve import curve
else:
    from contact_metrics import trial_contacts
    from collection_curve import curve


def evaluate(folder, exit_code):
    result = dict(name=folder.name, exit=exit_code, classification="infrastructure")
    path = folder / "trial.json"
    if not path.exists():
        return result
    trial = json.loads(path.read_text())
    m, rows = trial["metrics"], trial["rows"]
    if not rows:
        return result
    contact = trial_contacts(rows)
    result.update(qualified=m.get("clock_quality", {}).get("qualified"),
                  passed=m.get("passed"), error=m.get("error"),
                  initial_actor=rows[0].get("robots", [])[:2],
                  actor_release=m.get("actor_go"), fixture=m.get("fixture"),
                  seed=m.get("seed"), camera_seed=m.get("camera_seed"),
                  incidents=contact["incidents"],
                  contact_s=contact["contact_union_physics_s"],
                  clearance_m=contact["min_clearance_m"], pickups=curve(path))
    if exit_code and m.get("passed"):
        return result  # launcher may have caught a Java exception after smoke success
    if not m.get("passed"):
        if str(m.get("error")).startswith("AssertionError"):
            result["classification"] = "assertion"
    elif not result["qualified"] or result["contact_s"] is None:
        result["classification"] = "unqualified"
    elif m.get("actors") and any(len(r.get("robots") or []) != 4 * len(m["actors"]) for r in rows):
        result["classification"] = "incomplete_actors"
    elif contact["incidents"]:
        result["classification"] = "contact_review"
    else:
        result["classification"] = "qualified_smoke"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="lines of trial directory name and launcher exit code")
    args = parser.parse_args()
    results = []
    for line in args.manifest.read_text().splitlines():
        name, code = line.rsplit(maxsplit=1)
        results.append(evaluate(args.manifest.parent / name, int(code)))
    print(json.dumps(results, indent=2, allow_nan=False))
    raise SystemExit(int(not results or any(r["classification"] != "qualified_smoke" for r in results)))
