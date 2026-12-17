"""Export preceding three host seconds per contact from an existing inspector replay.

Pass trial.json as the second argument for authoritative sampled contact onsets.
Without it the join only retains a subset of samples and can miss brief contacts.
"""
import json
from pathlib import Path
import sys

if __package__:
    from .contact_metrics import trial_contacts
else:
    from contact_metrics import trial_contacts


def windows(snaps, rows=None):
    joined = []
    for s in snaps:
        if "physics" not in s:
            continue
        p, sim = s["physics"], s["sim"]
        ref, source = p.get("executed_reference"), p.get("issued_motion")
        entry = dict(t=p["t"], ticks=p["ticks"], truth=sim["rover"],
                     robots=[v for actor in sim["robots"] for v in actor],
                     sample_age_s=p["sample_age_s"], reason=p.get("reason"),
                     camera=[o for o in s["observations"] if o["class"] != "fuel"],
                     tracks=[t for t in s["tracks"] if t["kind"] == "robot"],
                     plan=s["navigation"].get("motion"), state=p["state"])
        if ref:
            entry.update(beat=ref[0], accepted_us=ref[2], request_us=ref[3],
                         field_request=[ref[9]*ref[12], ref[10]*ref[12], ref[11]],
                         veto=ref[13], measured_field=ref[14:17])
            if source and source[0] == ref[0]:
                entry.update(proposed=source[4:7], field_relative=bool(source[7]))
        joined.append(entry)
    out = []
    for incident in trial_contacts(rows if rows is not None else joined)["incident_list"]:
        end = incident["t_start"]
        out.append(dict(incident=incident, samples=[x for x in joined
                        if end-3 <= x["t"] <= end and x["t"]+x["sample_age_s"] <= end]))
    return out


if __name__ == "__main__":
    page = Path(sys.argv[1]).read_text(encoding="utf-8")
    data = page.split('<script id="embedded" type="application/json">', 1)[1]
    snaps = json.loads(data.split('</script>', 1)[0])["snapshots"]
    rows = json.loads(Path(sys.argv[2]).read_text())["rows"] if len(sys.argv) > 2 else None
    print(json.dumps(windows(snaps, rows), allow_nan=False))
