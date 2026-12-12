"""Aggregate run_full_sim output folders without excluding failed trials."""
import argparse
import json
from pathlib import Path


def distribution(values):
    data = sorted(values)
    return {str(q): data[round((len(data)-1)*q/100)] for q in (50, 95, 99, 100)} if data else {}


def summarize(folder):
    report = folder / "trial.json"
    if not report.exists():
        return {"passed": False, "error": "no trial JSON, see process logs"}
    data = json.loads(report.read_text())
    metrics = data["metrics"]
    rows = data["rows"]
    metrics["modes"] = sorted({r["mode"] for r in rows if r["mode"]})
    log = (folder / "java.log").read_text(errors="replace")
    metrics["logged_overruns"] = log.count("Loop time of 0.02s overrun")
    if "Unhandled exception" in log:
        metrics.update(passed=False, error="Java thread exception")
    usage = folder / "resources.jsonl"
    if usage.exists():
        samples = [json.loads(line) for line in usage.read_text().splitlines()]
        metrics["perception_rss_mib"] = distribution(s["rss_bytes"]/2**20 for s in samples)
        metrics["perception_cpu_percent_one_core"] = distribution(
            100*(b["cpu_s"]-a["cpu_s"])/(b["t"]-a["t"])
            for a, b in zip(samples, samples[1:]) if b["t"] > a["t"])
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({str(p): summarize(p) for p in args.folders}, indent=2, allow_nan=False))
