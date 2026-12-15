"""Static synchronized charts from execution_report trial inputs, no simulation."""

import argparse
import math
from pathlib import Path
from execution_report import read


def series(trial):
    rows = trial["rows"]
    issued = {a[0]: a for r in rows for a in r.get("stages", []) if len(a) >= 10}
    traces = [[] for _ in range(8)]
    for r in rows:
        t = (r["ticks"] - rows[0]["ticks"]) * 0.004
        if r.get("truth"):
            traces[1].append((t, math.degrees(r["truth"][2])))
        for a in r.get("references", []):
            traces[0].append((t, math.degrees(a[8])))
            traces[2].append((t, a[11]))
            traces[3].append((t, a[16]))
            traces[4].append((t, math.hypot(a[9], a[10]) * a[12]))
            traces[5].append((t, math.hypot(a[14], a[15])))
            if a[0] in issued:
                traces[6].append((t, math.hypot(*issued[a[0]][4:6])))
            traces[7].append((t, a[4]))
    return traces


def plot(left, right):
    for field in (
        "fixture",
        "start",
        "actors",
        "seed",
        "station",
        "seconds",
        "sensor",
        "camera_seed",
        "stimulus",
        "sync_reset",
    ):
        if left["metrics"].get(field) != right["metrics"].get(field):
            raise ValueError("Unmatched " + field)
    groups = series(left), series(right)
    duration = left["metrics"]["seconds"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="790" viewBox="0 0 1040 790">',
        '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#243549" font-size="14">',
    ]
    colors = [
        "#2368c8",
        "#00816e",
        "#2368c8",
        "#00816e",
        "#2368c8",
        "#00816e",
        "#d47508",
        "#6437aa",
    ]
    for i, label in enumerate(("Endpoint", "Persistent short alignment")):
        svg.append(f'<text x="{60 + 510 * i}" y="30" font-size="20">{label}</text>')
    for j, (label, keys) in enumerate(
        (
            ("Heading (°)", [0, 1]),
            ("Angular speed (rad/s)", [2, 3]),
            ("Translation (m/s)", [4, 5, 6]),
            ("Child starts", [7]),
        )
    ):
        top = 73 + j * 164
        vals = [v for traces in groups for key in keys for _, v in traces[key]]
        lo, hi = min([0] + vals), max([1] + vals)
        for i, traces in enumerate(groups):
            x = 60 + i * 510
            svg.append(f'<text x="{x}" y="{top - 10}">{label}</text>')
            for k in range(5):
                u = x + 110 * k
                svg.append(
                    f'<path d="M{u} {top}v108" stroke="#e3e7ec"/><text x="{u}" y="{top + 126}" text-anchor="middle">{duration * k / 4:g}</text>'
                )
            for v, k in ((lo, 108), (hi, 0)):
                svg.append(
                    f'<path d="M{x} {top + k}h440" stroke="#cdd6e3"/><text x="{x - 5}" y="{top + k + 4}" text-anchor="end">{v:.1f}</text>'
                )
            for key in keys:
                parts = []
                prev = -1.0
                for t, v in traces[key]:
                    parts.append(
                        f"{'M' if t - prev > 0.1 else 'L'}{x + 440 * t / duration:.2f},{top + 108 * (hi - v) / (hi - lo):.2f}"
                    )
                    prev = t
                path = " ".join(parts)
                svg.append(
                    f'<path d="{path}" fill="none" stroke="{colors[key]}" stroke-width="1.8"/>'
                )
    svg.extend(
        [
            '<text x="60" y="739">Sample time in physics seconds · requests grouped by desktop receipt · gaps above 100 ms left open</text>',
            '<text x="60" y="765" fill="#2368c8">Java reference / limited request</text><text x="320" y="765" fill="#00816e">Measured velocity / true heading</text>',
            '<text x="600" y="765" fill="#d47508">Python speed if recorded</text></g></svg>',
        ]
    )
    return "".join(svg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair", nargs=2, type=Path)
    print(plot(*map(read, p.parse_args().pair)))
