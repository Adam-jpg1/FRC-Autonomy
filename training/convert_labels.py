#!/usr/bin/env python3
"""NONDESTRUCTIVE conversion of a legacy3 dataset to the fuel_robot schema.

    python training/convert_labels.py --src ../dataset --dst ../dataset_fuel_robot
    python training/convert_labels.py --src ../dataset --dst ../dataset_mono --grayscale

legacy3:    0 fuel, 1 bumper_blue, 2 bumper_red
fuel_robot: 0 fuel, 1 robot            (bumper_blue and bumper_red -> robot)

The source is only READ.  The destination must not exist (or be empty) and
must not be inside the source.  Images are copied (``--grayscale`` writes
them as single-channel-content images replicated to 3 channels, matching
what the runtime feeds a 3-channel model from a mono camera).  A
``conversion_manifest.json`` records the source, mapping, per-split counts
and every file that could not be converted.  Sessions: if images live under
``images/<split>/<session>/...`` the session folders are preserved, which
``training/evaluate_heldout.py`` uses to keep evaluation sessions disjoint
from training sessions.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Dict, List, Tuple

LEGACY3 = ("fuel", "bumper_blue", "bumper_red")
FUEL_ROBOT = ("fuel", "robot")
MAPPING = {0: 0, 1: 1, 2: 1}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def convert_label_text(text: str) -> Tuple[str, List[str]]:
    """Map one YOLO label file's text.  Returns (new_text, problems)."""
    out, problems = [], []
    for number, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            cls = int(parts[0])
            coords = [float(v) for v in parts[1:5]]
        except ValueError:
            problems.append(f"line {number}: unparseable {line!r}")
            continue
        if cls not in MAPPING or len(coords) != 4:
            problems.append(f"line {number}: class {cls} not in legacy3 or malformed")
            continue
        out.append(" ".join([str(MAPPING[cls])] + parts[1:]))
    return ("\n".join(out) + ("\n" if out else "")), problems


def convert(src: str, dst: str, grayscale: bool = False) -> Dict:
    src, dst = os.path.abspath(src), os.path.abspath(dst)
    if not os.path.isdir(os.path.join(src, "labels")) or not os.path.isdir(os.path.join(src, "images")):
        raise SystemExit(f"{src} does not look like a YOLO dataset (needs images/ and labels/)")
    if dst == src or dst.startswith(src + os.sep):
        raise SystemExit("destination must not be the source or inside it")
    if os.path.exists(dst) and os.listdir(dst):
        raise SystemExit(f"{dst} exists and is not empty; refusing to overwrite")
    cv2 = None
    if grayscale:
        import cv2  # noqa: F811
    manifest = {"source": src, "destination": dst, "from": LEGACY3, "to": FUEL_ROBOT,
                "mapping": {LEGACY3[k]: FUEL_ROBOT[v] for k, v in MAPPING.items()},
                "grayscale": grayscale, "counts": {}, "problems": []}
    for root, _dirs, files in os.walk(os.path.join(src, "images")):
        rel = os.path.relpath(root, os.path.join(src, "images"))
        split = rel.split(os.sep)[0]
        if split == "." and not any(f.lower().endswith(IMAGE_EXTENSIONS) for f in files):
            continue
        counts = manifest["counts"].setdefault(split, {"images": 0, "fuel": 0, "robot": 0})
        for name in sorted(files):
            if not name.lower().endswith(IMAGE_EXTENSIONS):
                continue
            image_src = os.path.join(root, name)
            label_src = os.path.join(src, "labels", rel, os.path.splitext(name)[0] + ".txt")
            image_dst = os.path.join(dst, "images", rel, name)
            label_dst = os.path.join(dst, "labels", rel, os.path.splitext(name)[0] + ".txt")
            os.makedirs(os.path.dirname(image_dst), exist_ok=True)
            os.makedirs(os.path.dirname(label_dst), exist_ok=True)
            if grayscale:
                image = cv2.imread(image_src, cv2.IMREAD_GRAYSCALE)
                if image is None:
                    manifest["problems"].append(f"{image_src}: unreadable image")
                    continue
                cv2.imwrite(image_dst, cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
            else:
                shutil.copy2(image_src, image_dst)
            text = ""
            if os.path.exists(label_src):
                with open(label_src, "r", encoding="utf-8") as handle:
                    text, problems = convert_label_text(handle.read())
                manifest["problems"].extend(f"{label_src}: {p}" for p in problems)
            with open(label_dst, "w", encoding="utf-8") as handle:
                handle.write(text)
            counts["images"] += 1
            for line in text.splitlines():
                counts[FUEL_ROBOT[int(line.split()[0])]] += 1
    with open(os.path.join(dst, "conversion_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--grayscale", action="store_true")
    args = parser.parse_args()
    manifest = convert(args.src, args.dst, args.grayscale)
    for split, counts in sorted(manifest["counts"].items()):
        print(f"  {split:<16} {counts}")
    print(f"  problems: {len(manifest['problems'])} (see conversion_manifest.json)")
    return 1 if manifest["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
