#!/usr/bin/env python3
"""Held-out recall on MONO recordings from sessions NOT used for training.

    python training/evaluate_heldout.py --weights models/best.pt \\
        --heldout recordings/heldout --training-dataset ../dataset_fuel_robot

Held-out layout (one folder per recording SESSION, e.g. one practice day)::

    recordings/heldout/<session>/images/*.png
    recordings/heldout/<session>/labels/*.txt   # fuel_robot schema (0 fuel, 1 robot)

Reports, per session and overall, game-piece (fuel) and robot RECALL at
IoU >= 0.5 (plus precision) with the runtime's class mapping: a legacy
``bumper_red``/``bumper_blue`` prediction counts as ``robot``.  Images are
fed exactly as the runtime feeds them (``image_format.to_model_input``).

Honesty rules, enforced:
* missing weights, ultralytics, or held-out data -> "NOT EVALUATED" and
  exit 2, never a number;
* a held-out session whose name also appears under the training dataset
  is refused (sessions must be disjoint);
* fewer than ``--min-instances`` labelled objects of a class -> that
  class's recall is reported as INSUFFICIENT DATA.
Synthetic images are not camera evidence: do not put them in --heldout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CLASSES = ("fuel", "robot")
ROBOT_ALIASES = {"robot", "bumper_red", "bumper_blue"}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

Box = Tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(truth: Sequence[Tuple[str, Box]], predicted: Sequence[Tuple[str, Box, float]],
          threshold: float = 0.5) -> Dict[str, Dict[str, int]]:
    """Greedy one-to-one matching per class.  Returns tp/fn/fp per class."""
    result = {c: {"tp": 0, "fn": 0, "fp": 0} for c in CLASSES}
    for cls in CLASSES:
        gts = [b for c, b in truth if c == cls]
        preds = sorted((p for p in predicted if p[0] == cls), key=lambda p: -p[2])
        used = set()
        for _c, box, _conf in preds:
            best, best_i = threshold, None
            for i, gt in enumerate(gts):
                if i in used:
                    continue
                score = iou(box, gt)
                if score >= best:
                    best, best_i = score, i
            if best_i is None:
                result[cls]["fp"] += 1
            else:
                used.add(best_i)
                result[cls]["tp"] += 1
        result[cls]["fn"] += len(gts) - len(used)
    return result


def read_labels(path: str, width: int, height: int) -> List[Tuple[str, Box]]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = CLASSES[int(parts[0])]
            cx, cy, w, h = (float(v) for v in parts[1:5])
            out.append((cls, ((cx - w / 2) * width, (cy - h / 2) * height,
                              (cx + w / 2) * width, (cy + h / 2) * height)))
    return out


def sessions_in(path: str) -> List[str]:
    return sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))


def training_sessions(dataset: str) -> set:
    found = set()
    for root, dirs, _files in os.walk(os.path.join(dataset, "images")):
        found.update(dirs)
    return found


def not_evaluated(reason: str) -> int:
    print(f"NOT EVALUATED: {reason}")
    print("No recall numbers were produced.  Nothing about camera accuracy is known yet.")
    return 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--heldout", required=True)
    parser.add_argument("--training-dataset", default="", help="to check sessions are disjoint")
    parser.add_argument("--channels", type=int, default=3, help="model input channels")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--min-instances", type=int, default=30)
    parser.add_argument("--json", default="", help="write the report here")
    args = parser.parse_args()

    if not os.path.isfile(args.weights):
        return not_evaluated(f"weights not found at {args.weights}")
    if not os.path.isdir(args.heldout) or not sessions_in(args.heldout):
        return not_evaluated(f"no held-out session folders under {args.heldout}")
    sessions = sessions_in(args.heldout)
    if args.training_dataset:
        overlap = set(sessions) & training_sessions(args.training_dataset)
        if overlap:
            return not_evaluated(f"sessions also present in the training data: {sorted(overlap)}")
    else:
        print("WARNING: --training-dataset not given; session disjointness NOT checked")
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        return not_evaluated(f"missing dependency: {exc}")
    from frc_perception.image_format import inspect_frame, to_model_input

    model = YOLO(args.weights)
    names = {int(k): str(v) for k, v in model.names.items()}
    report = {"weights": os.path.abspath(args.weights), "sessions": {}, "overall": {}}
    total = {c: {"tp": 0, "fn": 0, "fp": 0} for c in CLASSES}
    for session in sessions:
        image_dir = os.path.join(args.heldout, session, "images")
        counts = {c: {"tp": 0, "fn": 0, "fp": 0} for c in CLASSES}
        formats = set()
        for name in sorted(os.listdir(image_dir)) if os.path.isdir(image_dir) else []:
            if not name.lower().endswith(IMAGE_EXTENSIONS):
                continue
            image = cv2.imread(os.path.join(image_dir, name), cv2.IMREAD_UNCHANGED)
            if image is None:
                continue
            formats.add(inspect_frame(image).layout)
            h, w = image.shape[:2]
            truth = read_labels(os.path.join(args.heldout, session, "labels",
                                             os.path.splitext(name)[0] + ".txt"), w, h)
            result = model.predict(to_model_input(image, args.channels), conf=args.conf, verbose=False)[0]
            predicted = []
            for box in result.boxes:
                cls = names.get(int(box.cls.item()), "")
                cls = "robot" if cls in ROBOT_ALIASES else cls
                if cls in CLASSES:
                    predicted.append((cls, tuple(float(v) for v in box.xyxy[0].tolist()), float(box.conf.item())))
            for cls, m in match(truth, predicted).items():
                for key in m:
                    counts[cls][key] += m[key]
                    total[cls][key] += m[key]
        report["sessions"][session] = {"counts": counts, "image_layouts": sorted(formats)}
    for cls, m in total.items():
        n = m["tp"] + m["fn"]
        report["overall"][cls] = {
            "instances": n,
            "recall": (m["tp"] / n) if n >= args.min_instances else "INSUFFICIENT DATA",
            "precision": (m["tp"] / (m["tp"] + m["fp"])) if (m["tp"] + m["fp"]) else None,
        }
    print(json.dumps(report, indent=2))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    if any(not set(s["image_layouts"]) <= {"mono2d", "mono1ch", "mono_in_3ch"} for s in report["sessions"].values()):
        print("WARNING: some held-out images are not mono; this is not a mono-camera evaluation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
