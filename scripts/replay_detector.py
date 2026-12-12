"""Run recorded object-camera frames through the production YOLO scheduler offline."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frc_perception.config import load_config
from frc_perception.detector import YoloDetector
from frc_perception.inference_scheduler import InferenceScheduler
from frc_perception.types import Frame


class RecordedSource:
    name = "cam0"

    def read_latest(self):
        return self.frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="directory of PNG or JPEG images")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    files = sorted(p for p in args.frames.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not files or not args.weights.is_file():
        parser.error("need recorded frames and trained weights")
    import cv2
    cfg = load_config("frc_7447")
    cfg.detector.model_path = str(args.weights.resolve())
    cfg.detector.device = args.device
    cfg.detector.require_cuda = args.device.startswith("cuda")
    model = YoloDetector(cfg.detector)
    if not model.load():
        raise RuntimeError(model.load_error)
    source = RecordedSource()
    scheduler = InferenceScheduler(SimpleNamespace(names=[source.name], sources=[source]), model, cfg)
    accepted = 0
    with args.out.open("x") as output:
        for index, path in enumerate(files, 1):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"unreadable frame {path}")
            source.frame = Frame(source.name, index, time.monotonic(), image)
            results = scheduler.run_cycle()
            accepted += bool(results)
            boxes = [dict(label=d.class_name, confidence=d.confidence, xyxy=d.bbox)
                     for result in results for d in result.detections]
            output.write(json.dumps(dict(frame=path.name, accepted=bool(results), boxes=boxes,
                                         scheduler_ms=1000*(time.monotonic()-source.frame.timestamp))) + "\n")
    if not accepted:
        raise RuntimeError("scheduler accepted no inference results")


if __name__ == "__main__":
    main()
