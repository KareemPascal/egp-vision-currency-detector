"""Detect and classify Egyptian banknotes in an image.

Examples:
    python scripts/predict.py photo.jpg
    python scripts/predict.py photo.jpg --rotate -45      # robustness: rotation
    python scripts/predict.py photo.jpg --noise 15        # robustness: pixel noise
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

# Inference settings (see README, "Choosing the thresholds"):
#  - NMS IoU 0.7 (library default). The original notebook used iou=0, which
#    suppresses ANY overlapping box and therefore deleted touching/intersecting
#    notes, the exact scenarios being tested.
#  - conf 0.5: F1 = 0.945 on the held-out test set, removes low-confidence
#    fragment boxes on overlapping notes.
DEFAULT_IOU = 0.7
DEFAULT_CONF = 0.5


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    # cv2 expects the centre as (x, y) = (w/2, h/2)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderValue=(255, 255, 255))


def add_noise(img: np.ndarray, intensity: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.integers(-intensity, intensity + 1, img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description="Egyptian banknote detector (YOLOv8n)")
    ap.add_argument("image", type=Path)
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "best.pt")
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF)
    ap.add_argument("--iou", type=float, default=DEFAULT_IOU)
    ap.add_argument("--rotate", type=float, default=0.0, help="degrees, applied before inference")
    ap.add_argument("--noise", type=int, default=0, help="uniform pixel-noise intensity")
    ap.add_argument("--out", type=Path, default=None, help="annotated output image path")
    args = ap.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")
    if args.rotate:
        img = rotate(img, args.rotate)
    if args.noise:
        img = add_noise(img, args.noise)

    model = YOLO(str(args.weights))
    result = model(img, conf=args.conf, iou=args.iou, verbose=False)[0]

    detections = sorted(
        ((model.names[int(c)], float(p)) for c, p in zip(result.boxes.cls, result.boxes.conf)),
        key=lambda d: -d[1],
    )
    print(f"{len(detections)} banknote(s) detected")
    for name, score in detections:
        print(f"  {name:14} {score:.2f}")

    out = args.out or args.image.with_name(args.image.stem + "_pred.jpg")
    cv2.imwrite(str(out), result.plot(line_width=3))
    print(f"Annotated image -> {out}")


if __name__ == "__main__":
    main()
