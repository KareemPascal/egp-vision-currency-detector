"""Evaluate the trained detector on the held-out test split.

    python scripts/fix_labels.py datasets/egycurrency   # once, see data/README.md
    python scripts/evaluate.py
"""
import argparse
import tempfile
from pathlib import Path

import yaml

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "best.pt")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "data.yaml")
    ap.add_argument("--dataset", type=Path, default=ROOT / "datasets" / "egycurrency",
                    help="folder containing train/ valid/ test/ (Roboflow YOLOv8 export)")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    args = ap.parse_args()

    # Ultralytics resolves relative `path:` against its own datasets dir, so
    # write a temporary copy of data.yaml with an absolute dataset path.
    cfg = yaml.safe_load(args.data.read_text())
    cfg["path"] = str(args.dataset.resolve())
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tmp:
        yaml.safe_dump(cfg, tmp)

    model = YOLO(str(args.weights))
    r = model.val(data=tmp.name, split=args.split, plots=True, verbose=False)
    print(f"{args.split}: mAP@50={r.box.map50:.3f}  mAP@50-95={r.box.map:.3f}  "
          f"P={r.box.mp:.3f}  R={r.box.mr:.3f}")
    for i, c in enumerate(r.box.ap_class_index):
        print(f"  {model.names[c]:14} AP@50={r.box.ap50[i]:.3f}")


if __name__ == "__main__":
    main()
