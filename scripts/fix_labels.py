"""Merge duplicate class labels in the EgyCurrency dataset (in place).

The Roboflow export contains two near-empty duplicate classes, introduced when
source datasets were merged:

    20Egp (id 11)  -> same banknote as "20 pounds" (id 9)
    50Egp (id 14)  -> same banknote as "50 pounds" (id 13)

They have 0 training instances and 1 test instance each, so no model can
learn them. Left as-is they score AP = 0 and drag test mAP@50 from 0.98 to
0.82. This script rewrites the YOLO label files so those boxes use the
canonical class ids.

Usage:  python scripts/fix_labels.py datasets/egycurrency
"""
import argparse
from pathlib import Path

REMAP = {11: 9, 14: 13}


def fix_split(labels_dir: Path) -> int:
    changed = 0
    for txt in labels_dir.glob("*.txt"):
        lines = txt.read_text().splitlines()
        out = []
        for line in lines:
            parts = line.split()
            if parts and int(parts[0]) in REMAP:
                parts[0] = str(REMAP[int(parts[0])])
                changed += 1
            out.append(" ".join(parts))
        txt.write_text("\n".join(out) + ("\n" if out else ""))
    return changed


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset_root", type=Path)
    args = ap.parse_args()
    for split in ("train", "valid", "test"):
        d = args.dataset_root / split / "labels"
        if d.is_dir():
            print(f"{split:5}: remapped {fix_split(d)} boxes")


if __name__ == "__main__":
    main()
