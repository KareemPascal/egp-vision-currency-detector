# Dataset

**EgyCurrency-Detectron v1**, published on Roboflow Universe under a Public
Domain licence:
<https://universe.roboflow.com/kareem-m9rba/egycurrency-detectron-2n3kq>

2,729 images (train 2,063 / valid 390 / test 276), YOLO-format boxes. The
images are not committed here (1.6 GB).

## Setup

1. On the Roboflow page choose **Download dataset → YOLOv8** and unzip into
   `datasets/egycurrency/`, so you have `datasets/egycurrency/{train,valid,test}/`.
2. Merge the duplicate classes (one-off, in place):

   ```bash
   python scripts/fix_labels.py datasets/egycurrency
   ```

## Classes

`data.yaml` keeps all 15 class ids so the label files and the published
weights stay compatible. After `fix_labels.py`, two of them are never used:

| id | class | note |
|----|-------|------|
| 11 | `20Egp` | duplicate of `20 pounds` (id 9) from a merged source dataset |
| 14 | `50Egp` | duplicate of `50 pounds` (id 13) |

The 25-piastre classes (`0.25 pound`, `0.25 pound m`) have only 8 training
boxes between them and none in test, so the model can't be expected to
recognise them.
