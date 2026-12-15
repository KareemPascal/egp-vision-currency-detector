# EGP Vision: Egyptian Banknote & Coin Detector (YOLOv8)

A YOLOv8n detector that finds and classifies Egyptian pound notes and coins in
photos. It handles several notes per image, overlapping notes, rotation,
lighting changes and noise. I built and labelled the dataset myself and
published it as public domain on Roboflow.

![Predictions on held-out test images](assets/demo/test_set_predictions.jpg)

*Held-out test images, confidence ≥ 0.5. The top row and the 45° rotation are
fully correct. Two failures are left in on purpose: in "Three notes" the
crowded pile is read as 50 pounds (the truth is 20 and 5), and ±25 pixel noise
drops the 10-pound note.*

## Results

| Split | mAP@50 | mAP@50-95 | Precision | Recall |
|-------|-------:|----------:|----------:|-------:|
| Validation (used for checkpoint selection) | 0.997 | 0.946 | 0.976 | 0.956 |
| **Test (held out)** | **0.983** | **0.904** | **0.971** | **0.956** |

The test row comes from `python scripts/evaluate.py` after the label fix
described below. On the raw export, test mAP@50 is **0.816**. The 0.17 gap
comes entirely from two mislabelled boxes, not from the model.

<details>
<summary>Per-class test AP@50</summary>

| Class | AP@50 | | Class | AP@50 |
|---|---:|---|---|---:|
| 0.50 pound m | 1.000 | | 20 pounds | 0.945 |
| 1 pound | 1.000 | | 50 pounds | 0.968 |
| 1 pound m | 1.000 | | 100 pounds | 0.960 |
| 5 pounds | 0.982 | | 200 pounds | 0.970 |
| 10 pound | 1.000 | | | |
| 10 pound new | 1.000 | | | |

`m` = coin (metal). The 25-piastre classes have too little data to score (see
[data/README.md](data/README.md)).
</details>

| Test-set PR curve | Test-set confusion matrix |
|---|---|
| ![PR curve](assets/test_eval/BoxPR_curve.png) | ![Confusion matrix](assets/test_eval/confusion_matrix_normalized.png) |

Training curves are in [assets/training/](assets/training/) (30 epochs, 640 px,
YOLOv8n pretrained on COCO).

## What I found and fixed when revisiting the project

1. **A validation score reported as the result.** The original write-up quoted
   validation mAP (≈ 0.99). Validation picks the best checkpoint, so it is
   optimistic. I added a proper evaluation on the untouched test split.
2. **Label noise in the dataset.** `20Egp` and `50Egp` duplicate `20 pounds`
   and `50 pounds` (they came in when two source datasets were merged). They
   have **0 training boxes and 1 test box each**, so each scores AP = 0 and
   pulls mean test mAP@50 down to 0.816. `scripts/fix_labels.py` merges them,
   which gives the 0.983 above.
3. **`iou=0` in inference.** The robustness demos ran NMS with an IoU
   threshold of 0, which deletes *every* box that overlaps another one. That
   breaks the overlapping-notes scenario it was testing. Inference now uses
   the default IoU 0.7 with confidence 0.5 (test mean F1 0.945 at that
   threshold).
4. **Rotation about the wrong centre.** `cv2.getRotationMatrix2D` takes
   `(x, y)`, but the code passed `(h//2, w//2)`, so non-square images rotated
   off-centre and partly out of frame. Fixed in `scripts/predict.py`.
5. **Absolute paths and overwritten outputs.** The notebook only ran on my
   laptop. It now uses relative paths, runs in Colab or locally, and the
   prediction logic lives in reusable scripts.

## Run it

```bash
pip install -r requirements.txt

# Inference with the included weights (6 MB)
python scripts/predict.py path/to/photo.jpg
python scripts/predict.py photo.jpg --rotate -45   # robustness: rotation
python scripts/predict.py photo.jpg --noise 25     # robustness: pixel noise

# Reproduce the test-set numbers (download the dataset first, see data/README.md)
python scripts/fix_labels.py datasets/egycurrency
python scripts/evaluate.py
```

`notebooks/egyptian_currency_yolov8.ipynb` covers the whole flow: dataset
setup, optional retraining, val/test evaluation and the seven robustness
scenarios.

## Repository layout

```
weights/best.pt          trained YOLOv8n weights
scripts/predict.py       CLI inference (+ rotation / noise transforms)
scripts/evaluate.py      test-split evaluation, per-class AP
scripts/fix_labels.py    merges the duplicate classes
data/                    data.yaml and dataset instructions
notebooks/               end-to-end notebook
assets/                  figures used in this README
```

## Limitations

- Trained on 2,063 images, mostly flat-lay photos on desks and beds. Real
  wallets, glare and partial occlusion are under-represented.
- Coins and the two 10-pound designs are easy. The most confusions are between
  20 / 50 / 100 notes in crowded piles, as in the failure case above.
- The 25-piastre note and coin have too little data to detect reliably.

## Licence

Code and weights © Kareem Zakaria, All Rights Reserved (see [LICENSE](LICENSE)).
The dataset is public domain on Roboflow.
