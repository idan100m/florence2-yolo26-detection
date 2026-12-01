# Florence-2 Auto-Labeling + YOLO26n Object Detection

Final project for Intro to Computer Vision (Afeka College).
By Idan Meir and Shachar Shoshani.

The idea: train a small detector without labeling anything by hand. Florence-2-large (big, slow) labels Flickr30k images automatically, and those labels are used to train YOLO26n (small, fast), which is then exported to ONNX for edge devices.

Classes: `0 = person`, `1 = vehicle` (car, truck, bus, van, motorcycle, bicycle, scooter...)

## Pipeline

1. **Data**: Flickr30k images (loaded from a parquet mirror, since the original loading script no longer works with recent `datasets` versions)
2. **Auto-labeling**: Florence-2 `<OD>` task on each image; labels are mapped to person/vehicle by keyword, and boxes that are too small or too large are filtered out
3. **Dataset**: written in YOLO format with a train/val split (5,154 images kept)
4. **Training**: two YOLO26n runs, 100 epochs, 640px, one without augmentation (baseline) and one with augmentation (HSV, translate, scale, flip, mosaic, erasing)
5. **Export**: best model exported to ONNX
6. **Inference**: helpers for a single image and for a whole folder (saves a CSV of detections)

Sample auto-generated labels:

![labels](assets/label_samples.png)

## Results

Validation set: 3,283 images, 12,767 boxes.

| Model | mAP50 | mAP50-95 | Person mAP50 | Vehicle mAP50 |
|---|---|---|---|---|
| Baseline (no aug) | 0.474 | 0.321 | 0.694 | 0.255 |
| **Augmented** | **0.592** | **0.438** | **0.804** | **0.379** |

Augmentation improved mAP50 by about 12 points.

The table shows the run saved in this notebook. An earlier run of the same pipeline reached mAP50 0.472 → 0.596 (vehicle 0.249 → 0.387), so results vary slightly between runs.

![training curves](assets/training_curves.png)

**Limitations:** vehicles are much weaker than people. Flickr30k is mostly photos of people, so the dataset is very imbalanced (only 150 val images contain vehicles). The labels also come from Florence-2, so its mistakes become training data.

## How to run

Made for Google Colab with a T4 GPU.

1. Open `florence2_yolo26_detection.ipynb` in Colab
2. Run the install cell, then **Runtime > Restart session** (Florence-2 needs `transformers==4.49.0`)
3. Run all cells from the top

Model inference:

```python
from ultralytics import YOLO
model = YOLO("runs/detect/augmented/weights/best.pt")
model.predict("image.jpg", conf=0.25, save=True)
```

## Stack

Python, PyTorch, Hugging Face Transformers (Florence-2), Ultralytics (YOLO26n), ONNX
