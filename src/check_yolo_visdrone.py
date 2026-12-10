import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path("data/VisDrone2019-MOT-val")
SEQUENCES = ROOT / "sequences"
ANNOTATIONS = ROOT / "annotations"
OUT = Path("results/yolo_visdrone_check")
OUT.mkdir(parents=True, exist_ok=True)

MODEL_PATH = "yolo11n.pt"
CONF = 0.25
IOU_THRESHOLD = 0.5
IMAGE_SIZE = 960
SAMPLES_PER_SEQUENCE = 5

# VisDrone classes:
# 1 = pedestrian, 2 = people, 4 = car
# COCO classes:
# 0 = person, 2 = car

GT_CLASSES = {
    "person": {1, 2},
    "car": {4},
}

YOLO_CLASSES = {
    "person": 0,
    "car": 2,
}

device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO(MODEL_PATH)
model.to(device)

def read_annotations(path):
    result = {}

    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 8:
                continue

            frame_id = int(float(row[0]))
            target_id = int(float(row[1]))
            x, y, w, h = map(float, row[2:6])
            score = float(row[6])
            cls = int(float(row[7]))

            if score <= 0 or w <= 0 or h <= 0:
                continue

            result.setdefault(frame_id, []).append({
                "id": target_id,
                "class": cls,
                "box": np.array(
                    [x, y, x + w, y + h],
                    dtype=float
                )
            })

    return result

def calculate_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)

    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0

def count_matches(gt_boxes, predictions):
    pairs = []

    for i, gt in enumerate(gt_boxes):
        for j, pred in enumerate(predictions):
            overlap = calculate_iou(gt, pred)
            if overlap >= IOU_THRESHOLD:
                pairs.append((overlap, i, j))

    pairs.sort(reverse=True)

    used_gt = set()
    used_pred = set()
    matched = 0

    for overlap, i, j in pairs:
        if i in used_gt or j in used_pred:
            continue

        used_gt.add(i)
        used_pred.add(j)
        matched += 1

    return matched

print("Device:", device)
print("Model:", MODEL_PATH)
print("Image size:", IMAGE_SIZE)
print("Confidence threshold:", CONF)
print()

records = []

sequence_dirs = sorted(
    p for p in SEQUENCES.iterdir() if p.is_dir()
)

for sequence_dir in sequence_dirs:
    name = sequence_dir.name
    ann_path = ANNOTATIONS / f"{name}.txt"

    if not ann_path.exists():
        print("No annotations:", name)
        continue

    annotations = read_annotations(ann_path)

    images = sorted(sequence_dir.glob("*.jpg"))

    if not images:
        print("No images:", name)
        continue

    sample_count = min(SAMPLES_PER_SEQUENCE, len(images))

    indices = np.linspace(
        0, len(images) - 1,
        sample_count,
        dtype=int
    )

    selected = [images[i] for i in sorted(set(indices))]

    print(f"\nSequence: {name}")
    print(f"Total frames: {len(images)}")

    for image_path in selected:
        frame_id = int(image_path.stem)
        image = cv2.imread(str(image_path))

        if image is None:
            print("Cannot read:", image_path)
            continue

        result = model.predict(
            image,
            imgsz=IMAGE_SIZE,
            conf=CONF,
            classes=[0, 2],
            device=device,
            verbose=False
        )[0]

        predictions = {
            "person": [],
            "car": [],
        }

        for box in result.boxes:
            cls = int(box.cls.item())
            rect = box.xyxy[0].cpu().numpy()

            if cls == 0:
                predictions["person"].append(rect)
            elif cls == 2:
                predictions["car"].append(rect)

        frame_gt = annotations.get(frame_id, [])

        for category in ["person", "car"]:
            gt_boxes = [
                item["box"]
                for item in frame_gt
                if item["class"] in GT_CLASSES[category]
            ]

            pred_boxes = predictions[category]

            matched = count_matches(gt_boxes, pred_boxes)

            records.append({
                "sequence": name,
                "frame": frame_id,
                "category": category,
                "gt_count": len(gt_boxes),
                "pred_count": len(pred_boxes),
                "matched": matched,
            })

        print(
            f"  Frame {frame_id}: "
            f"persons={len(predictions['person'])}, "
            f"cars={len(predictions['car'])}"
        )

with (OUT / "frame_results.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

summary = []

for name in sorted(set(r["sequence"] for r in records)):
    for category in ["person", "car"]:
        subset = [
            r for r in records
            if r["sequence"] == name
            and r["category"] == category
        ]

        gt_count = sum(r["gt_count"] for r in subset)
        pred_count = sum(r["pred_count"] for r in subset)
        matched = sum(r["matched"] for r in subset)

        recall = matched / gt_count if gt_count else 0
        precision = matched / pred_count if pred_count else 0

        summary.append({
            "sequence": name,
            "category": category,
            "frames": len(subset),
            "gt_count": gt_count,
            "pred_count": pred_count,
            "matched": matched,
            "recall": round(recall, 4),
            "precision": round(precision, 4)
        })

with (OUT / "summary.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

print("\n" + "=" * 75)
print("RESULTS")
print("=" * 75)

for category in ["person", "car"]:
    print(f"\nCATEGORY: {category}")

    subset = [
        r for r in summary
        if r["category"] == category and r["gt_count"] > 0
    ]

    subset.sort(
        key=lambda r: (r["recall"], r["matched"]),
        reverse=True
    )

    for row in subset:
        print(
            f"{row['sequence']} | "
            f"GT={row['gt_count']:4d} | "
            f"det={row['pred_count']:4d} | "
            f"matched={row['matched']:4d} | "
            f"recall={row['recall']:.3f} | "
            f"precision={row['precision']:.3f}"
        )

print("\nSaved:", OUT)