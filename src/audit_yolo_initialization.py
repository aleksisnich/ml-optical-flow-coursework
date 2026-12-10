import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("results/batch_benchmark")
DATASET = Path("data/VisDrone2019-MOT-val")
OUTPUT = ROOT / "initialization_audit.csv"
THRESHOLD = 0.5

# Соответствие классов VisDrone и YOLO (COCO)
CLASS_MAP = {
    1: 0,  # pedestrian -> person
    2: 0,  # people -> person
    4: 2,  # car -> car
}

def load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0

tracks = load_csv(ROOT / "eligible_tracks.csv")
sequences = sorted(set(t["sequence"] for t in tracks))
results = []

for sequence in sequences:
    print("Processing:", sequence, flush=True)

    cache_path = (
        ROOT / "yolo_cache" / sequence / "detections.csv"
    )

    if not cache_path.exists():
        raise RuntimeError(f"Missing YOLO cache: {sequence}")

    detections = defaultdict(list)

    for row in load_csv(cache_path):
        frame = int(row["frame"])
        cls = int(row["class_id"])

        box = np.array([
            float(row["x1"]),
            float(row["y1"]),
            float(row["x2"]),
            float(row["y2"]),
        ])

        detections[(frame, cls)].append(box)

    # Загружаем эталонную разметку
    gt = {}

    ann_path = (
        DATASET / "annotations" / f"{sequence}.txt"
    )

    with ann_path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 8:
                continue

            frame = int(float(row[0]))
            target = int(float(row[1]))
            cls = int(float(row[7]))

            x, y, w, h = map(float, row[2:6])
            valid = float(row[6])

            if valid <= 0 or w <= 0 or h <= 0:
                continue

            gt[(frame, target, cls)] = np.array([
                x, y, x+w, y+h
            ])

    sequence_tracks = [
        t for t in tracks
        if t["sequence"] == sequence
    ]

    success_count = 0

    for track in sequence_tracks:
        start = int(track["start_frame"])
        target = int(track["target_id"])
        cls = int(track["class_id"])

        gt_box = gt.get((start, target, cls))

        if gt_box is None:
            raise RuntimeError(
                f"Missing GT: {sequence}, ID={target}, frame={start}"
            )

        coco_class = CLASS_MAP[cls]
        candidates = detections.get((start, coco_class), [])

        best_iou = max(
            (iou(gt_box, box) for box in candidates),
            default=0.0
        )

        success = int(best_iou >= THRESHOLD)
        success_count += success

        results.append({
            "sequence": sequence,
            "target_id": target,
            "class_id": cls,
            "category": track["category"],
            "run_id": int(track["run_id"]),
            "start_frame": start,
            "end_frame": int(track["end_frame"]),
            "frames": int(track["frames"]),
            "mean_motion_px": track["mean_motion_px"],
            "median_width": track["median_width"],
            "best_initial_iou": round(best_iou, 4),
            "initialization_success": success,
        })

    print(
        f"  Initialized: {success_count}/{len(sequence_tracks)}",
        flush=True
    )

if len(results) != len(tracks):
    raise RuntimeError("Not all tracks were processed")

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

print("\n" + "=" * 65)
print("INITIALIZATION AUDIT")
print("=" * 65)

total = len(results)
successful = sum(r["initialization_success"] for r in results)

print("All eligible tracks:", total)
print("Successfully initialized:", successful)
print("Failed initialization:", total - successful)
print(f"Initialization rate: {successful/total:.1%}")

print("\nBY CATEGORY")

for category in ["car", "pedestrian", "people"]:
    subset = [
        r for r in results
        if r["category"] == category
    ]

    count = len(subset)
    ok = sum(r["initialization_success"] for r in subset)

    print(
        f"{category:12s}: {ok:3d}/{count:3d} "
        f"({ok/count:.1%})"
    )

print("\nSaved:", OUTPUT)