import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

SEQ = "uav0000137_00458_v"
ROOT = Path("data/VisDrone2019-MOT-val")
ANN = ROOT / "annotations" / f"{SEQ}.txt"
IMAGES = ROOT / "sequences" / SEQ

gt = {}
with ANN.open(newline="", encoding="utf-8-sig") as f:
    for row in csv.reader(f):
        if len(row) < 8:
            continue
        frame, tid = int(row[0]), int(row[1])
        x, y, w, h = map(float, row[2:6])
        valid, cls = float(row[6]), int(row[7])
        if cls == 4 and valid > 0 and w > 0 and h > 0:
            gt.setdefault(tid, {})[frame] = np.array(
                [x, y, x+w, y+h], dtype=float
            )

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    intersection = max(0, x2-x1)*max(0, y2-y1)
    area_a = (a[2]-a[0])*(a[3]-a[1])
    area_b = (b[2]-b[0])*(b[3]-b[1])
    union = area_a+area_b-intersection
    return intersection/union if union > 0 else 0

device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO("yolo11n.pt")

samples = [1, 10, 20, 30]
detections = {}

for frame_id in samples:
    path = IMAGES / f"{frame_id:07d}.jpg"
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Cannot read {path}")
    result = model.predict(
        image, imgsz=960, conf=0.25,
        classes=[2], device=device, verbose=False
    )[0]
    detections[frame_id] = [
        b.xyxy[0].cpu().numpy()
        for b in result.boxes
    ]

candidates = []

for tid, track in gt.items():
    if 1 not in track:
        continue

    length = 0
    while length+1 in track:
        length += 1

    if length < 30:
        continue

    overlaps = []
    for frame_id in samples:
        if frame_id not in track:
            overlaps.append(0.0)
            continue

        best = max(
            (iou(track[frame_id], d)
             for d in detections[frame_id]),
            default=0.0
        )
        overlaps.append(best)

    if overlaps[0] < 0.5:
        continue

    matched = sum(v >= 0.5 for v in overlaps)
    candidates.append((
        matched, length, tid, overlaps
    ))

candidates.sort(reverse=True)

print("\nCANDIDATE CARS")
print("=" * 75)

for matched, length, tid, overlaps in candidates[:15]:
    print(
        f"ID={tid:4d} | continuous={length:3d} | "
        f"matched={matched}/4 | "
        f"IoU={[round(v, 3) for v in overlaps]}"
    )

print("\nID 19:")
print("Present:", 19 in gt)
if 19 in gt:
    track = gt[19]
    for frame_id in samples:
        if frame_id in track:
            best = max(
                (iou(track[frame_id], d)
                 for d in detections[frame_id]),
                default=0.0
            )
            print(f"Frame {frame_id}: IoU={best:.3f}")