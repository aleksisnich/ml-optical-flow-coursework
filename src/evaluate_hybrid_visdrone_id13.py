import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

cv2.setRNGSeed(42)

SEQ = "uav0000137_00458_v"
TARGET = 13
FRAMES = list(range(1, 234))
IMGSZ = 960
CONF = 0.25

root = Path("data/VisDrone2019-MOT-val")
images = root / "sequences" / SEQ
annotations = root / "annotations" / f"{SEQ}.txt"
out = Path("results/hybrid/visdrone_id13")
out.mkdir(parents=True, exist_ok=True)

gt = {}
with annotations.open(newline="", encoding="utf-8-sig") as f:
    for row in csv.reader(f):
        if len(row) < 8:
            continue
        frame_id, target_id = int(row[0]), int(row[1])
        x, y, w, h = map(float, row[2:6])
        if target_id == TARGET and int(row[7]) == 4 and float(row[6]) > 0:
            gt[frame_id] = np.array([x, y, x+w, y+h])

assert all(fr in gt for fr in FRAMES), "Missing ground truth frames"

device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO("yolo11n.pt")
model.to(device)

def read_frame(fr):
    frame = cv2.imread(str(images / f"{fr:07d}.jpg"))
    if frame is None:
        raise RuntimeError(f"Cannot read frame {fr}")
    return frame

def detect(frame):
    result = model.predict(
        frame, imgsz=IMGSZ, conf=CONF,
        classes=[2], device=device, verbose=False
    )[0]
    if device != "cpu":
        torch.cuda.synchronize()
    return [
        b.xyxy[0].cpu().numpy().astype(float)
        for b in result.boxes
    ]

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2-x1)*max(0, y2-y1)
    area_a = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0])*max(0, b[3]-b[1])
    union = area_a+area_b-inter
    return inter/union if union > 0 else 0.0

def center(box):
    return (box[:2]+box[2:])/2

def match(box, candidates):
    if not candidates:
        return None

    diag = float(np.linalg.norm(box[2:]-box[:2]))
    valid = []

    for candidate in candidates:
        overlap = iou(box, candidate)
        distance = float(np.linalg.norm(center(box)-center(candidate)))
        if overlap >= 0.1 or distance <= 0.35*diag:
            valid.append((overlap, -distance, candidate))

    if not valid:
        return None

    valid.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return valid[0][2].copy()

def detect_points(gray, box):
    h, w = gray.shape
    x1, y1, x2, y2 = box
    bw, bh = x2-x1, y2-y1

    a = max(0, int(x1+0.1*bw))
    b = max(0, int(y1+0.1*bh))
    c = min(w, int(x2-0.1*bw))
    d = min(h, int(y2-0.1*bh))

    if c <= a or d <= b:
        return None

    mask = np.zeros(gray.shape, dtype=np.uint8)
    mask[b:d, a:c] = 255

    return cv2.goodFeaturesToTrack(
        gray, maxCorners=150,
        qualityLevel=0.01, minDistance=5,
        mask=mask
    )

def propagate(prev, gray, box, points):
    if points is None or len(points) < 4:
        return None, None

    new, status, _ = cv2.calcOpticalFlowPyrLK(
        prev, gray, points, None,
        winSize=(21, 21), maxLevel=3
    )
    if new is None or status is None:
        return None, None

    keep = status.ravel() == 1
    old_good = points[keep].reshape(-1, 2)
    new_good = new[keep].reshape(-1, 2)

    if len(old_good) < 4:
        return None, None

    matrix, inliers = cv2.estimateAffinePartial2D(
        old_good, new_good,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0
    )

    if matrix is None or inliers is None or int(inliers.sum()) < 4:
        return None, None

    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    if not np.isfinite(scale) or not 0.85 <= scale <= 1.20:
        return None, None

    x1, y1, x2, y2 = box
    corners = np.array([
        [x1, y1, 1], [x2, y1, 1],
        [x2, y2, 1], [x1, y2, 1]
    ])
    moved = (matrix @ corners.T).T

    h, w = gray.shape
    new_box = np.array([
        moved[:, 0].min(), moved[:, 1].min(),
        moved[:, 0].max(), moved[:, 1].max()
    ])
    new_box[[0, 2]] = np.clip(new_box[[0, 2]], 0, w-1)
    new_box[[1, 3]] = np.clip(new_box[[1, 3]], 0, h-1)

    if new_box[2]-new_box[0] < 5 or new_box[3]-new_box[1] < 5:
        return None, None

    good = new_good[inliers.ravel() == 1]
    return new_box, good.reshape(-1, 1, 2)

print("Warming up YOLO...")
first = read_frame(FRAMES[0])
for _ in range(3):
    detect(first)

# The GT is used only to select the test identity at initialization.
initial_candidates = detect(first)
if not initial_candidates:
    raise RuntimeError("YOLO did not detect cars on frame 1")

initial = max(initial_candidates, key=lambda b: iou(b, gt[1]))
if iou(initial, gt[1]) < 0.5:
    raise RuntimeError("Target was not detected reliably on frame 1")

print("Initial YOLO IoU:", round(iou(initial, gt[1]), 3))

all_rows = []

for name, interval in [
    ("yolo_only", 1),
    ("hybrid_5", 5),
    ("hybrid_10", 10)
]:
    print("\nRunning:", name, flush=True)

    box = initial.copy()
    prev = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    points = detect_points(prev, box) if interval != 1 else None
    lost = points is None if interval != 1 else False
    calls = 0
    start = time.perf_counter()
    rows = []

    for index, fr in enumerate(FRAMES):
        frame = first if index == 0 else read_frame(fr)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detected = index == 0

        if index > 0:
            if interval != 1 and not lost and index % interval != 0:
                moved, new_points = propagate(prev, gray, box, points)
                if moved is None:
                    lost = True
                else:
                    box = moved
                    points = new_points
                    if len(points) < 12:
                        refreshed = detect_points(gray, box)
                        if refreshed is not None:
                            points = refreshed

            if index % interval == 0:
                calls += 1
                candidates = detect(frame)
                matched = match(box, candidates)

                if matched is not None:
                    box = matched
                    detected = True
                    if interval != 1:
                        points = detect_points(gray, box)
                        lost = points is None or len(points) < 4
                    else:
                        lost = False
                elif interval == 1:
                    lost = True

        valid = not lost
        score = iou(box, gt[fr]) if valid else 0.0
        error = (
            float(np.linalg.norm(center(box)-center(gt[fr])))
            if valid else float("nan")
        )

        rows.append({
            "mode": name,
            "frame": fr,
            "iou": score,
            "center_error_px": error,
            "lost": int(lost),
            "detected": int(detected)
        })

        prev = gray

    elapsed = time.perf_counter()-start

    valid_errors = [
        r["center_error_px"] for r in rows
        if np.isfinite(r["center_error_px"])
    ]

    mean_iou = float(np.mean([r["iou"] for r in rows]))
    success = float(np.mean([r["iou"] >= 0.5 for r in rows]))
    mean_error = float(np.mean(valid_errors)) if valid_errors else float("nan")

    print("Mean IoU:", round(mean_iou, 3))
    print("Center error (valid frames):", round(mean_error, 2))
    print("Success@0.5:", round(success, 3))
    print("Lost frames:", sum(r["lost"] for r in rows))
    print("YOLO calls (including initialization):", calls+1)
    print("Processing FPS:", round(len(rows)/elapsed, 2))

    all_rows.extend(rows)

with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
    writer.writeheader()
    writer.writerows(all_rows)

print("\nSaved:", out / "metrics.csv")