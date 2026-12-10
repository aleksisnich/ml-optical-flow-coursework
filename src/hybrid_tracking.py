import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--video", default="data/traffic.mp4")
parser.add_argument("--interval", type=int, default=5)
parser.add_argument("--class-id", type=int, default=0)
parser.add_argument("--conf", type=float, default=0.25)
args = parser.parse_args()

if args.interval < 1:
    raise ValueError("Interval must be at least 1")

device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO("yolo11n.pt")
model.to(device)

cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    raise RuntimeError("Cannot open video")

fps = cap.get(cv2.CAP_PROP_FPS) or 30
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = Path("results/hybrid") / f"interval_{args.interval}"
out.mkdir(parents=True, exist_ok=True)

writer = cv2.VideoWriter(
    str(out / "tracking.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps, (W, H)
)
if not writer.isOpened():
    raise RuntimeError("Cannot create output video")

def detect(frame):
    result = model.predict(
        frame, conf=args.conf, classes=[args.class_id],
        device=device, verbose=False
    )[0]
    if device != "cpu":
        torch.cuda.synchronize()
    candidates = []
    for b in result.boxes:
        xyxy = b.xyxy[0].cpu().numpy().astype(float)
        candidates.append((xyxy, float(b.conf.item())))
    return candidates

def detect_points(gray, box):
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    mask = np.zeros(gray.shape, dtype=np.uint8)
    a = max(0, int(x1 + 0.1*w))
    b = max(0, int(y1 + 0.1*h))
    c = min(W, int(x2 - 0.1*w))
    d = min(H, int(y2 - 0.1*h))
    if c <= a or d <= b:
        return None
    mask[b:d, a:c] = 255
    return cv2.goodFeaturesToTrack(
        gray, 150, 0.01, 5, mask=mask
    )

def center(box):
    return (box[:2] + box[2:]) / 2

def match_detection(box, candidates):
    if not candidates:
        return None

    w = box[2]-box[0]
    h = box[3]-box[1]
    limit = max(40.0, 0.6*np.hypot(w, h))

    matches = []
    for candidate, conf in candidates:
        distance = float(np.linalg.norm(
            center(candidate) - center(box)
        ))
        if distance <= limit:
            matches.append((distance, -conf, candidate))

    if not matches:
        return None
    matches.sort(key=lambda x: (x[0], x[1]))
    return matches[0][2].copy()

def propagate(old_gray, gray, box, points):
    if points is None or len(points) < 4:
        return None, None

    new, status, _ = cv2.calcOpticalFlowPyrLK(
        old_gray, gray, points, None,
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
    if matrix is None or inliers is None:
        return None, None

    if int(inliers.sum()) < 4:
        return None, None

    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    if not np.isfinite(scale) or not (0.85 <= scale <= 1.20):
        return None, None

    x1, y1, x2, y2 = box
    corners = np.array([
        [x1, y1, 1],
        [x2, y1, 1],
        [x2, y2, 1],
        [x1, y2, 1]
    ])
    moved = (matrix @ corners.T).T

    new_box = np.array([
        moved[:, 0].min(),
        moved[:, 1].min(),
        moved[:, 0].max(),
        moved[:, 1].max()
    ])
    new_box[[0, 2]] = np.clip(new_box[[0, 2]], 0, W-1)
    new_box[[1, 3]] = np.clip(new_box[[1, 3]], 0, H-1)

    if new_box[2]-new_box[0] < 5:
        return None, None
    if new_box[3]-new_box[1] < 5:
        return None, None

    good = new_good[inliers.ravel() == 1]
    return new_box, good.reshape(-1, 1, 2)

previous = None
box = None
points = None
lost = False
frame_id = 0
yolo_calls = 0
rows = []
total_time = 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    start = time.perf_counter()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    status = "TRACKING"

    if frame_id == 0:
        candidates = detect(frame)
        yolo_calls += 1
        if not candidates:
            raise RuntimeError("No target detected on first frame")
        box = max(candidates, key=lambda x: x[1])[0].copy()
        points = detect_points(gray, box)
        lost = points is None or len(points) < 4
        status = "INIT"
    else:
        if not lost:
            new_box, new_points = propagate(
                previous, gray, box, points
            )
            if new_box is None:
                lost = True
                status = "LOST"
            else:
                box = new_box
                points = new_points
                if len(points) < 12:
                    refreshed = detect_points(gray, box)
                    if refreshed is not None:
                        points = refreshed

        if frame_id % args.interval == 0:
            candidates = detect(frame)
            yolo_calls += 1
            matched = match_detection(box, candidates)
            if matched is not None:
                box = matched
                points = detect_points(gray, box)
                lost = points is None or len(points) < 4
                status = "YOLO" if not lost else "LOST"
            elif lost:
                status = "LOST"

    if box is not None:
        x1, y1, x2, y2 = map(int, box)
        color = (0, 0, 255) if lost else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    cv2.putText(
        frame, f"Frame {frame_id} | {status}",
        (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    writer.write(frame)
    if device != "cpu":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    total_time += elapsed

    rows.append([
        frame_id, status, int(lost),
        *[round(float(v), 2) for v in box],
        round(elapsed*1000, 2)
    ])

    previous = gray
    frame_id += 1

    if frame_id % 20 == 0:
        print(f"Processed {frame_id}", flush=True)

cap.release()
writer.release()

with (out / "metrics.csv").open("w", newline="") as f:
    csv_writer = csv.writer(f)
    csv_writer.writerow([
        "frame", "status", "lost",
        "x1", "y1", "x2", "y2", "processing_ms"
    ])
    csv_writer.writerows(rows)

print("Frames:", frame_id)
print("YOLO calls:", yolo_calls)
print("Lost frames:", sum(r[2] for r in rows))
print("Processing FPS:", round(frame_id/total_time, 2))
print("Saved:", out)