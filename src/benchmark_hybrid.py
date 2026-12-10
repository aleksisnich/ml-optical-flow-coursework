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
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--class-id", type=int, default=0)
parser.add_argument("--conf", type=float, default=0.25)
args = parser.parse_args()

if args.repeats < 1:
    raise ValueError("repeats must be >= 1")

cv2.setRNGSeed(42)
device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO("yolo11n.pt")
model.to(device)

cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    raise RuntimeError("Cannot open video")

frames = []
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frames.append(frame)
cap.release()

if not frames:
    raise RuntimeError("Empty video")

H, W = frames[0].shape[:2]

def sync():
    if device != "cpu":
        torch.cuda.synchronize()

def detect(frame):
    result = model.predict(
        frame,
        conf=args.conf,
        classes=[args.class_id],
        device=device,
        verbose=False
    )[0]

    sync()

    candidates = []
    for b in result.boxes:
        rect = b.xyxy[0].cpu().numpy().astype(float)
        confidence = float(b.conf.item())
        candidates.append((rect, confidence))

    return candidates

def center(box):
    return (box[:2] + box[2:]) / 2

def match_target(box, candidates):
    if not candidates:
        return None

    width = box[2] - box[0]
    height = box[3] - box[1]
    limit = max(40.0, 0.6 * np.hypot(width, height))

    valid = []
    for candidate, confidence in candidates:
        distance = np.linalg.norm(
            center(candidate) - center(box)
        )
        if distance <= limit:
            valid.append((distance, -confidence, candidate))

    if not valid:
        return None

    valid.sort(key=lambda item: (item[0], item[1]))
    return valid[0][2].copy()

def detect_points(gray, box):
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1

    mask = np.zeros(gray.shape, dtype=np.uint8)

    a = max(0, int(x1 + 0.1 * width))
    b = max(0, int(y1 + 0.1 * height))
    c = min(W, int(x2 - 0.1 * width))
    d = min(H, int(y2 - 0.1 * height))

    if c <= a or d <= b:
        return None

    mask[b:d, a:c] = 255

    return cv2.goodFeaturesToTrack(
        gray,
        maxCorners=150,
        qualityLevel=0.01,
        minDistance=5,
        mask=mask
    )

def propagate(old_gray, gray, box, points):
    if points is None or len(points) < 4:
        return None, None

    new, status, _ = cv2.calcOpticalFlowPyrLK(
        old_gray, gray, points, None,
        winSize=(21, 21),
        maxLevel=3
    )

    if new is None or status is None:
        return None, None

    keep = status.ravel() == 1
    old_good = points[keep].reshape(-1, 2)
    new_good = new[keep].reshape(-1, 2)

    if len(old_good) < 4:
        return None, None

    matrix, inliers = cv2.estimateAffinePartial2D(
        old_good,
        new_good,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0
    )

    if matrix is None or inliers is None:
        return None, None

    if int(inliers.sum()) < 4:
        return None, None

    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))

    if not np.isfinite(scale) or not 0.85 <= scale <= 1.20:
        return None, None

    x1, y1, x2, y2 = box
    corners = np.array([
        [x1, y1, 1],
        [x2, y1, 1],
        [x2, y2, 1],
        [x1, y2, 1]
    ], dtype=float)

    moved = (matrix @ corners.T).T

    new_box = np.array([
        moved[:, 0].min(),
        moved[:, 1].min(),
        moved[:, 0].max(),
        moved[:, 1].max()
    ])

    new_box[[0, 2]] = np.clip(new_box[[0, 2]], 0, W - 1)
    new_box[[1, 3]] = np.clip(new_box[[1, 3]], 0, H - 1)

    if new_box[2] - new_box[0] < 5:
        return None, None

    if new_box[3] - new_box[1] < 5:
        return None, None

    good = new_good[inliers.ravel() == 1]

    return new_box, good.reshape(-1, 1, 2)

def run(mode, interval):
    box = None
    points = None
    previous = None
    lost = False
    lost_frames = 0
    yolo_calls = 0

    sync()
    start = time.perf_counter()

    for frame_id, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame_id == 0:
            candidates = detect(frame)
            yolo_calls += 1

            if not candidates:
                raise RuntimeError("No initial detection")

            box = max(
                candidates,
                key=lambda candidate: candidate[1]
            )[0].copy()

            if mode != "yolo_only":
                points = detect_points(gray, box)
                lost = points is None or len(points) < 4

        else:
            if mode != "yolo_only" and not lost:
                new_box, new_points = propagate(
                    previous, gray, box, points
                )

                if new_box is None:
                    lost = True
                else:
                    box = new_box
                    points = new_points

                    if len(points) < 12:
                        refreshed = detect_points(gray, box)
                        if refreshed is not None:
                            points = refreshed

            need_yolo = (
                mode == "yolo_only"
                or frame_id % interval == 0
            )

            if need_yolo:
                candidates = detect(frame)
                yolo_calls += 1

                matched = match_target(box, candidates)

                if matched is not None:
                    box = matched

                    if mode != "yolo_only":
                        points = detect_points(gray, box)
                        lost = points is None or len(points) < 4
                    else:
                        lost = False
                elif mode == "yolo_only":
                    lost = True

        if lost:
            lost_frames += 1

        previous = gray

    sync()
    elapsed = time.perf_counter() - start

    return {
        "mode": mode,
        "interval": interval,
        "frames": len(frames),
        "yolo_calls": yolo_calls,
        "lost_frames": lost_frames,
        "time_s": elapsed,
        "fps": len(frames) / elapsed,
        "mean_ms": elapsed * 1000 / len(frames)
    }

print("Video:", args.video)
print("Frames:", len(frames))
print("Device:", device)

print("Warming up YOLO...")
for _ in range(5):
    detect(frames[0])

modes = [
    ("yolo_only", 1),
    ("hybrid", 1),
    ("hybrid", 5),
    ("hybrid", 10)
]

results = []

for repeat in range(args.repeats):
    print(f"\nREPEAT {repeat + 1}/{args.repeats}")

    # Rotate the order to reduce systematic order effects.
    ordered = modes[repeat % len(modes):] + modes[:repeat % len(modes)]

    for mode, interval in ordered:
        result = run(mode, interval)
        result["repeat"] = repeat + 1
        results.append(result)

        print(
            f"{mode:10s} interval={interval:2d} "
            f"FPS={result['fps']:.2f} "
            f"ms={result['mean_ms']:.2f} "
            f"YOLO={result['yolo_calls']} "
            f"lost={result['lost_frames']}"
        )

out = Path("results/hybrid/benchmark")
out.mkdir(parents=True, exist_ok=True)

with (out / "benchmark_runs.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nSUMMARY")
print("-" * 70)

summary = []

for mode, interval in modes:
    subset = [
        r for r in results
        if r["mode"] == mode and r["interval"] == interval
    ]

    mean_fps = float(np.mean([r["fps"] for r in subset]))
    std_fps = float(np.std([r["fps"] for r in subset]))
    mean_ms = float(np.mean([r["mean_ms"] for r in subset]))

    row = {
        "mode": mode,
        "interval": interval,
        "mean_fps": round(mean_fps, 2),
        "std_fps": round(std_fps, 2),
        "mean_ms": round(mean_ms, 2),
        "yolo_calls": subset[0]["yolo_calls"],
        "lost_frames_mean": round(float(np.mean(
            [r["lost_frames"] for r in subset]
        )), 2)
    }
    summary.append(row)

    print(
        f"{mode:10s} interval={interval:2d} "
        f"FPS={mean_fps:.2f} +/- {std_fps:.2f} "
        f"mean_ms={mean_ms:.2f}"
    )

with (out / "benchmark_summary.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

print("\nSaved:", out)