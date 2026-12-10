import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--sequence", default="uav0000268_05773_v")
parser.add_argument("--target", type=int, default=44)
parser.add_argument("--max-frames", type=int, default=180)
args = parser.parse_args()

root = Path("data/VisDrone2019-MOT-val")
folder = root / "sequences" / args.sequence
output = Path("results/experiments") / args.sequence / f"id_{args.target}" / "lk_scale"
output.mkdir(parents=True, exist_ok=True)

gt = {}
with (root / "annotations" / f"{args.sequence}.txt").open() as f:
    for row in csv.reader(f):
        if len(row) < 8:
            continue
        fr, tid, x, y, w, h, score, cls = map(int, row[:8])
        if tid == args.target and cls == 4 and score > 0 and w > 0 and h > 0:
            gt[fr] = np.array([x, y, w, h], dtype=np.float64)

runs, current = [], []
for fr in sorted(gt):
    if current and fr != current[-1] + 1:
        runs.append(current)
        current = []
    current.append(fr)
if current:
    runs.append(current)

if not runs:
    raise RuntimeError("Target not found")

frames = max(runs, key=len)
if args.max_frames > 0:
    frames = frames[:args.max_frames]

def read_frame(fr):
    path = folder / f"{fr:07d}.jpg"
    frame = cv2.imread(str(path))
    if frame is None:
        raise RuntimeError(f"Cannot read {path}")
    return frame

first = read_frame(frames[0])
H, W = first.shape[:2]
previous = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
box = gt[frames[0]].copy()

def detect_points(gray, b):
    x, y, w, h = b
    mask = np.zeros(gray.shape, dtype=np.uint8)
    x1 = max(0, int(x + 0.1 * w))
    y1 = max(0, int(y + 0.1 * h))
    x2 = min(W, int(x + 0.9 * w))
    y2 = min(H, int(y + 0.9 * h))
    if x2 <= x1 or y2 <= y1:
        return None
    mask[y1:y2, x1:x2] = 255
    return cv2.goodFeaturesToTrack(
        gray, maxCorners=150, qualityLevel=0.01,
        minDistance=5, mask=mask
    )

def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0

points = detect_points(previous, box)
if points is None or len(points) < 4:
    raise RuntimeError("Not enough initial feature points")

writer = cv2.VideoWriter(
    str(output / "tracking.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H)
)
if not writer.isOpened():
    raise RuntimeError("Cannot create video")

metrics = []
tracking_time = 0.0
lost = False

for index, fr in enumerate(frames):
    frame = read_frame(fr)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if index > 0 and not lost:
        start = time.perf_counter()

        new, status, _ = cv2.calcOpticalFlowPyrLK(
            previous, gray, points, None,
            winSize=(21, 21), maxLevel=3
        )

        if new is None or status is None:
            lost = True
        else:
            old_good = points[status.ravel() == 1].reshape(-1, 2)
            new_good = new[status.ravel() == 1].reshape(-1, 2)

            if len(old_good) < 4:
                lost = True
            else:
                matrix, inliers = cv2.estimateAffinePartial2D(
                    old_good, new_good,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=3.0
                )

                if matrix is None or inliers is None or inliers.sum() < 4:
                    lost = True
                else:
                    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))

                    if not np.isfinite(scale) or not 0.85 <= scale <= 1.20:
                        lost = True
                    else:
                        x, y, w, h = box
                        center = np.array([x + w/2, y + h/2, 1.0])
                        new_center = matrix @ center

                        nw = w * scale
                        nh = h * scale

                        box = np.array([
                            new_center[0] - nw/2,
                            new_center[1] - nh/2,
                            nw, nh
                        ], dtype=np.float64)

                        box[2] = min(box[2], W)
                        box[3] = min(box[3], H)
                        box[0] = np.clip(box[0], 0, W - box[2])
                        box[1] = np.clip(box[1], 0, H - box[3])

                        good = new_good[inliers.ravel() == 1]
                        x, y, w, h = box
                        inside = (
                            (good[:, 0] >= x) &
                            (good[:, 0] < x + w) &
                            (good[:, 1] >= y) &
                            (good[:, 1] < y + h)
                        )
                        good = good[inside]

                        if len(good) >= 4:
                            points = good.reshape(-1, 1, 2)
                        else:
                            refreshed = detect_points(gray, box)
                            if refreshed is None or len(refreshed) < 4:
                                lost = True
                            else:
                                points = refreshed

                        if not lost and len(points) < 12:
                            refreshed = detect_points(gray, box)
                            if refreshed is not None and len(refreshed) >= 4:
                                points = refreshed

        tracking_time += time.perf_counter() - start

    true_box = gt[fr]
    score = iou(box, true_box)
    pc = box[:2] + box[2:] / 2
    tc = true_box[:2] + true_box[2:] / 2
    error = float(np.linalg.norm(pc - tc))

    metrics.append([fr, score, error, int(lost)])

    for b, color, label in [
        (true_box, (0, 255, 0), "Ground Truth"),
        (box, (0, 0, 255), "LK + Scale")
    ]:
        x, y, w, h = map(int, b)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
        cv2.putText(
            frame, label, (x, max(25, y-8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )

    cv2.putText(
        frame, f"Frame {fr} IoU {score:.3f} Error {error:.1f}px",
        (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
        1, (255, 255, 255), 2
    )

    writer.write(frame)
    previous = gray

    if (index + 1) % 30 == 0:
        print(f"Processed {index+1}/{len(frames)}", flush=True)

writer.release()

with (output / "metrics.csv").open("w", newline="") as f:
    cw = csv.writer(f)
    cw.writerow(["frame", "iou", "center_error_px", "lost"])
    cw.writerows(metrics)

values = np.array(metrics)
print("Frames:", len(frames))
print("Mean IoU:", round(float(values[:, 1].mean()), 3))
print("Mean center error:", round(float(values[:, 2].mean()), 2), "px")
print("Success@0.5:", round(float((values[:, 1] >= 0.5).mean()), 3))
print("Tracking FPS:", round((len(frames)-1)/tracking_time, 2))
print("Tracker lost:", lost)
print("Saved:", output)
