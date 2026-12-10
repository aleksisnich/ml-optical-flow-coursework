import argparse
import csv
import time
from pathlib import Path
import cv2
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--sequence", required=True)
parser.add_argument("--target", type=int, required=True)
parser.add_argument("--method", choices=["lk", "farneback_v1", "farneback_v2"], required=True)
parser.add_argument("--max-frames", type=int, default=180)
args = parser.parse_args()

root = Path("data/VisDrone2019-MOT-val")
folder = root / "sequences" / args.sequence
ann = root / "annotations" / (args.sequence + ".txt")
out = Path("results/experiments") / args.sequence / f"id_{args.target}" / args.method
out.mkdir(parents=True, exist_ok=True)

gt = {}
with ann.open() as f:
    for row in csv.reader(f):
        if len(row) < 8:
            continue
        fr, tid, x, y, w, h, score, cls = map(int, row[:8])
        if tid == args.target and cls == 4 and score > 0 and w > 0 and h > 0:
            gt[fr] = np.array([x, y, w, h], dtype=float)

runs, run = [], []
for fr in sorted(gt):
    if run and fr != run[-1] + 1:
        runs.append(run)
        run = []
    run.append(fr)
if run:
    runs.append(run)
if not runs:
    raise RuntimeError("No car annotations found")

frames = max(runs, key=len)
if args.max_frames > 0:
    frames = frames[:args.max_frames]
assert all(b == a + 1 for a, b in zip(frames, frames[1:]))

def image_path(fr):
    return folder / f"{fr:07d}.jpg"

first = cv2.imread(str(image_path(frames[0])))
if first is None:
    raise RuntimeError("Cannot read first frame")
H, W = first.shape[:2]
prev = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
box = gt[frames[0]].copy()

def points_in_box(gray, b):
    x, y, w, h = b
    mask = np.zeros(gray.shape, dtype=np.uint8)
    x1 = max(0, int(x + 0.1*w))
    y1 = max(0, int(y + 0.1*h))
    x2 = min(W, int(x + 0.9*w))
    y2 = min(H, int(y + 0.9*h))
    if x2 <= x1 or y2 <= y1:
        return None
    mask[y1:y2, x1:x2] = 255
    return cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.01, minDistance=7, mask=mask)

points = points_in_box(prev, box) if args.method == "lk" else None
if args.method == "lk" and points is None:
    raise RuntimeError("No initial feature points")

def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax+aw, bx+bw)-max(ax, bx))
    ih = max(0, min(ay+ah, by+bh)-max(ay, by))
    inter = iw*ih
    union = aw*ah+bw*bh-inter
    return inter/union if union > 0 else 0.0

writer = cv2.VideoWriter(str(out / "tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
if not writer.isOpened():
    raise RuntimeError("Cannot create video")

metrics = []
tracking_time = 0.0
lost = False

for index, fr in enumerate(frames):
    image = cv2.imread(str(image_path(fr)))
    if image is None:
        raise RuntimeError(f"Cannot read frame {fr}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if index > 0 and not lost:
        start = time.perf_counter()
        delta = None
        if args.method == "lk":
            new, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, points, None, winSize=(21,21), maxLevel=3)
            if new is None or status is None:
                lost = True
            else:
                good_new = new[status.ravel() == 1]
                good_old = points[status.ravel() == 1]
                if len(good_new) < 3:
                    lost = True
                else:
                    delta = np.median((good_new-good_old).reshape(-1,2), axis=0)
                    points = good_new.reshape(-1,1,2)
        else:
            x, y, w, h = box
            x1 = max(0, int(x-30))
            y1 = max(0, int(y-30))
            x2 = min(W, int(x+w+30))
            y2 = min(H, int(y+h+30))
            old_roi = prev[y1:y2, x1:x2]
            new_roi = gray[y1:y2, x1:x2]
            if old_roi.size and new_roi.size:
                flow = cv2.calcOpticalFlowFarneback(old_roi, new_roi, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                margin = 0.2 if args.method == "farneback_v2" else 0.0
                ix1 = max(0, int(x+w*margin)-x1)
                iy1 = max(0, int(y+h*margin)-y1)
                ix2 = min(flow.shape[1], int(x+w*(1-margin))-x1)
                iy2 = min(flow.shape[0], int(y+h*(1-margin))-y1)
                inner = flow[iy1:iy2, ix1:ix2]
                if inner.size:
                    delta = np.median(inner.reshape(-1,2), axis=0)
            if delta is None:
                lost = True

        if delta is not None:
            box[:2] += delta
            box[0] = np.clip(box[0], 0, max(0, W-box[2]))
            box[1] = np.clip(box[1], 0, max(0, H-box[3]))
            if args.method == "lk" and len(points) < 12:
                refreshed = points_in_box(gray, box)
                if refreshed is not None:
                    points = refreshed
        tracking_time += time.perf_counter()-start

    true_box = gt[fr]
    score = iou(box, true_box)
    error = float(np.linalg.norm(box[:2]+box[2:]/2 - true_box[:2]-true_box[2:]/2))
    metrics.append([fr, score, error, int(lost)])

    for b, color, label in [(true_box, (0,255,0), "GT"), (box, (0,0,255), args.method)]:
        x, y, w, h = map(int, b)
        cv2.rectangle(image, (x,y), (x+w,y+h), color, 3)
        cv2.putText(image, label, (x,max(25,y-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(image, f"Frame {fr}  IoU {score:.3f}  Error {error:.1f}px", (30,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    writer.write(image)
    prev = gray
    if (index+1) % 50 == 0:
        print(f"Processed {index+1}/{len(frames)}", flush=True)

writer.release()
with (out / "metrics.csv").open("w", newline="") as f:
    cw = csv.writer(f)
    cw.writerow(["frame", "iou", "center_error_px", "lost"])
    cw.writerows(metrics)

arr = np.array(metrics)
print("Sequence:", args.sequence, "Target:", args.target, "Method:", args.method)
print("Frame range:", frames[0], "-", frames[-1])
print("Frames:", len(frames))
print("Mean IoU:", round(float(arr[:,1].mean()),3))
print("Mean center error:", round(float(arr[:,2].mean()),2), "px")
print("Success@0.5:", round(float((arr[:,1]>=0.5).mean()),3))
print("Tracking FPS:", round((len(frames)-1)/tracking_time,2) if tracking_time else 0)
print("Tracker lost:", lost)
print("Saved:", out)
