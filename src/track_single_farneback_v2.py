import csv
import time
from pathlib import Path
import cv2
import numpy as np

SEQ = "uav0000137_00458_v"
TARGET_ID = 19
ROOT = Path("data/VisDrone2019-MOT-val")
OUT = Path("results/single_tracking")
OUT.mkdir(parents=True, exist_ok=True)

images = sorted((ROOT / "sequences" / SEQ).glob("*.jpg"))
gt = {}

with (ROOT / "annotations" / (SEQ + ".txt")).open() as f:
    for row in csv.reader(f):
        if len(row) < 10:
            continue
        fr, tid, x, y, w, h, score, cls = map(int, row[:8])
        if tid == TARGET_ID and cls == 4 and score > 0:
            gt[fr] = np.array([x, y, w, h], dtype=float)

selected = [(p, gt[int(p.stem)]) for p in images
            if int(p.stem) in gt and 1 <= int(p.stem) <= 145]
assert len(selected) == 145, "Expected 145 continuous frames"

first = cv2.imread(str(selected[0][0]))
if first is None:
    raise RuntimeError("Cannot read first frame")

H, W = first.shape[:2]
prev_gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
box = selected[0][1].copy()

def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2-x1) * max(0, y2-y1)
    union = aw*ah + bw*bh - inter
    return inter/union if union > 0 else 0.0

video_path = OUT / "farneback_v2.mp4"
csv_path = OUT / "farneback_v2_metrics.csv"

writer = cv2.VideoWriter(
    str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
    25, (W, H)
)
if not writer.isOpened():
    raise RuntimeError("Cannot create output video")

metrics = []
tracking_time = 0.0

for index, (path, true_box) in enumerate(selected):
    frame = cv2.imread(str(path))
    if frame is None:
        raise RuntimeError(f"Cannot read {path}")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if index > 0:
        start = time.perf_counter()
        x, y, w, h = box
        margin = 30
        x1 = max(0, int(x - margin))
        y1 = max(0, int(y - margin))
        x2 = min(W, int(x + w + margin))
        y2 = min(H, int(y + h + margin))

        old_roi = prev_gray[y1:y2, x1:x2]
        new_roi = gray[y1:y2, x1:x2]

        if old_roi.size > 0 and new_roi.size > 0:
            flow = cv2.calcOpticalFlowFarneback(
                old_roi, new_roi, None,
                0.5, 3, 15, 3, 5, 1.2, 0
            )

            ix1 = max(0, int(x + w * 0.2) - x1)
            iy1 = max(0, int(y + h * 0.2) - y1)
            ix2 = min(flow.shape[1], int(x + w * 0.8) - x1)
            iy2 = min(flow.shape[0], int(y + h * 0.8) - y1)
            inner = flow[iy1:iy2, ix1:ix2]

            if inner.size > 0:
                delta = np.median(inner.reshape(-1, 2), axis=0)
                box[:2] += delta
                box[0] = np.clip(box[0], 0, W-box[2])
                box[1] = np.clip(box[1], 0, H-box[3])

        tracking_time += time.perf_counter() - start

    score = iou(box, true_box)
    pc = box[:2] + box[2:] / 2
    tc = true_box[:2] + true_box[2:] / 2
    error = float(np.linalg.norm(pc - tc))
    metrics.append((int(path.stem), score, error))

    for b, color, label in [
        (true_box, (0, 255, 0), "Ground Truth"),
        (box, (255, 0, 255), "Farneback")
    ]:
        bx, by, bw, bh = map(int, b)
        cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), color, 3)
        cv2.putText(frame, label, (bx, max(25, by-8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.putText(frame, f"IoU: {score:.3f} Error: {error:.1f}px",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 255, 255), 2)
    writer.write(frame)
    prev_gray = gray

    if (index + 1) % 25 == 0:
        print(f"Processed {index+1}/{len(selected)}")

writer.release()

with csv_path.open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["frame", "iou", "center_error_px"])
    out.writerows(metrics)

values = np.array(metrics)
print("Frames:", len(metrics))
print("Mean IoU:", round(float(values[:,1].mean()), 3))
print("Mean center error:", round(float(values[:,2].mean()), 2), "px")
print("Success@0.5:", round(float((values[:,1] >= 0.5).mean()), 3))
print("Tracking FPS:", round((len(metrics)-1)/tracking_time, 2))
print("Video:", video_path)
print("Metrics:", csv_path)

