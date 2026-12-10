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

folder = ROOT / "sequences" / SEQ
images = sorted(folder.glob("*.jpg"))
gt = {}

with (ROOT / "annotations" / (SEQ + ".txt")).open() as f:
    for row in csv.reader(f):
        if len(row) < 10:
            continue
        fr, tid, x, y, w, h, score, cls = map(int, row[:8])
        if tid == TARGET_ID and cls == 4 and score > 0:
            gt[fr] = np.array([x, y, w, h], dtype=float)

selected = [(p, gt[int(p.stem)]) for p in images if int(p.stem) in gt and 1 <= int(p.stem) <= 145]
if not selected:
    raise RuntimeError("Target not found")

first_frame = cv2.imread(str(selected[0][0]))
gray_prev = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
box = selected[0][1].copy()
H, W = gray_prev.shape

def find_points(gray, box):
    x, y, w, h = box
    mask = np.zeros(gray.shape, dtype=np.uint8)
    x1 = max(0, int(x + w * 0.1))
    y1 = max(0, int(y + h * 0.1))
    x2 = min(W, int(x + w * 0.9))
    y2 = min(H, int(y + h * 0.9))
    if x2 <= x1 or y2 <= y1:
        return None
    mask[y1:y2, x1:x2] = 255
    return cv2.goodFeaturesToTrack(
        gray, maxCorners=100, qualityLevel=0.01,
        minDistance=7, mask=mask
    )

def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, x2-x1) * max(0, y2-y1)
    union = aw*ah + bw*bh - intersection
    return intersection / union if union > 0 else 0

points = find_points(gray_prev, box)
if points is None:
    raise RuntimeError("No initial feature points")

video_path = OUT / "lucas_kanade_continuous.mp4"
csv_path = OUT / "lucas_kanade_continuous_metrics.csv"
writer = cv2.VideoWriter(
    str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
    25, (W, H)
)
if not writer.isOpened():
    raise RuntimeError("Cannot create output video")

metrics = []
tracking_time = 0.0
lost = False

for index, (path, true_box) in enumerate(selected):
    frame = cv2.imread(str(path))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if index > 0 and not lost:
        start = time.perf_counter()
        new, status, _ = cv2.calcOpticalFlowPyrLK(
            gray_prev, gray, points, None,
            winSize=(21, 21), maxLevel=3
        )
        if new is None or status is None:
            lost = True
        else:
            good_new = new[status.ravel() == 1]
            good_old = points[status.ravel() == 1]
            if len(good_new) < 3:
                lost = True
            else:
                delta = np.median((good_new - good_old).reshape(-1, 2), axis=0)
                box[:2] += delta
                box[0] = np.clip(box[0], 0, W-box[2])
                box[1] = np.clip(box[1], 0, H-box[3])
                points = good_new.reshape(-1, 1, 2)
                if len(points) < 12:
                    refreshed = find_points(gray, box)
                    if refreshed is not None:
                        points = refreshed
        tracking_time += time.perf_counter() - start

    score = iou(box, true_box)
    pred_center = box[:2] + box[2:] / 2
    true_center = true_box[:2] + true_box[2:] / 2
    error = np.linalg.norm(pred_center - true_center)
    metrics.append((int(path.stem), score, error, int(lost)))

    for b, color, label in [
        (true_box, (0, 255, 0), "Ground Truth"),
        (box, (0, 0, 255), "Lucas-Kanade")
    ]:
        x, y, w, h = map(int, b)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
        cv2.putText(frame, label, (x, max(25, y-8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.putText(frame, f"IoU: {score:.3f}  Error: {error:.1f}px",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 255, 255), 2)
    writer.write(frame)
    gray_prev = gray

writer.release()
with csv_path.open("w", newline="") as f:
    csv_writer = csv.writer(f)
    csv_writer.writerow(["frame", "iou", "center_error_px", "lost"])
    csv_writer.writerows(metrics)

values = np.array(metrics)
print("Frames:", len(metrics))
print("Mean IoU:", round(float(values[:, 1].mean()), 3))
print("Mean center error:", round(float(values[:, 2].mean()), 2), "px")
print("Success@0.5:", round(float((values[:, 1] >= 0.5).mean()), 3))
print("Tracking FPS:", round((len(metrics)-1) / tracking_time, 2) if tracking_time else 0)
print("Tracker lost:", lost)
print("Video:", video_path)
print("Metrics:", csv_path)



