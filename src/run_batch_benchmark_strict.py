import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

cv2.setRNGSeed(42)

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=10,
                    help="0 means all initialized tracks")
args = parser.parse_args()

BASE = Path("results/batch_benchmark")
DATA = Path("data/VisDrone2019-MOT-val")
OUT = BASE / "hybrid_results_strict"
OUT.mkdir(parents=True, exist_ok=True)

def load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def iou(a, b):
    if a is None or b is None:
        return 0.0
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    ab = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = aa + ab - inter
    return inter/union if union > 0 else 0.0

def center(b):
    return (b[:2] + b[2:]) / 2

def read_frame(seq, frame_id):
    path = DATA / "sequences" / seq / f"{frame_id:07d}.jpg"
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Cannot read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def load_gt(seq):
    result = {}
    path = DATA / "annotations" / f"{seq}.txt"
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 8:
                continue
            fr, tid, cls = int(row[0]), int(row[1]), int(row[7])
            x, y, w, h = map(float, row[2:6])
            if float(row[6]) > 0 and w > 0 and h > 0:
                result[(fr, tid, cls)] = np.array(
                    [x, y, x+w, y+h], dtype=float
                )
    return result

def load_detections(seq):
    result = defaultdict(list)
    path = BASE / "yolo_cache" / seq / "detections.csv"
    for r in load_csv(path):
        box = np.array([
            float(r["x1"]), float(r["y1"]),
            float(r["x2"]), float(r["y2"])
        ])
        result[(int(r["frame"]), int(r["class_id"]))].append(box)
    return result

def match(box, candidates):
    if box is None or not candidates:
        return None

    width = float(box[2] - box[0])
    height = float(box[3] - box[1])
    diag = max(1.0, np.hypot(width, height))
    area = max(1.0, width * height)

    valid = []

    for candidate in candidates:
        overlap = iou(box, candidate)

        distance = float(np.linalg.norm(
            center(box) - center(candidate)
        ))

        cw = float(candidate[2] - candidate[0])
        ch = float(candidate[3] - candidate[1])

        candidate_area = max(0.0, cw * ch)
        area_ratio = candidate_area / area

        if (
            overlap >= 0.30
            and distance <= 0.45 * diag
            and 0.50 <= area_ratio <= 2.00
        ):
            valid.append((overlap, -distance, candidate))

    if not valid:
        return None

    best = max(valid, key=lambda x: (x[0], x[1]))
    return best[2].copy()

def features(gray, box):
    h, w = gray.shape
    x1, y1, x2, y2 = box
    bw, bh = x2-x1, y2-y1

    a = max(0, int(x1+0.1*bw))
    b = max(0, int(y1+0.1*bh))
    c = min(w, int(x2-0.1*bw))
    d = min(h, int(y2-0.1*bh))

    if c-a < 5 or d-b < 5:
        return None

    mask = np.zeros_like(gray)
    mask[b:d, a:c] = 255

    return cv2.goodFeaturesToTrack(
        gray, maxCorners=150,
        qualityLevel=0.01, minDistance=5,
        mask=mask
    )

def propagate(prev, curr, box, pts):
    if box is None or pts is None or len(pts) < 4:
        return None, None

    new, status, _ = cv2.calcOpticalFlowPyrLK(
        prev, curr, pts, None,
        winSize=(21, 21), maxLevel=3
    )

    if new is None or status is None:
        return None, None

    keep = status.ravel() == 1
    old = pts[keep].reshape(-1, 2)
    updated = new[keep].reshape(-1, 2)

    if len(old) < 4:
        return None, None

    matrix, inliers = cv2.estimateAffinePartial2D(
        old, updated,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0
    )

    if matrix is None or inliers is None or inliers.sum() < 4:
        return None, None

    scale = np.hypot(matrix[0, 0], matrix[1, 0])
    if not np.isfinite(scale) or not 0.85 <= scale <= 1.20:
        return None, None

    x1, y1, x2, y2 = box
    corners = np.array([
        [x1, y1, 1], [x2, y1, 1],
        [x2, y2, 1], [x1, y2, 1]
    ])

    moved = (matrix @ corners.T).T
    h, w = curr.shape

    result = np.array([
        moved[:, 0].min(), moved[:, 1].min(),
        moved[:, 0].max(), moved[:, 1].max()
    ])

    result[[0, 2]] = np.clip(result[[0, 2]], 0, w-1)
    result[[1, 3]] = np.clip(result[[1, 3]], 0, h-1)

    if result[2]-result[0] < 5 or result[3]-result[1] < 5:
        return None, None

    good = updated[inliers.ravel() == 1]
    return result, good.reshape(-1, 1, 2)

def evaluate(track, gt, detections, interval):
    seq = track["sequence"]
    tid = int(track["target_id"])
    cls = int(track["class_id"])
    first = int(track["start_frame"])
    last = int(track["end_frame"])

    coco_class = 2 if cls == 4 else 0
    candidates = detections.get((first, coco_class), [])
    target_gt = gt[(first, tid, cls)]

    # Ground truth selects the identity ONLY at initialization.
    box = max(candidates, key=lambda b: iou(b, target_gt)).copy()
    assert iou(box, target_gt) >= 0.5

    gray = read_frame(seq, first)
    pts = features(gray, box) if interval != 1 else None

    # Feature failure does not invalidate the initial YOLO detection.
    lost = False
    rows = []
    detections_used = 1
    matched_detections = 1

    for index, frame_id in enumerate(range(first, last+1)):
        if index > 0:
            current = read_frame(seq, frame_id)

            # Optical flow runs between detections, including
            # frames with scheduled YOLO corrections.
            if interval != 1 and not lost:
                moved, new_pts = propagate(gray, current, box, pts)
                if moved is None:
                    lost = True
                else:
                    box, pts = moved, new_pts

            if index % interval == 0:
                detections_used += 1
                candidate = match(
                    box,
                    detections.get((frame_id, coco_class), [])
                )

                if candidate is not None:
                    box = candidate
                    lost = False
                    matched_detections += 1
                    if interval != 1:
                        pts = features(current, box)
                elif interval == 1:
                    lost = True

            if interval != 1 and not lost:
                if pts is None or len(pts) < 12:
                    pts = features(current, box)

            gray = current

        truth = gt[(frame_id, tid, cls)]
        predicted = None if lost else box
        score = iou(predicted, truth)

        # Penalize missing predictions rather than excluding them.
        error = (
            float(np.linalg.norm(center(predicted)-center(truth)))
            if predicted is not None else float("nan")
        )

        rows.append({
            "sequence": seq,
            "target_id": tid,
            "class_id": cls,
            "run_id": int(track["run_id"]),
            "mode": "yolo_only" if interval == 1 else f"hybrid_{interval}",
            "frame": frame_id,
            "iou": round(score, 6),
            "center_error_px": round(error, 4),
            "lost": int(lost),
            "pred_x1": "" if predicted is None else round(float(predicted[0]), 3),
            "pred_y1": "" if predicted is None else round(float(predicted[1]), 3),
            "pred_x2": "" if predicted is None else round(float(predicted[2]), 3),
            "pred_y2": "" if predicted is None else round(float(predicted[3]), 3)
        })

    scores = np.array([r["iou"] for r in rows])
    valid_errors = [
        r["center_error_px"] for r in rows
        if np.isfinite(r["center_error_px"])
    ]

    summary = {
        "sequence": seq,
        "target_id": tid,
        "category": track["category"],
        "run_id": int(track["run_id"]),
        "mode": rows[0]["mode"],
        "frames": len(rows),
        "mean_iou": round(float(scores.mean()), 6),
        "success_05": round(float((scores >= 0.5).mean()), 6),
        "center_error_valid_px": (
            round(float(np.mean(valid_errors)), 4)
            if valid_errors else ""
        ),
        "lost_frames": sum(r["lost"] for r in rows),
        "yolo_scheduled_calls": detections_used,
        "yolo_matched_calls": matched_detections
    }
    return summary, rows

audit = [
    t for t in load_csv(BASE / "initialization_audit.csv")
    if int(t["initialization_success"]) == 1
]

if not audit:
    raise RuntimeError("No initialized tracks available")

# Spread pilot samples across the full eligible list.
if args.limit > 0 and args.limit < len(audit):
    indices = np.linspace(0, len(audit)-1, args.limit, dtype=int)
    selected = [audit[i] for i in indices]
else:
    selected = audit

suffix = f"pilot_{args.limit}" if args.limit > 0 else "full"
summary_path = OUT / f"{suffix}_summary.csv"
frames_path = OUT / f"{suffix}_frames.csv"

summary_columns = [
    "sequence", "target_id", "category", "run_id",
    "mode", "frames", "mean_iou", "success_05",
    "center_error_valid_px", "lost_frames",
    "yolo_scheduled_calls", "yolo_matched_calls"
]

frame_columns = [
    "sequence", "target_id", "class_id", "run_id",
    "mode", "frame", "iou", "center_error_px", "lost",
    "pred_x1", "pred_y1", "pred_x2", "pred_y2"
]

print(f"Selected tracks: {len(selected)}/{len(audit)}", flush=True)

current_sequence = None
gt = None
detections = None

with summary_path.open("w", newline="", encoding="utf-8") as sf, \
     frames_path.open("w", newline="", encoding="utf-8") as ff:

    summary_writer = csv.DictWriter(sf, fieldnames=summary_columns)
    frame_writer = csv.DictWriter(ff, fieldnames=frame_columns)
    summary_writer.writeheader()
    frame_writer.writeheader()

    for number, track in enumerate(selected, start=1):
        seq = track["sequence"]

        if seq != current_sequence:
            gt = load_gt(seq)
            detections = load_detections(seq)
            current_sequence = seq

        print(
            f"\n[{number}/{len(selected)}] {seq} "
            f"ID={track['target_id']} "
            f"class={track['category']} "
            f"frames={track['frames']}",
            flush=True
        )

        for interval in (1, 5, 10):
            summary, rows = evaluate(track, gt, detections, interval)
            summary_writer.writerow(summary)
            frame_writer.writerows(rows)

            sf.flush()
            ff.flush()

            print(
                f"  {summary['mode']:10s} "
                f"IoU={summary['mean_iou']:.3f} "
                f"Success={summary['success_05']:.3f} "
                f"Lost={summary['lost_frames']}",
                flush=True
            )

print("\nSaved:", summary_path)
print("Saved:", frames_path)