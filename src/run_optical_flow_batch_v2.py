import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=10)
args = parser.parse_args()

cv2.setRNGSeed(42)

DATA = Path("data/VisDrone2019-MOT-val")
BASE = Path("results/batch_benchmark")
OUT = BASE / "optical_flow_results_v2"
OUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    "lk",
    "lk_ransac",
    "farneback",
    "farneback_center"
]

def load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def read_gray(seq, frame):
    path = DATA / "sequences" / seq / f"{frame:07d}.jpg"
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Cannot read {path}")
    return img

def load_gt(seq):
    result = {}
    path = DATA / "annotations" / f"{seq}.txt"
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 8:
                continue

            fr = int(float(row[0]))
            tid = int(float(row[1]))
            cls = int(float(row[7]))
            x, y, w, h = map(float, row[2:6])

            if float(row[6]) <= 0 or w <= 0 or h <= 0:
                continue

            result[(fr, tid, cls)] = np.array(
                [x, y, x + w, y + h], dtype=np.float64
            )
    return result

def iou(a, b):
    if a is None:
        return 0.0

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2-x1) * max(0, y2-y1)
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    ab = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = aa + ab - inter

    return inter / union if union > 0 else 0.0

def center(box):
    return (box[:2] + box[2:]) / 2

def clamp_box(box, shape):
    h, w = shape
    result = np.asarray(box, dtype=np.float64).copy()

    if not np.all(np.isfinite(result)):
        return None

    result[[0, 2]] = np.clip(result[[0, 2]], 0, w-1)
    result[[1, 3]] = np.clip(result[[1, 3]], 0, h-1)

    if result[2]-result[0] < 5:
        return None
    if result[3]-result[1] < 5:
        return None

    return result

def get_points(gray, box):
    h, w = gray.shape
    x1, y1, x2, y2 = box
    bw, bh = x2-x1, y2-y1

    a = max(0, int(x1 + 0.1*bw))
    b = max(0, int(y1 + 0.1*bh))
    c = min(w, int(x2 - 0.1*bw))
    d = min(h, int(y2 - 0.1*bh))

    if c-a < 5 or d-b < 5:
        return None

    mask = np.zeros_like(gray, dtype=np.uint8)
    mask[b:d, a:c] = 255

    return cv2.goodFeaturesToTrack(
        gray,
        maxCorners=150,
        qualityLevel=0.01,
        minDistance=5,
        mask=mask
    )

def update_lk(prev, curr, box, points, ransac):
    if points is None or len(points) < 4:
        return None, None

    new, status, _ = cv2.calcOpticalFlowPyrLK(
        prev, curr, points, None,
        winSize=(21, 21),
        maxLevel=3
    )

    if new is None or status is None:
        return None, None

    keep = status.ravel() == 1
    old = points[keep].reshape(-1, 2)
    updated = new[keep].reshape(-1, 2)

    if len(old) < 4:
        return None, None

    if ransac:
        matrix, inliers = cv2.estimateAffinePartial2D(
            old, updated,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0
        )

        if matrix is None or inliers is None:
            return None, None

        if int(inliers.sum()) < 4:
            return None, None

        scale = np.hypot(matrix[0, 0], matrix[1, 0])

        if not np.isfinite(scale):
            return None, None
        if not 0.85 <= scale <= 1.20:
            return None, None

        x1, y1, x2, y2 = box

        old_center = np.array([
            (x1 + x2) / 2,
            (y1 + y2) / 2,
            1.0
        ])

        new_center = matrix @ old_center

        new_width = (x2 - x1) * scale
        new_height = (y2 - y1) * scale

        result = np.array([
            new_center[0] - new_width / 2,
            new_center[1] - new_height / 2,
            new_center[0] + new_width / 2,
            new_center[1] + new_height / 2
        ])

        good = updated[inliers.ravel() == 1]

    else:
        displacement = np.median(updated-old, axis=0)

        result = box + np.array([
            displacement[0],
            displacement[1],
            displacement[0],
            displacement[1]
        ])

        good = updated

    result = clamp_box(result, curr.shape)

    if result is None:
        return None, None

    return result, good.reshape(-1, 1, 2)

def update_farneback(prev, curr, box, central):
    flow = cv2.calcOpticalFlowFarneback(
        prev, curr, None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )

    h, w = curr.shape
    x1, y1, x2, y2 = box
    bw, bh = x2-x1, y2-y1

    if central:
        # Central 60% of the current bounding box.
        a = max(0, int(x1 + 0.2*bw))
        b = max(0, int(y1 + 0.2*bh))
        c = min(w, int(x2 - 0.2*bw))
        d = min(h, int(y2 - 0.2*bh))
    else:
        a = max(0, int(x1))
        b = max(0, int(y1))
        c = min(w, int(x2))
        d = min(h, int(y2))

    if c-a < 2 or d-b < 2:
        return None

    region = flow[b:d, a:c].reshape(-1, 2)

    if len(region) == 0:
        return None

    if central:
        displacement = np.median(region, axis=0)
    else:
        displacement = np.mean(region, axis=0)

    result = box + np.array([
        displacement[0],
        displacement[1],
        displacement[0],
        displacement[1]
    ])

    return clamp_box(result, curr.shape)

def evaluate(track, gt, method):
    seq = track["sequence"]
    tid = int(track["target_id"])
    cls = int(track["class_id"])
    start = int(track["start_frame"])
    end = int(track["end_frame"])

    first_key = (start, tid, cls)
    if first_key not in gt:
        raise RuntimeError(f"Missing GT: {seq}, ID={tid}")

    box = gt[first_key].copy()
    prev = read_gray(seq, start)

    if method.startswith("lk"):
        points = get_points(prev, box)
    else:
        points = None

    lost = False
    rows = []
    processing_times = []

    for fr in range(start, end+1):
        truth = gt.get((fr, tid, cls))

        if truth is None:
            raise RuntimeError(
                f"Missing GT: {seq}, ID={tid}, frame={fr}"
            )

        if fr > start:
            curr = read_gray(seq, fr)

            tic = time.perf_counter()

            if not lost:
                if method == "lk":
                    new_box, points = update_lk(
                        prev, curr, box, points, False
                    )

                elif method == "lk_ransac":
                    new_box, points = update_lk(
                        prev, curr, box, points, True
                    )

                elif method == "farneback":
                    new_box = update_farneback(
                        prev, curr, box, False
                    )

                else:
                    new_box = update_farneback(
                        prev, curr, box, True
                    )

                if new_box is None:
                    lost = True
                else:
                    box = new_box

                    if method.startswith("lk"):
                        if points is None or len(points) < 12:
                            refreshed = get_points(curr, box)
                            if refreshed is not None:
                                points = refreshed

            processing_times.append(
                (time.perf_counter()-tic)*1000.0
            )
            prev = curr

        prediction = None if lost else box
        score = iou(prediction, truth)

        if prediction is None:
            error = float("nan")
        else:
            error = float(np.linalg.norm(
                center(prediction)-center(truth)
            ))

        rows.append({
            "sequence": seq,
            "target_id": tid,
            "class_id": cls,
            "run_id": int(track["run_id"]),
            "method": method,
            "frame": fr,
            "iou": round(score, 6),
            "center_error_px": (
                round(error, 4)
                if np.isfinite(error) else ""
            ),
            "lost": int(lost)
        })

    scores = np.array([r["iou"] for r in rows])
    errors = [
        float(r["center_error_px"])
        for r in rows if r["center_error_px"] != ""
    ]

    summary = {
        "sequence": seq,
        "target_id": tid,
        "class_id": cls,
        "category": track["category"],
        "run_id": int(track["run_id"]),
        "method": method,
        "frames": len(rows),
        "mean_iou": round(float(scores.mean()), 6),
        "success_05": round(float((scores >= 0.5).mean()), 6),
        "center_error_valid_px": (
            round(float(np.mean(errors)), 4)
            if errors else ""
        ),
        "lost_frames": sum(int(r["lost"]) for r in rows),
        "mean_processing_ms": round(
            float(np.mean(processing_times)), 4
        ),
        "processing_fps": round(
            1000.0 / float(np.mean(processing_times)), 3
        ) if np.mean(processing_times) > 0 else 0
    }

    return summary, rows

tracks = load_csv(BASE / "eligible_tracks.csv")

if args.limit > 0 and args.limit < len(tracks):
    indices = np.linspace(
        0, len(tracks)-1, args.limit, dtype=int
    )
    selected = [tracks[i] for i in indices]
else:
    selected = tracks

suffix = (
    f"pilot_{args.limit}"
    if args.limit > 0 else "full"
)

summary_path = OUT / f"{suffix}_summary.csv"
frames_path = OUT / f"{suffix}_frames.csv"

summary_fields = [
    "sequence", "target_id", "class_id", "category",
    "run_id", "method", "frames",
    "mean_iou", "success_05",
    "center_error_valid_px",
    "lost_frames", "mean_processing_ms",
    "processing_fps"
]

frame_fields = [
    "sequence", "target_id", "class_id",
    "run_id", "method", "frame",
    "iou", "center_error_px", "lost"
]

print(
    f"Selected tracks: {len(selected)}/{len(tracks)}",
    flush=True
)

current_seq = None
gt = None

with summary_path.open(
    "w", newline="", encoding="utf-8"
) as sf, frames_path.open(
    "w", newline="", encoding="utf-8"
) as ff:

    summary_writer = csv.DictWriter(
        sf, fieldnames=summary_fields
    )
    frame_writer = csv.DictWriter(
        ff, fieldnames=frame_fields
    )

    summary_writer.writeheader()
    frame_writer.writeheader()

    for index, track in enumerate(selected, start=1):
        seq = track["sequence"]

        if seq != current_seq:
            gt = load_gt(seq)
            current_seq = seq

        print(
            f"\n[{index}/{len(selected)}] "
            f"{seq} ID={track['target_id']} "
            f"class={track['category']} "
            f"frames={track['frames']}",
            flush=True
        )

        for method in METHODS:
            summary, rows = evaluate(
                track, gt, method
            )

            summary_writer.writerow(summary)
            frame_writer.writerows(rows)

            sf.flush()
            ff.flush()

            print(
                f"  {method:18s} "
                f"IoU={summary['mean_iou']:.3f} "
                f"Success={summary['success_05']:.3f} "
                f"Lost={summary['lost_frames']} "
                f"FPS={summary['processing_fps']:.1f}",
                flush=True
            )

print("\nSaved:", summary_path)
print("Saved:", frames_path)