"""Shared-frame optical-flow evaluation over contiguous VisDrone trajectories.

Examples:
  python -u src/run_optical_flow_batch_fast.py --limit 10
  python -u src/run_optical_flow_batch_fast.py --limit 0

The evaluation intentionally does not use GT after first-frame initialization.
The Farneback flow is calculated once for each frame pair in a sequence and
shared by all active tracks and both Farneback variants.
"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

METHODS = ("lk", "lk_ransac", "farneback", "farneback_center")
FIELDS = (
    "sequence", "target_id", "class_id", "category", "run_id", "method",
    "frames", "mean_iou", "success_05", "center_error_valid_px",
    "lost_frames", "mean_processing_ms", "processing_fps",
)
FRAME_FIELDS = (
    "sequence", "target_id", "class_id", "run_id", "method", "frame",
    "iou", "center_error_px", "lost",
)


def load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_gt(path):
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 8:
                continue
            frame, target, cls = int(float(row[0])), int(float(row[1])), int(float(row[7]))
            x, y, w, h = map(float, row[2:6])
            if float(row[6]) > 0 and w > 0 and h > 0:
                result[(frame, target, cls)] = np.array([x, y, x + w, y + h], dtype=np.float64)
    return result


def iou(a, b):
    if a is None:
        return 0.0
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    ab = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = aa + ab - inter
    return float(inter / union) if union > 0 else 0.0


def center(box):
    return (box[:2] + box[2:]) / 2


def clamp_box(box, shape):
    h, w = shape
    result = np.asarray(box, dtype=np.float64).copy()
    if not np.all(np.isfinite(result)):
        return None
    result[[0, 2]] = np.clip(result[[0, 2]], 0, w - 1)
    result[[1, 3]] = np.clip(result[[1, 3]], 0, h - 1)
    if result[2] - result[0] < 5 or result[3] - result[1] < 5:
        return None
    return result


def get_points(gray, box):
    h, w = gray.shape
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    a, b = max(0, int(x1 + 0.1 * bw)), max(0, int(y1 + 0.1 * bh))
    c, d = min(w, int(x2 - 0.1 * bw)), min(h, int(y2 - 0.1 * bh))
    if c - a < 5 or d - b < 5:
        return None
    mask = np.zeros_like(gray, dtype=np.uint8)
    mask[b:d, a:c] = 255
    return cv2.goodFeaturesToTrack(gray, maxCorners=150, qualityLevel=0.01, minDistance=5, mask=mask)


def update_lk(prev, curr, box, points, ransac):
    if points is None or len(points) < 4:
        return None, None
    new, status, _ = cv2.calcOpticalFlowPyrLK(
        prev, curr, points, None, winSize=(21, 21), maxLevel=3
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
            old, updated, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )
        if matrix is None or inliers is None or int(inliers.sum()) < 4:
            return None, None
        scale = np.hypot(matrix[0, 0], matrix[1, 0])
        if not np.isfinite(scale) or not 0.85 <= scale <= 1.20:
            return None, None
        x1, y1, x2, y2 = box
        old_center = np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1.0])
        new_center = matrix @ old_center
        new_width = (x2 - x1) * scale
        new_height = (y2 - y1) * scale
        result = np.array([
            new_center[0] - new_width / 2, new_center[1] - new_height / 2,
            new_center[0] + new_width / 2, new_center[1] + new_height / 2,
        ])
        good = updated[inliers.ravel() == 1]
    else:
        displacement = np.median(updated - old, axis=0)
        result = box + np.array([
            displacement[0], displacement[1], displacement[0], displacement[1]
        ])
        good = updated
    result = clamp_box(result, curr.shape)
    if result is None:
        return None, None
    return result, good.reshape(-1, 1, 2)


def update_from_flow(flow, box, central, shape):
    h, w = shape
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if central:
        a, b = max(0, int(x1 + 0.2 * bw)), max(0, int(y1 + 0.2 * bh))
        c, d = min(w, int(x2 - 0.2 * bw)), min(h, int(y2 - 0.2 * bh))
    else:
        a, b = max(0, int(x1)), max(0, int(y1))
        c, d = min(w, int(x2)), min(h, int(y2))
    if c - a < 2 or d - b < 2:
        return None
    region = flow[b:d, a:c].reshape(-1, 2)
    if not len(region):
        return None
    displacement = np.median(region, axis=0) if central else np.mean(region, axis=0)
    return clamp_box(box + np.array([
        displacement[0], displacement[1], displacement[0], displacement[1]
    ]), shape)


class Tracker:
    def __init__(self, track, method, gt, first_gray):
        self.track = track
        self.method = method
        self.seq = track["sequence"]
        self.tid = int(track["target_id"])
        self.cls = int(track["class_id"])
        self.start = int(track["start_frame"])
        self.end = int(track["end_frame"])
        self.box = gt[(self.start, self.tid, self.cls)].copy()
        self.points = get_points(first_gray, self.box) if method.startswith("lk") else None
        self.lost = False
        self.rows = []
        self.track_step_ms = []
        self.shared_flow_ms = []

    def step(self, frame, prev, curr, flow, flow_ms):
        if frame > self.start:
            tic = time.perf_counter()
            if not self.lost:
                if self.method.startswith("lk"):
                    new_box, self.points = update_lk(
                        prev, curr, self.box, self.points, self.method == "lk_ransac"
                    )
                else:
                    new_box = update_from_flow(
                        flow, self.box, self.method == "farneback_center", curr.shape
                    )
                if new_box is None:
                    self.lost = True
                else:
                    self.box = new_box
                    if self.method.startswith("lk"):
                        if self.points is None or len(self.points) < 12:
                            refreshed = get_points(curr, self.box)
                            if refreshed is not None:
                                self.points = refreshed
            self.track_step_ms.append((time.perf_counter() - tic) * 1000.0)
            if not self.method.startswith("lk"):
                self.shared_flow_ms.append(flow_ms)

    def record(self, frame, gt):
        truth = gt[(frame, self.tid, self.cls)]
        predicted = None if self.lost else self.box
        score = iou(predicted, truth)
        error = float(np.linalg.norm(center(predicted) - center(truth))) if predicted is not None else float("nan")
        self.rows.append({
            "sequence": self.seq, "target_id": self.tid, "class_id": self.cls,
            "run_id": int(self.track["run_id"]), "method": self.method,
            "frame": frame, "iou": round(score, 6),
            "center_error_px": round(error, 4) if np.isfinite(error) else "",
            "lost": int(self.lost),
        })

    def summary(self):
        scores = np.array([r["iou"] for r in self.rows])
        errors = [float(r["center_error_px"]) for r in self.rows if r["center_error_px"] != ""]
        # Per-object CPU time is meaningful for LK. Dense-flow field time is
        # shared across all active objects and must NOT be charged per tracker.
        mean_ms = float(np.mean(self.track_step_ms)) if self.track_step_ms else 0.0
        return {
            "sequence": self.seq, "target_id": self.tid, "class_id": self.cls,
            "category": self.track["category"], "run_id": int(self.track["run_id"]),
            "method": self.method, "frames": len(self.rows),
            "mean_iou": round(float(scores.mean()), 6),
            "success_05": round(float((scores >= 0.5).mean()), 6),
            "center_error_valid_px": round(float(np.mean(errors)), 4) if errors else "",
            "lost_frames": sum(int(r["lost"]) for r in self.rows),
            "mean_processing_ms": round(mean_ms, 4),
            "processing_fps": round(1000 / mean_ms, 3) if mean_ms > 0 else 0,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10, help="0 = all eligible tracks")
    args = parser.parse_args()

    cv2.setRNGSeed(42)
    base = Path("results/batch_benchmark")
    dataset = Path("data/VisDrone2019-MOT-val")
    out = base / "optical_flow_results_half_remaining"
    out.mkdir(parents=True, exist_ok=True)
    tracks = load_csv(base / "eligible_tracks.csv")
    if args.limit > 0 and args.limit < len(tracks):
        indices = np.linspace(0, len(tracks)-1, args.limit, dtype=int)
        tracks = [tracks[i] for i in indices]
    suffix = f"pilot_{args.limit}" if args.limit > 0 else "full"
    summary_path = out / f"{suffix}_summary.csv"
    frames_path = out / f"{suffix}_frames.csv"
    timing_path = out / f"{suffix}_shared_flow_timing.csv"
    groups = defaultdict(list)
    for t in tracks:
        groups[t["sequence"]].append(t)

    print(f"Selected tracks: {len(tracks)}", flush=True)
    print("NOTE: Fast-mode Farneback processing_fps excludes shared dense-flow computation.", flush=True)

    with summary_path.open("w", newline="", encoding="utf-8") as sf, \
         frames_path.open("w", newline="", encoding="utf-8") as ff, \
         timing_path.open("w", newline="", encoding="utf-8") as tf:
        sw = csv.DictWriter(sf, fieldnames=FIELDS)
        fw = csv.DictWriter(ff, fieldnames=FRAME_FIELDS)
        tw = csv.DictWriter(tf, fieldnames=["sequence", "pairs_computed", "mean_flow_ms", "total_flow_seconds"])
        sw.writeheader(); fw.writeheader(); tw.writeheader()

        completed_file = (
            base / "optical_flow_results_half"
            / "full_shared_flow_timing.csv"
        )
        completed_scenes = {
            row["sequence"] for row in load_csv(completed_file)
        }

        for seq in sorted(groups):
            if seq in completed_scenes:
                print(f"SKIP completed scene: {seq}", flush=True)
                continue
            selected = groups[seq]
            gt = load_gt(dataset / "annotations" / f"{seq}.txt")
            start_map = defaultdict(list)
            end_map = defaultdict(list)
            for t in selected:
                start_map[int(t["start_frame"])].append(t)
                end_map[int(t["end_frame"])].append(t)
            lo = min(start_map)
            hi = max(end_map)
            active = []
            prev = None
            flow_times = []
            completed = 0
            print(f"\n{seq}: {len(selected)} tracks, frames {lo}-{hi}", flush=True)
            for frame in range(lo, hi + 1):
                img_path = dataset / "sequences" / seq / f"{frame:07d}.jpg"
                curr = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if curr is None:
                    raise RuntimeError(f"Cannot read {img_path}")

                # Only previously-active trackers advance across this pair.
                advancing = [t for t in active if frame > t.start]
                need_flow = any(not t.method.startswith("lk") and not t.lost for t in advancing)
                flow = None
                flow_ms = 0.0
                if need_flow:
                    tic = time.perf_counter()
                    small_prev = cv2.resize(
                        prev, None, fx=0.5, fy=0.5,
                        interpolation=cv2.INTER_AREA
                    )
                    small_curr = cv2.resize(
                        curr, None, fx=0.5, fy=0.5,
                        interpolation=cv2.INTER_AREA
                    )
                    small_flow = cv2.calcOpticalFlowFarneback(
                        small_prev, small_curr, None,
                        pyr_scale=0.5, levels=3,
                        winsize=15, iterations=3,
                        poly_n=5, poly_sigma=1.2, flags=0
                    )
                    flow = cv2.resize(
                        small_flow, (curr.shape[1], curr.shape[0]),
                        interpolation=cv2.INTER_LINEAR
                    ) * 2.0
                    flow_ms = (time.perf_counter() - tic) * 1000.0
                    flow_times.append(flow_ms)
                for tracker in advancing:
                    tracker.step(frame, prev, curr, flow, flow_ms)

                for track in start_map[frame]:
                    for method in METHODS:
                        active.append(Tracker(track, method, gt, curr))
                for tracker in active:
                    tracker.record(frame, gt)

                remaining = []
                for tracker in active:
                    if tracker.end == frame:
                        result = tracker.summary()
                        sw.writerow(result)
                        fw.writerows(tracker.rows)
                        completed += 1
                        print(
                            f"  {completed}/{len(selected) * len(METHODS)} "
                            f"ID={tracker.tid} {tracker.method:18s} "
                            f"IoU={result['mean_iou']:.3f} "
                            f"Success={result['success_05']:.3f} Lost={result['lost_frames']}",
                            flush=True
                        )
                    else:
                        remaining.append(tracker)
                active = remaining
                prev = curr
                if frame % 100 == 0:
                    print(f"  frame {frame}/{hi}", flush=True)
            tw.writerow({
                "sequence": seq, "pairs_computed": len(flow_times),
                "mean_flow_ms": round(float(np.mean(flow_times)), 4) if flow_times else 0,
                "total_flow_seconds": round(float(np.sum(flow_times) / 1000), 3),
            })
            sf.flush(); ff.flush(); tf.flush()
            if active:
                raise RuntimeError(f"Active trackers left in {seq}")
    print("\nSaved:", summary_path)
    print("Saved:", frames_path)
    print("Saved:", timing_path)


if __name__ == "__main__":
    main()
