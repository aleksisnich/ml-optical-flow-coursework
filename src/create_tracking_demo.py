"""Four-panel VisDrone optical-flow tracking demo using original benchmark Tracker.

Place this file in D:\\ml_optical_flow_coursework\\src and run it from project root:
python -u .\\src\\create_tracking_demo.py --sequence uav0000339_00001_v --target-id 19
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from run_optical_flow_batch_half import METHODS, Tracker, iou, load_csv, load_gt

LABELS = {
    "lk": "Lucas-Kanade",
    "lk_ransac": "LK + RANSAC",
    "farneback": "Farneback half",
    "farneback_center": "Farneback center half",
}
PANEL_W, PANEL_H = 640, 392
IMAGE_H = 336
PRED_COLOR = (70, 235, 90)  # green, OpenCV BGR
GT_COLOR = (30, 200, 255)  # yellow-orange, OpenCV BGR


def select_track(rows, sequence, target_id, run_id):
    matches = [r for r in rows if r["sequence"] == sequence and int(r["target_id"]) == target_id]
    if run_id is not None:
        matches = [r for r in matches if int(r["run_id"]) == run_id]
    if not matches:
        raise ValueError(f"Not found: sequence={sequence}, target_id={target_id}, run_id={run_id}")
    if len(matches) > 1:
        variants = [(r["run_id"], r["class_id"], r["start_frame"], r["end_frame"]) for r in matches]
        raise ValueError(f"Several track runs found. Supply --run-id. Choices: {variants}")
    return matches[0]


def letterbox(image, target_w=PANEL_W, target_h=IMAGE_H):
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    background = np.full((target_h, target_w, 3), (22, 29, 37), np.uint8)
    left, top = (target_w - new_w) // 2, (target_h - new_h) // 2
    background[top:top+new_h, left:left+new_w] = resized
    return background, (scale, left, top)


def scaled_rect(box, transform):
    scale, left, top = transform
    x1, y1, x2, y2 = [float(v) for v in box]
    return (round(x1 * scale + left), round(y1 * scale + top)), (round(x2 * scale + left), round(y2 * scale + top))


def dashed_rect(image, box, transform, color, line_length=11, gap=7, thickness=2):
    p1, p2 = scaled_rect(box, transform)
    x1, y1 = p1; x2, y2 = p2
    for xa, ya, xb, yb in ((x1, y1, x2, y1), (x1, y2, x2, y2),
                            (x1, y1, x1, y2), (x2, y1, x2, y2)):
        length = max(abs(xb - xa), abs(yb - ya))
        if not length:
            continue
        for offset in range(0, length, line_length + gap):
            end = min(offset + line_length, length)
            a = (round(xa + (xb - xa) * offset / length), round(ya + (yb - ya) * offset / length))
            b = (round(xa + (xb - xa) * end / length), round(ya + (yb - ya) * end / length))
            cv2.line(image, a, b, color, thickness, cv2.LINE_AA)


def render_panel(image, truth, tracker, method, frame):
    pane = np.full((PANEL_H, PANEL_W, 3), (22, 29, 37), np.uint8)
    view, transform = letterbox(image)
    dashed_rect(view, truth, transform, GT_COLOR)
    pred = None if tracker.lost else tracker.box
    if pred is not None:
        p1, p2 = scaled_rect(pred, transform)
        cv2.rectangle(view, p1, p2, PRED_COLOR, 2, cv2.LINE_AA)
    pane[40:40 + IMAGE_H] = view
    cv2.putText(pane, LABELS[method], (14, 28), cv2.FONT_HERSHEY_SIMPLEX, .68,
                (247, 248, 249), 2, cv2.LINE_AA)
    score = iou(pred, truth)
    avg = float(np.mean([r["iou"] for r in tracker.rows]))
    status = "LOST" if tracker.lost else "TRACKING"
    cv2.putText(pane, f"IoU {score:.3f}  mean {avg:.3f}  {status}", (14, PANEL_H-6),
                cv2.FONT_HERSHEY_SIMPLEX, .50, (242, 242, 242), 1, cv2.LINE_AA)
    return pane


def make_flow(prev, curr):
    # Identical Farneback half-resolution pipeline to the batch benchmark.
    small_prev = cv2.resize(prev, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    small_curr = cv2.resize(curr, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    small_flow = cv2.calcOpticalFlowFarneback(
        small_prev, small_curr, None,
        pyr_scale=.5, levels=3, winsize=15, iterations=3,
        poly_n=5, poly_sigma=1.2, flags=0,
    )
    return cv2.resize(small_flow, (curr.shape[1], curr.shape[0]),
                      interpolation=cv2.INTER_LINEAR) * 2.0


def main():
    p = argparse.ArgumentParser(description="VisDrone 4-method synchronous tracking MP4")
    p.add_argument("--sequence", default="uav0000339_00001_v")
    p.add_argument("--target-id", type=int, default=19)
    p.add_argument("--run-id", type=int, default=None)
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    cv2.setRNGSeed(42)
    base = Path("results/batch_benchmark")
    dataset = Path("data/VisDrone2019-MOT-val")
    track = select_track(load_csv(base / "eligible_tracks.csv"),
                         args.sequence, args.target_id, args.run_id)
    start, end = int(track["start_frame"]), int(track["end_frame"])
    gt = load_gt(dataset / "annotations" / f"{args.sequence}.txt")
    out = args.output or Path("results/tracking_demos") / (
        f"flow_4methods_{args.sequence}_ID{args.target_id}_run{track['run_id']}.mp4"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Scene={args.sequence} ID={args.target_id} class={track['category']} "
          f"run={track['run_id']} frames={start}-{end}", flush=True)

    # Opening video before computing lets us fail promptly if this OpenCV build
    # cannot write MP4 with codec mp4v.
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (PANEL_W * 2, PANEL_H * 2 + 46))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open MP4 VideoWriter for {out}; check OpenCV codec support")
    trackers = {}
    prev = None
    try:
        for frame in range(start, end + 1):
            path = dataset / "sequences" / args.sequence / f"{frame:07d}.jpg"
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Cannot read image: {path}")
            curr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if curr is None:
                raise RuntimeError(f"Cannot read grayscale image: {path}")
            if prev is None:
                trackers = {m: Tracker(track, m, gt, curr) for m in METHODS}
            else:
                need_flow = any(not trackers[m].lost for m in ("farneback", "farneback_center"))
                flow = make_flow(prev, curr) if need_flow else None
                for method in METHODS:
                    trackers[method].step(frame, prev, curr, flow, 0.0)
            for method in METHODS:
                trackers[method].record(frame, gt)
            truth = gt[(frame, int(track["target_id"]), int(track["class_id"]))]
            panels = [render_panel(image, truth, trackers[m], m, frame) for m in METHODS]
            screen = np.full((PANEL_H * 2 + 46, PANEL_W * 2, 3), (12, 19, 26), np.uint8)
            screen[:PANEL_H, :PANEL_W] = panels[0]
            screen[:PANEL_H, PANEL_W:] = panels[1]
            screen[PANEL_H:PANEL_H*2, :PANEL_W] = panels[2]
            screen[PANEL_H:PANEL_H*2, PANEL_W:] = panels[3]
            caption = (f"Scene: {args.sequence}  |  Target ID: {args.target_id}  |  "
                       f"Frame: {frame}/{end}  |  Dashed: ground truth  |  Green: prediction")
            cv2.putText(screen, caption, (16, PANEL_H * 2 + 28),
                        cv2.FONT_HERSHEY_SIMPLEX, .53, (230, 230, 230), 1, cv2.LINE_AA)
            writer.write(screen)
            if (frame - start + 1) % 50 == 0:
                print(f"Rendered {frame-start+1}/{end-start+1} frames", flush=True)
            prev = curr
    finally:
        writer.release()

    print("\nBENCHMARK REPRODUCTION CHECK")
    reference = base / "optical_flow_results_final" / "full_summary.csv"
    comparison = {}
    if reference.exists():
        with reference.open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if (r["sequence"] == args.sequence and
                    int(r["target_id"]) == args.target_id and
                    int(r["class_id"]) == int(track["class_id"]) and
                    int(r["run_id"]) == int(track["run_id"])):
                    comparison[r["method"]] = float(r["mean_iou"])
    for method in METHODS:
        result = trackers[method].summary()
        original = comparison.get(method)
        diff_msg = f" vs batch={original:.5f}; diff={result['mean_iou']-original:+.5f}" if original is not None else " (batch result not found)"
        print(f"{LABELS[method]:24s} demo mean IoU={result['mean_iou']:.5f}{diff_msg}")
    print(f"\nSaved MP4: {out.resolve()}")
    print("Note: MP4 fps is playback speed, not algorithm processing FPS.")


if __name__ == "__main__":
    main()
