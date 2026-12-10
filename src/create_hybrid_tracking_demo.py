"""Render exact YOLO-only / Hybrid-5 / Hybrid-10 benchmark predictions to MP4.

Reads previously saved results/batch_benchmark/hybrid_results/full_frames.csv.
Does NOT rerun YOLO and does NOT change tracking predictions.
The GT-following inset is visualization only; the original benchmark used GT
solely to select the initial detection and for subsequent evaluation.

Examples (from D:\\ml_optical_flow_coursework):
  python -u src/create_hybrid_tracking_demo.py --list-candidates
  python -u src/create_hybrid_tracking_demo.py
  python -u src/create_hybrid_tracking_demo.py --sequence uav0000086_00000_v --target-id 28
  python -u src/create_hybrid_tracking_demo.py --sequence ... --target-id 28 --run-id 1
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np

BASE = Path('results/batch_benchmark')
DATA = Path('data/VisDrone2019-MOT-val')
RESULTS = BASE / 'hybrid_results'
OUT = Path('results/tracking_demos')
MODES = ('yolo_only', 'hybrid_5', 'hybrid_10')
HEADERS = {'yolo_only': 'YOLO ONLY', 'hybrid_5': 'HYBRID-5', 'hybrid_10': 'HYBRID-10'}
COLORS = {'yolo_only': (255, 190, 65), 'hybrid_5': (45, 205, 95), 'hybrid_10': (75, 120, 255)}
GT_COLOR = (0, 230, 245)


def load_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def track_key(row):
    return (row['sequence'], str(int(row['target_id'])), str(int(row['run_id'])))


def full_rows():
    summary_path = RESULTS / 'full_summary.csv'
    frames_path = RESULTS / 'full_frames.csv'
    if not summary_path.is_file() or not frames_path.is_file():
        raise FileNotFoundError('Expected results/batch_benchmark/hybrid_results/full_summary.csv '
                                'and full_frames.csv. The 131-track benchmark must exist.')
    summaries = load_csv(summary_path)
    frames = load_csv(frames_path)
    return summaries, frames


def choose_track(summaries, seq, tid, run_id, show_candidates):
    by_key = defaultdict(dict)
    for row in summaries:
        if row['mode'] in MODES:
            by_key[track_key(row)][row['mode']] = row
    complete = {key: modes for key, modes in by_key.items() if all(m in modes for m in MODES)}
    if not complete:
        raise RuntimeError('No complete three-mode trajectories found.')

    scored = []
    for key, modes in complete.items():
        delta = float(modes['hybrid_5']['mean_iou']) - float(modes['yolo_only']['mean_iou'])
        delta10 = float(modes['hybrid_10']['mean_iou']) - float(modes['yolo_only']['mean_iou'])
        frames = int(modes['hybrid_5']['frames'])
        # Prefer legible videos long enough to show scheduled corrections.
        suitability = delta + 0.12 * max(delta10, 0) + (0.03 if frames >= 100 else -0.05)
        scored.append((suitability, delta, delta10, frames, key))
    scored.sort(reverse=True)

    if show_candidates:
        print('\nTOP HYBRID-5 IMPROVEMENTS (mean IoU):')
        for rank, (_, diff5, diff10, n, key) in enumerate(scored[:15], 1):
            modes = complete[key]
            print(f'{rank:2d}. {key[0]} ID={key[1]} run={key[2]} frames={n:3d} '
                  f'YOLO={float(modes["yolo_only"]["mean_iou"]):.3f} '
                  f'H5={float(modes["hybrid_5"]["mean_iou"]):.3f} '
                  f'H10={float(modes["hybrid_10"]["mean_iou"]):.3f} '
                  f'delta5={diff5:+.3f} delta10={diff10:+.3f}')
        return None, complete

    if seq is None and tid is None:
        return scored[0][-1], complete
    if seq is None or tid is None:
        raise ValueError('Specify both --sequence and --target-id, or neither.')
    matches = [key for key in complete if key[0] == seq and int(key[1]) == tid
               and (run_id is None or int(key[2]) == run_id)]
    if not matches:
        raise ValueError(f'Trajectory not present in the initialized 131-track benchmark: '
                         f'{seq} ID={tid} run={run_id}. Use --list-candidates.')
    if len(matches) > 1:
        raise ValueError(f'Multiple runs for this target: {matches}. Specify --run-id.')
    return matches[0], complete


def load_gt(sequence, tid, cls, wanted_frames):
    path = DATA / 'annotations' / f'{sequence}.txt'
    boxes = {}
    with path.open(newline='', encoding='utf-8-sig') as file:
        for row in csv.reader(file):
            if len(row) < 8:
                continue
            frame, object_id, category = int(float(row[0])), int(float(row[1])), int(float(row[7]))
            if frame not in wanted_frames or object_id != tid or category != cls:
                continue
            x, y, w, h = map(float, row[2:6])
            if float(row[6]) > 0 and w > 0 and h > 0:
                boxes[frame] = (x, y, x + w, y + h)
    missing = wanted_frames - set(boxes)
    if missing:
        raise RuntimeError(f'Missing GT for {len(missing)} frames, first={min(missing)}')
    return boxes


def pred_box(row):
    if not row or row.get('pred_x1', '') == '' or int(row['lost']) != 0:
        return None
    return tuple(float(row[k]) for k in ('pred_x1', 'pred_y1', 'pred_x2', 'pred_y2'))


def rect(image, box, color, thickness=2, dashed=False):
    if box is None:
        return
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, x2 = sorted((max(0, min(w - 1, x1)), max(0, min(w - 1, x2))))
    y1, y2 = sorted((max(0, min(h - 1, y1)), max(0, min(h - 1, y2))))
    if dashed:
        length, gap = 11, 6
        for x in range(x1, x2 + 1, length + gap):
            cv2.line(image, (x, y1), (min(x + length, x2), y1), color, thickness)
            cv2.line(image, (x, y2), (min(x + length, x2), y2), color, thickness)
        for y in range(y1, y2 + 1, length + gap):
            cv2.line(image, (x1, y), (x1, min(y + length, y2)), color, thickness)
            cv2.line(image, (x2, y), (x2, min(y + length, y2)), color, thickness)
    else:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)


def put(image, text, xy, scale=.54, color=(255, 255, 255), thick=1):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3,
                cv2.LINE_AA)
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def zoom_crop(image, gt_box, out_width, out_height, zoom=5):
    # The inset follows GT only for display, never to alter tracking predictions.
    h, w = image.shape[:2]
    cx, cy = (gt_box[0] + gt_box[2]) / 2, (gt_box[1] + gt_box[3]) / 2
    obj_w, obj_h = gt_box[2] - gt_box[0], gt_box[3] - gt_box[1]
    aspect = out_width / out_height
    crop_w = max(120.0, obj_w * zoom, obj_h * zoom * aspect)
    crop_h = crop_w / aspect
    if crop_h > h:
        crop_h = float(h)
        crop_w = crop_h * aspect
    if crop_w > w:
        crop_w = float(w)
        crop_h = crop_w / aspect
    x1 = max(0, min(int(round(cx - crop_w / 2)), max(0, w - int(round(crop_w)))))
    y1 = max(0, min(int(round(cy - crop_h / 2)), max(0, h - int(round(crop_h)))))
    x2 = min(w, x1 + max(1, int(round(crop_w))))
    y2 = min(h, y1 + max(1, int(round(crop_h))))
    crop = cv2.resize(image[y1:y2, x1:x2], (out_width, out_height), interpolation=cv2.INTER_LINEAR)
    sx, sy = out_width / (x2 - x1), out_height / (y2 - y1)
    def trans(box):
        if box is None:
            return None
        return ((box[0] - x1) * sx, (box[1] - y1) * sy,
                (box[2] - x1) * sx, (box[3] - y1) * sy)
    return crop, trans


def render_panel(image, gt, prediction, mode, frame_id, first, row, summary, panel_w, image_h, zoom_h):
    color = COLORS[mode]
    canvas = np.full((image_h + zoom_h + 88, panel_w, 3), (25, 30, 36), dtype=np.uint8)
    full = cv2.resize(image, (panel_w, image_h), interpolation=cv2.INTER_AREA)
    sy = image_h / image.shape[0]
    sx = panel_w / image.shape[1]
    def scale_box(box):
        return None if box is None else (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)
    rect(full, scale_box(gt), GT_COLOR, thickness=2, dashed=True)
    rect(full, scale_box(prediction), color, thickness=2)
    canvas[44:44+image_h] = full
    crop, transformed = zoom_crop(image, gt, panel_w, zoom_h)
    rect(crop, transformed(gt), GT_COLOR, thickness=2, dashed=True)
    rect(crop, transformed(prediction), color, thickness=3)
    canvas[44+image_h:44+image_h+zoom_h] = crop
    put(canvas, HEADERS[mode], (14, 29), .73, color, 2)
    scheduled = (frame_id - first) % (1 if mode == 'yolo_only' else (5 if mode == 'hybrid_5' else 10)) == 0
    status = 'YOLO CHECK' if scheduled else 'FLOW'
    if mode == 'yolo_only':
        status = 'YOLO EACH FRAME'
    iou_value = float(row['iou'])
    if int(row['lost']):
        status += ' | LOST'
    put(canvas, f'Frame {frame_id} | {status}', (12, image_h+zoom_h+68), .52, (245, 245, 245))
    put(canvas, f'IoU {iou_value:.3f} | mean {float(summary["mean_iou"]):.3f}',
        (12, image_h+zoom_h+85), .48, color)
    return canvas


def main():
    parser = argparse.ArgumentParser(description='Render cached hybrid tracking predictions into MP4.')
    parser.add_argument('--sequence', default=None)
    parser.add_argument('--target-id', type=int, default=None)
    parser.add_argument('--run-id', type=int, default=None)
    parser.add_argument('--list-candidates', action='store_true')
    parser.add_argument('--fps', type=float, default=15.0, help='MP4 playback rate, not processing FPS')
    parser.add_argument('--panel-width', type=int, default=600)
    args = parser.parse_args()

    cv2.setRNGSeed(42)
    summaries, frames = full_rows()
    key, complete = choose_track(summaries, args.sequence, args.target_id, args.run_id,
                                 args.list_candidates)
    if args.list_candidates:
        return
    sequence, target_id, run_id = key
    expected = complete[key]
    wanted = {mode: {} for mode in MODES}
    for row in frames:
        if track_key(row) == key and row['mode'] in MODES:
            frame_id = int(row['frame'])
            if frame_id in wanted[row['mode']]:
                raise RuntimeError(f'Duplicate {row["mode"]} frame {frame_id}')
            wanted[row['mode']][frame_id] = row
    ids = sorted(wanted[MODES[0]])
    expected_frames = int(expected[MODES[0]]['frames'])
    if len(ids) != expected_frames or ids != list(range(ids[0], ids[0] + len(ids))):
        raise RuntimeError('Missing/noncontiguous YOLO frames')
    for mode in MODES:
        if set(wanted[mode]) != set(ids):
            raise RuntimeError(f'Missing frames for {mode}')
        scores = [float(wanted[mode][i]['iou']) for i in ids]
        actual_mean = float(np.mean(scores))
        benchmark = float(expected[mode]['mean_iou'])
        if abs(actual_mean - benchmark) > 2e-5:
            raise RuntimeError(f'{mode} IoU mismatch: {actual_mean} vs {benchmark}')

    # Class ID is preserved in the benchmark frame records.
    cls = int(wanted[MODES[0]][ids[0]]['class_id'])
    gt = load_gt(sequence, int(target_id), cls, set(ids))
    img_path = DATA / 'sequences' / sequence / f'{ids[0]:07d}.jpg'
    check_img = cv2.imread(str(img_path))
    if check_img is None:
        raise RuntimeError(f'Cannot read {img_path}')
    panel_w = args.panel_width
    image_h = int(round(panel_w * check_img.shape[0] / check_img.shape[1]))
    zoom_h = int(round(panel_w * 0.57))
    h = image_h + zoom_h + 88
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f'hybrid_3modes_ZOOM_{sequence}_ID{target_id}_run{run_id}.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(dest), fourcc, args.fps, (panel_w * 3, h))
    if not writer.isOpened():
        raise RuntimeError('MP4 VideoWriter failed. Check OpenCV codec support.')

    print(f'Selected {sequence} ID={target_id} run={run_id}, frames {ids[0]}-{ids[-1]} '
          f'({len(ids)} frames), class={expected[MODES[0]]["category"]}', flush=True)
    print('Predictions: read from full_frames.csv (NO detector or tracker recomputation).', flush=True)
    print('Yellow dashed = GT, colored solid = prediction. Zoom follows GT ONLY for display.', flush=True)
    print('YOLO CHECK means scheduled detection; it does NOT guarantee a matched detection.', flush=True)
    try:
        for index, frame_id in enumerate(ids, 1):
            path = DATA / 'sequences' / sequence / f'{frame_id:07d}.jpg'
            image = cv2.imread(str(path))
            if image is None:
                raise RuntimeError(f'Cannot read {path}')
            panels = []
            for mode in MODES:
                row = wanted[mode][frame_id]
                panels.append(render_panel(image, gt[frame_id], pred_box(row), mode,
                                           frame_id, ids[0], row, expected[mode],
                                           panel_w, image_h, zoom_h))
            writer.write(np.hstack(panels))
            if index % 50 == 0 or index == len(ids):
                print(f'Rendered {index}/{len(ids)} frames', flush=True)
    finally:
        writer.release()

    print('\nBENCHMARK REPRODUCTION CHECK')
    for mode in MODES:
        actual = np.mean([float(wanted[mode][i]['iou']) for i in ids])
        ref = float(expected[mode]['mean_iou'])
        print(f'{HEADERS[mode]:13s} video={actual:.5f} batch={ref:.5f} diff={actual-ref:+.5f}')
    print(f'\nSaved MP4: {dest.resolve()}')
    print('MP4 FPS = playback speed; YOLO predictions are from prior GPU inference cache.')


if __name__ == '__main__':
    main()
