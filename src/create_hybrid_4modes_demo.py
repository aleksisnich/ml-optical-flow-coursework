"""Render four tracking baselines from already computed VisDrone CSV results.

Run from the project root:
 python -u src/create_hybrid_4modes_demo.py --sequence uav0000339_00001_v --target-id 19
No YOLO inference/tracking is performed; 2x2 MP4 with GT-following display crop.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

import create_hybrid_tracking_demo as v

FLOW_MODE = 'yolo_init_flow_only'
MODES = (FLOW_MODE, 'hybrid_10', 'hybrid_5', 'yolo_only')
NAMES = {
    FLOW_MODE: 'YOLO INIT + FLOW',
    'hybrid_10': 'HYBRID-10',
    'hybrid_5': 'HYBRID-5',
    'yolo_only': 'YOLO EVERY FRAME',
}
COLORS = {
    FLOW_MODE: (225, 175, 225),
    'hybrid_10': (75, 120, 255),
    'hybrid_5': (45, 205, 95),
    'yolo_only': (255, 190, 65),
}
BASE = Path('results/batch_benchmark/hybrid_results')
DATA = Path('data/VisDrone2019-MOT-val')
OUTPUT = Path('results/tracking_demos')


def load_rows(path):
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}. Run the complete 131-track benchmark first.')
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def ident(row):
    return row['sequence'], int(row['target_id']), int(row['run_id'])


def render(image, gt_box, box, mode, frame, start, record, summary, width, full_h, zoom_h):
    color = COLORS[mode]
    canvas = np.full((full_h + zoom_h + 110, width, 3), (25, 30, 36), dtype=np.uint8)
    resized = cv2.resize(image, (width, full_h), interpolation=cv2.INTER_AREA)
    sx, sy = width / image.shape[1], full_h / image.shape[0]

    def scaled(b):
        return None if b is None else (b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy)

    v.rect(resized, scaled(gt_box), v.GT_COLOR, 2, dashed=True)
    v.rect(resized, scaled(box), color, 3)
    canvas[46:46+full_h] = resized
    crop, transformed = v.zoom_crop(image, gt_box, width, zoom_h)
    v.rect(crop, transformed(gt_box), v.GT_COLOR, 2, dashed=True)
    v.rect(crop, transformed(box), color, 3)
    canvas[46+full_h:46+full_h+zoom_h] = crop
    v.put(canvas, NAMES[mode], (15, 32), .81, color, 2)
    offset = frame-start
    if mode == FLOW_MODE:
        status = 'INITIAL YOLO' if offset == 0 else 'FLOW ONLY (NO YOLO)'
    elif mode == 'yolo_only':
        status = 'YOLO EVERY FRAME'
    else:
        step = 5 if mode == 'hybrid_5' else 10
        status = 'YOLO CHECK (scheduled)' if offset % step == 0 else 'FLOW'
    if int(record['lost']):
        status += ' | LOST'
    y = 46 + full_h + zoom_h
    v.put(canvas, f'Frame {frame}  |  {status}', (15, y+28), .59)
    v.put(canvas, f'IoU {float(record["iou"]):.3f}  |  mean IoU {float(summary["mean_iou"]):.3f}',
          (15, y+60), .68, color, 2)
    return canvas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sequence', default='uav0000339_00001_v')
    p.add_argument('--target-id', type=int, default=19)
    p.add_argument('--run-id', type=int, default=1)
    p.add_argument('--fps', type=float, default=15)
    p.add_argument('--panel-width', type=int, default=600)
    args = p.parse_args()
    if args.fps <= 0 or args.panel_width < 300:
        p.error('fps must be positive, panel-width must be >=300')
    chosen = args.sequence, args.target_id, args.run_id

    summaries = load_rows(BASE/'full_summary.csv') + load_rows(BASE/'full_yolo_init_flow_summary.csv')
    frame_rows = load_rows(BASE/'full_frames.csv') + load_rows(BASE/'full_yolo_init_flow_frames.csv')
    expected = {}
    for r in summaries:
        if ident(r) == chosen and r['mode'] in MODES:
            if r['mode'] in expected:
                raise RuntimeError(f'Duplicate summary for {r["mode"]}')
            expected[r['mode']] = r
    missing = set(MODES)-set(expected)
    if missing:
        raise RuntimeError(f'Missing modes {missing} for {chosen}')

    records = {m: {} for m in MODES}
    for r in frame_rows:
        if ident(r) == chosen and r['mode'] in MODES:
            mode, frame = r['mode'], int(r['frame'])
            if frame in records[mode]:
                raise RuntimeError(f'Duplicate frame: {mode} {frame}')
            records[mode][frame] = r
    frames = sorted(records[FLOW_MODE])
    if not frames or frames != list(range(frames[0], frames[-1]+1)):
        raise RuntimeError('Flow-only frames missing or noncontiguous')
    for mode in MODES:
        if sorted(records[mode]) != frames or len(frames) != int(expected[mode]['frames']):
            raise RuntimeError(f'Frame alignment mismatch: {mode}')
        actual = np.mean([float(records[mode][fr]['iou']) for fr in frames])
        reference = float(expected[mode]['mean_iou'])
        if abs(actual - reference) > 2e-5:
            raise RuntimeError(f'Mean IoU mismatch for {mode}: {actual} vs {reference}')
    cls = int(records[FLOW_MODE][frames[0]]['class_id'])
    gt = v.load_gt(args.sequence, args.target_id, cls, set(frames))
    first_image_path = DATA/'sequences'/args.sequence/f'{frames[0]:07d}.jpg'
    first_image = cv2.imread(str(first_image_path))
    if first_image is None:
        raise FileNotFoundError(first_image_path)
    width = args.panel_width
    full_h = int(round(width * first_image.shape[0] / first_image.shape[1]))
    zoom_h = int(round(width*.57))
    panel_h = full_h + zoom_h + 110
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT/f'hybrid_4modes_ZOOM_{args.sequence}_ID{args.target_id}_run{args.run_id}.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (width*2, panel_h*2))
    if not writer.isOpened():
        raise RuntimeError('Could not open MP4 VideoWriter')
    print(f'Selected {chosen}, {len(frames)} frames {frames[0]}-{frames[-1]}', flush=True)
    print('All predictions are from existing CSV files. No retracking or YOLO inference.', flush=True)
    print('Dashed yellow=ground truth; solid colored=prediction; zoom follows GT for display only.', flush=True)
    try:
        for k, frame in enumerate(frames, 1):
            img_path = DATA/'sequences'/args.sequence/f'{frame:07d}.jpg'
            image = cv2.imread(str(img_path))
            if image is None:
                raise FileNotFoundError(img_path)
            panels = [render(image, gt[frame], v.pred_box(records[m][frame]), m, frame, frames[0],
                             records[m][frame], expected[m], width, full_h, zoom_h) for m in MODES]
            combined = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
            writer.write(combined)
            if k%50==0 or k==len(frames):
                print(f'Rendered {k}/{len(frames)} frames', flush=True)
    finally:
        writer.release()

    print('\nBENCHMARK REPRODUCTION CHECK')
    for mode in MODES:
        val = float(np.mean([float(records[mode][fr]['iou']) for fr in frames]))
        ref = float(expected[mode]['mean_iou'])
        print(f'{NAMES[mode]:19s} video={val:.5f} batch={ref:.5f} diff={val-ref:+.5f}')
    print(f'\nSaved MP4: {path.resolve()}')
    print('Playback FPS is NOT inference/tracking processing FPS.')


if __name__ == '__main__':
    main()
