"""One initial cached YOLO detection, then the original hybrid LK+RANSAC
without further YOLO calls. Uses functions extracted from the original
src/run_batch_benchmark.py to avoid silently changing the tested algorithm.

Examples (run from project root):
  python -u src/run_yolo_init_flow_baseline.py --limit 10
  python -u src/run_yolo_init_flow_baseline.py --limit 0
  python -u src/run_yolo_init_flow_baseline.py --list-balanced
"""
import argparse
import ast
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

BASE = Path('results/batch_benchmark')
DATA = Path('data/VisDrone2019-MOT-val')
OUT = BASE / 'hybrid_results'
SOURCE = Path('src/run_batch_benchmark.py')
FUNCTION_NAMES = {
    'load_csv', 'iou', 'center', 'read_frame', 'load_gt',
    'load_detections', 'match', 'features', 'propagate', 'evaluate',
}
FLOW_ONLY_INTERVAL = 1_000_000_000


def load_original_functions():
    if not SOURCE.is_file():
        raise FileNotFoundError(f'Missing original code: {SOURCE}')
    tree = ast.parse(SOURCE.read_text(encoding='utf-8-sig'), filename=str(SOURCE))
    body = [node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in FUNCTION_NAMES]
    actual = {node.name for node in body}
    if actual != FUNCTION_NAMES:
        raise RuntimeError(f'Original algorithm changed. Missing functions: {FUNCTION_NAMES - actual}')
    ns = {'cv2': cv2, 'np': np, 'csv': csv, 'defaultdict': defaultdict,
          'BASE': BASE, 'DATA': DATA}
    code = compile(ast.Module(body=body, type_ignores=[]), str(SOURCE), 'exec')
    exec(code, ns)
    return ns


def load_summary_index(path):
    if not path.is_file():
        return {}
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = csv.DictReader(f)
        return {(r['sequence'], int(r['target_id']), int(r['run_id']), r['mode']): r
                for r in rows}


def choose_tracks(rows, limit):
    if limit > 0 and limit < len(rows):
        indices = np.linspace(0, len(rows) - 1, limit, dtype=int)
        return [rows[int(i)] for i in indices]
    return rows


def list_balanced(audit, original):
    options = []
    for t in audit:
        key = (t['sequence'], int(t['target_id']), int(t['run_id']))
        a, b, c = [original.get(key + (m,)) for m in ('yolo_only', 'hybrid_5', 'hybrid_10')]
        if any(x is None for x in (a, b, c)):
            continue
        y, h5, h10 = [float(x['mean_iou']) for x in (a, b, c)]
        # Reasonably performing detector and hybrids, rather than only failure cases.
        if y >= .35 and h5 >= .45 and h10 >= .45:
            options.append((abs(h5 - y) + abs(h10 - y), -y, key, y, h5, h10))
    options.sort()
    print('\nBALANCED EXAMPLES (YOLO-only >= 0.35 and both hybrids >= 0.45)')
    for i, (_, _, k, y, h5, h10) in enumerate(options[:20], 1):
        print(f'{i:2d}. {k[0]} ID={k[1]} run={k[2]}  '
              f'YOLO={y:.3f} H5={h5:.3f} H10={h10:.3f}')
    if not options:
        print('No cases matched thresholds. Adjust filters after inspection.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=10,
                        help='Number of evenly sampled tracks; 0 = all 131 initialized tracks')
    parser.add_argument('--list-balanced', action='store_true',
                        help='List less cherry-picked video examples from existing results')
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    original = load_summary_index(OUT / 'full_summary.csv')
    ns = load_original_functions()
    audit = [r for r in ns['load_csv'](BASE / 'initialization_audit.csv')
             if int(r['initialization_success']) == 1]
    if not audit:
        raise RuntimeError('No initialized tracks in initialization_audit.csv')

    if args.list_balanced:
        list_balanced(audit, original)
        return

    cv2.setRNGSeed(42)
    selected = choose_tracks(audit, args.limit)
    suffix = f'pilot_{args.limit}' if args.limit > 0 else 'full'
    summary_path = OUT / f'{suffix}_yolo_init_flow_summary.csv'
    frames_path = OUT / f'{suffix}_yolo_init_flow_frames.csv'
    summary_columns = [
        'sequence', 'target_id', 'category', 'run_id', 'mode', 'frames',
        'mean_iou', 'success_05', 'center_error_valid_px', 'lost_frames',
        'yolo_scheduled_calls', 'yolo_matched_calls',
    ]
    frame_columns = [
        'sequence', 'target_id', 'class_id', 'run_id', 'mode', 'frame',
        'iou', 'center_error_px', 'lost',
        'pred_x1', 'pred_y1', 'pred_x2', 'pred_y2',
    ]
    results = []
    active_seq = None
    gt = det = None
    with summary_path.open('w', newline='', encoding='utf-8') as sf, \
         frames_path.open('w', newline='', encoding='utf-8') as ff:
        sw = csv.DictWriter(sf, fieldnames=summary_columns)
        fw = csv.DictWriter(ff, fieldnames=frame_columns)
        sw.writeheader(); fw.writeheader()
        for i, t in enumerate(selected, 1):
            seq = t['sequence']
            if seq != active_seq:
                gt = ns['load_gt'](seq)
                det = ns['load_detections'](seq)
                active_seq = seq
            first = int(t['start_frame']); last = int(t['end_frame'])
            if last - first + 1 >= FLOW_ONLY_INTERVAL:
                raise ValueError('Track too long for flow-only interval sentinel')
            result, frame_rows = ns['evaluate'](t, gt, det, FLOW_ONLY_INTERVAL)
            if result['yolo_scheduled_calls'] != 1 or result['yolo_matched_calls'] != 1:
                raise AssertionError('Expected exactly one initial YOLO lookup')
            result['mode'] = 'yolo_init_flow_only'
            for row in frame_rows:
                row['mode'] = 'yolo_init_flow_only'
            sw.writerow(result)
            fw.writerows(frame_rows)
            sf.flush(); ff.flush()
            results.append(result)
            print(f'[{i}/{len(selected)}] {seq} ID={t["target_id"]} '
                  f'run={t["run_id"]} IoU={result["mean_iou"]:.3f} '
                  f'Success={result["success_05"]:.3f} Lost={result["lost_frames"]}',
                  flush=True)

    means = [float(r['mean_iou']) for r in results]
    print('\nFLOW-ONLY BASELINE SUMMARY (per-track mean, conditional on YOLO init)')
    print(f'Tracks={len(results)}  mean IoU={np.mean(means):.4f} '
          f'mean Success@0.5={np.mean([float(r["success_05"]) for r in results]):.4f}')
    print('YOLO detector: initial frame only; LK+RANSAC: all subsequent frames')
    if original:
        selected_keys = {(r['sequence'], int(r['target_id']), int(r['run_id'])) for r in results}
        for mode in ('yolo_only', 'hybrid_5', 'hybrid_10'):
            subset = [float(original[key + (mode,)]['mean_iou']) for key in selected_keys
                      if key + (mode,) in original]
            if len(subset) == len(selected_keys):
                print(f'{mode:12s}: mean IoU={np.mean(subset):.4f} (same tracks)')
            else:
                print(f'{mode:12s}: missing {len(selected_keys) - len(subset)} comparison tracks')
    print('\nSaved:', summary_path)
    print('Saved:', frames_path)
    print('IMPORTANT: Detector outputs are cached; these runs do not measure live inference FPS.')
    print('IMPORTANT: GT selects the initial YOLO detection; no GT is used during propagation.')


if __name__ == '__main__':
    main()
