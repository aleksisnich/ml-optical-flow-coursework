"""Paired comparison of four tracking policies on identical YOLO-initialized tracks."""
import argparse
import csv
from pathlib import Path
import numpy as np

BASE = Path('results/batch_benchmark/hybrid_results')


def load(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def key(r):
    return (r['sequence'], int(r['target_id']), int(r['run_id']))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args()
    baseline = load(BASE / 'full_yolo_init_flow_summary.csv')
    hybrid = load(BASE / 'full_summary.csv')
    data = {}
    for r in baseline:
        k = key(r)
        if k in data and 'flow_only' in data[k]:
            raise ValueError(f'Duplicate baseline track: {k}')
        data.setdefault(k, {})['flow_only'] = float(r['mean_iou'])
    for r in hybrid:
        k = key(r)
        mode = r['mode']
        if mode not in ('yolo_only', 'hybrid_5', 'hybrid_10'):
            continue
        if mode in data.setdefault(k, {}):
            raise ValueError(f'Duplicate {mode} track: {k}')
        data[k][mode] = float(r['mean_iou'])
    modes = ('flow_only', 'hybrid_10', 'hybrid_5', 'yolo_only')
    valid = sorted(k for k, v in data.items() if all(mode in v for mode in modes))
    excluded = [k for k in data if k not in valid]
    print(f'Complete paired tracks: {len(valid)}; incomplete: {len(excluded)}')
    if len(valid) != 131 or excluded:
        raise RuntimeError('Expected exactly 131 fully matched tracks. Check CSVs.')
    x = {mode: np.array([data[k][mode] for k in valid]) for mode in modes}
    for mode in modes:
        print(f'{mode:12s} mean IoU={np.mean(x[mode]):.6f}  median={np.median(x[mode]):.6f}')

    rng = np.random.default_rng(42)
    comparison = [
        ('hybrid_10', 'hybrid_5'),
        ('hybrid_10', 'flow_only'),
        ('hybrid_5', 'flow_only'),
        ('hybrid_10', 'yolo_only'),
        ('hybrid_5', 'yolo_only'),
    ]
    rows = []
    print('\nPAIRED DIFFERENCES (mean over tracks, 95% bootstrap CI):')
    for a, b in comparison:
        delta = x[a] - x[b]
        wins = int((delta > 1e-8).sum())
        losses = int((delta < -1e-8).sum())
        ties = len(delta) - wins - losses
        samples = np.empty(args.bootstrap)
        for i in range(args.bootstrap):
            samples[i] = delta[rng.integers(0, len(delta), size=len(delta))].mean()
        lower, upper = np.quantile(samples, [0.025, 0.975])
        print(f'{a:12s} - {b:12s}: mean={delta.mean():+.5f} '
              f'CI=[{lower:+.5f}, {upper:+.5f}] wins={wins} losses={losses} ties={ties}')
        rows.append(dict(comparison=f'{a} - {b}', n=len(delta), mean_delta=round(float(delta.mean()), 6),
                         ci_low=round(float(lower), 6), ci_high=round(float(upper), 6),
                         wins=wins, losses=losses, ties=ties))
    out = BASE / 'paired_analysis.csv'
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'\nSaved: {out}')
    print('Note: bootstrap CI is for the mean per-track IoU difference, not for FPS.')
    print('Note: cases were conditioned on successful first-frame YOLO initialization.')


if __name__ == '__main__':
    main()
