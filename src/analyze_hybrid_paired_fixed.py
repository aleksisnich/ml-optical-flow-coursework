"""Paired comparison of four tracking policies on 131 aligned tracks.

The legacy track key (sequence,target_id,run_id) is not unique. Both CSV
experiments traverse initialization_audit.csv in the same order, so align
rows positionally, validating the metadata before running any statistics.
"""
import argparse
import csv
from pathlib import Path
import numpy as np

BASE = Path('results/batch_benchmark/hybrid_results')


def load(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def label(row):
    return (row['sequence'], row['target_id'], row['run_id'], row['category'], row['frames'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bootstrap', type=int, default=10000)
    args = parser.parse_args()
    baseline = load(BASE / 'full_yolo_init_flow_summary.csv')
    hybrid = load(BASE / 'full_summary.csv')
    modes = ('yolo_only', 'hybrid_5', 'hybrid_10')

    if len(baseline) != 131 or len(hybrid) != 3 * len(baseline):
        raise ValueError(f'Unexpected CSV sizes: baseline={len(baseline)}, hybrid={len(hybrid)}; expected 131 and 393')

    data = []
    for i, br in enumerate(baseline):
        chunk = hybrid[3*i:3*i+3]
        if [r['mode'] for r in chunk] != list(modes):
            raise ValueError(f'Mode ordering mismatch at position {i+1}: {[r["mode"] for r in chunk]}')
        for hr in chunk:
            if label(br) != label(hr):
                raise ValueError(f'Trajectory mismatch at position {i+1}: baseline={label(br)}, hybrid={label(hr)}')
        data.append({
            'flow_only': float(br['mean_iou']),
            **{hr['mode']: float(hr['mean_iou']) for hr in chunk},
        })

    print(f'Validated aligned trajectories: {len(data)}')
    print('Alignment: input row order + sequence, ID, run, category, frames checks')
    all_modes = ('flow_only', 'hybrid_10', 'hybrid_5', 'yolo_only')
    x = {mode: np.asarray([item[mode] for item in data]) for mode in all_modes}
    for mode in all_modes:
        print(f'{mode:12s} mean IoU={np.mean(x[mode]):.6f}  median={np.median(x[mode]):.6f}')

    rng = np.random.default_rng(42)
    comparisons = [
        ('hybrid_10', 'hybrid_5'),
        ('hybrid_10', 'flow_only'),
        ('hybrid_5', 'flow_only'),
        ('hybrid_10', 'yolo_only'),
        ('hybrid_5', 'yolo_only'),
    ]
    rows = []
    print('\nPAIRED DIFFERENCES (mean across tracks; 95% bootstrap CI):')
    for a, b in comparisons:
        delta = x[a] - x[b]
        wins = int((delta > 1e-8).sum())
        losses = int((delta < -1e-8).sum())
        ties = len(delta) - wins - losses
        samples = np.empty(args.bootstrap)
        for j in range(args.bootstrap):
            samples[j] = delta[rng.integers(0, len(delta), size=len(delta))].mean()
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
    print('Notes: bootstrap resamples trajectories, not independent video sequences.')
    print('Results are conditional on successful initial YOLO detection; FPS not evaluated.')


if __name__ == '__main__':
    main()
