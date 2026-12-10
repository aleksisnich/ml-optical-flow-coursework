"""Compare accuracy of existing v2 and shared-frame fast pilot runs."""
import csv
from pathlib import Path
from collections import defaultdict

BASE = Path('results/batch_benchmark')
OLD = BASE / 'optical_flow_results_v2' / 'pilot_10_frames.csv'
NEW = BASE / 'optical_flow_results_fast' / 'pilot_10_frames.csv'


def load(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        result = {}
        for row in csv.DictReader(file):
            key = (row['sequence'], row['target_id'], row['class_id'], row['run_id'], row['method'], row['frame'])
            if key in result:
                raise RuntimeError(f'Duplicate row in {path}: {key}')
            result[key] = (float(row['iou']), int(row['lost']))
        return result


a, b = load(OLD), load(NEW)
if a.keys() != b.keys():
    raise RuntimeError(f'Row keys differ. Missing in fast: {len(a.keys()-b.keys())}; extra: {len(b.keys()-a.keys())}')

diffs = defaultdict(list)
loss_diff = defaultdict(int)
for key in a:
    method = key[4]
    diffs[method].append(abs(a[key][0] - b[key][0]))
    loss_diff[method] += (a[key][1] != b[key][1])

print('PILOT VALIDATION — v2 vs shared-frame fast')
print('Frames compared:', len(a))
for method in ('lk', 'lk_ransac', 'farneback', 'farneback_center'):
    values = diffs[method]
    print(f'{method:18s} max_abs_IoU_diff={max(values):.6f}  mean_abs_IoU_diff={sum(values)/len(values):.6f}  lost_mismatches={loss_diff[method]}')

if max(max(d) for d in diffs.values()) > 0.05:
    print('\nWARNING: Differences > 0.05. Investigate before full benchmark.')
else:
    print('\nPASS: maximum absolute IoU difference <= 0.05.')
print('Note: RANSAC can differ due to random sampling/order; inspect any deviations.')
