import csv
from pathlib import Path
from collections import defaultdict

base = Path("results/batch_benchmark")

old_path = base / "optical_flow_results_v2/pilot_10_frames.csv"
fast_path = base / "optical_flow_results_fast/pilot_10_frames.csv"

def load(path):
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = (
                row["sequence"],
                row["target_id"],
                row["class_id"],
                row["run_id"],
                row["method"],
                row["frame"],
            )
            result[key] = (float(row["iou"]), int(row["lost"]))
    return result

old = load(old_path)
fast = load(fast_path)

common = old.keys() & fast.keys()
missing = old.keys() - fast.keys()
extra = fast.keys() - old.keys()

print("RESULT VALIDATION")
print("=" * 60)
print("v2 rows:", len(old))
print("fast rows:", len(fast))
print("Common rows:", len(common))
print("Missing in fast:", len(missing))
print("Extra in fast:", len(extra))

print("\nMISSING BY SCENE:")
counts = defaultdict(int)
for key in missing:
    counts[key[0]] += 1

for scene, count in sorted(counts.items()):
    print(scene, count)

print("\nACCURACY COMPARISON ON COMMON FRAMES:")

for method in (
    "lk",
    "lk_ransac",
    "farneback",
    "farneback_center"
):
    keys = [k for k in common if k[4] == method]

    if not keys:
        continue

    diffs = [abs(old[k][0] - fast[k][0]) for k in keys]
    lost_diff = sum(old[k][1] != fast[k][1] for k in keys)

    print(
        f"{method:18s} "
        f"frames={len(keys)} "
        f"mean_diff={sum(diffs)/len(diffs):.6f} "
        f"max_diff={max(diffs):.6f} "
        f"lost_mismatch={lost_diff}"
    )

if missing or extra:
    print("\nPARTIAL VALIDATION: some rows are missing.")
else:
    print("\nFULL COVERAGE: all frame keys match.")