import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path("results/batch_benchmark")
INPUT = BASE / "hybrid_results_strict/pilot_10_frames.csv"
ANN = Path("data/VisDrone2019-MOT-val/annotations")
OUTPUT = BASE / "hybrid_results_strict/pilot_10_identity.csv"

def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2-x1)*max(0, y2-y1)
    area_a = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0])*max(0, b[3]-b[1])
    union = area_a+area_b-intersection
    return intersection/union if union > 0 else 0

rows = read_csv(INPUT)
sequences = {r["sequence"] for r in rows}

ground_truth = {}

for seq in sequences:
    gt = defaultdict(list)

    with (ANN / f"{seq}.txt").open(
        newline="", encoding="utf-8-sig"
    ) as f:
        for r in csv.reader(f):
            if len(r) < 8:
                continue

            frame = int(float(r[0]))
            tid = int(float(r[1]))
            cls = int(float(r[7]))
            x, y, w, h = map(float, r[2:6])

            if float(r[6]) <= 0 or w <= 0 or h <= 0:
                continue

            gt[(frame, cls)].append((
                tid,
                np.array([x, y, x+w, y+h])
            ))

    ground_truth[seq] = gt

groups = defaultdict(list)

for row in rows:
    key = (
        row["sequence"],
        int(row["target_id"]),
        int(row["class_id"]),
        int(row["run_id"]),
        row["mode"]
    )
    groups[key].append(row)

results = []

for key, frames in sorted(groups.items()):
    seq, target, cls, run_id, mode = key
    frames.sort(key=lambda r: int(r["frame"]))

    wrong_identity_frames = 0
    switches = 0
    no_match_frames = 0
    previous_id = None
    reported_lost = 0

    for r in frames:
        frame = int(r["frame"])

        if int(r["lost"]):
            reported_lost += 1

        if not r["pred_x1"]:
            previous_id = None
            no_match_frames += 1
            continue

        box = np.array([
            float(r["pred_x1"]),
            float(r["pred_y1"]),
            float(r["pred_x2"]),
            float(r["pred_y2"])
        ])

        candidates = ground_truth[seq].get((frame, cls), [])

        matches = [
            (iou(box, truth), tid)
            for tid, truth in candidates
        ]

        if not matches:
            current_id = None
        else:
            best_iou, best_id = max(
                matches, key=lambda item: item[0]
            )
            current_id = best_id if best_iou >= 0.5 else None

        if current_id is None:
            no_match_frames += 1
        elif current_id != target:
            wrong_identity_frames += 1

        if (
            previous_id is not None
            and current_id is not None
            and previous_id != current_id
        ):
            switches += 1

        previous_id = current_id

    results.append({
        "sequence": seq,
        "target_id": target,
        "class_id": cls,
        "run_id": run_id,
        "mode": mode,
        "frames": len(frames),
        "wrong_identity_frames": wrong_identity_frames,
        "identity_switches": switches,
        "no_gt_match_frames": no_match_frames,
        "reported_lost_frames": reported_lost
    })

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

print("\nIDENTITY DIAGNOSTICS")
print("=" * 90)

for r in results:
    print(
        f"{r['sequence'][-11:]} "
        f"ID={r['target_id']:>3} "
        f"{r['mode']:10s} "
        f"wrong={r['wrong_identity_frames']:>3} "
        f"switches={r['identity_switches']:>3} "
        f"no_match={r['no_gt_match_frames']:>3} "
        f"lost={r['reported_lost_frames']:>3}"
    )

print("\nSUMMARY BY MODE")
for mode in ["yolo_only", "hybrid_5", "hybrid_10"]:
    subset = [r for r in results if r["mode"] == mode]
    print(
        f"{mode:10s} | "
        f"wrong_frames={sum(r['wrong_identity_frames'] for r in subset)} | "
        f"switches={sum(r['identity_switches'] for r in subset)} | "
        f"no_match={sum(r['no_gt_match_frames'] for r in subset)}"
    )

print("\nSaved:", OUTPUT)