import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--min-frames", type=int, default=60)
args = parser.parse_args()

if args.min_frames < 2:
    raise ValueError("min-frames must be at least 2")

ROOT = Path("data/VisDrone2019-MOT-val")
ANN_DIR = ROOT / "annotations"
SEQ_DIR = ROOT / "sequences"
OUT = Path("results/batch_benchmark")
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = {
    1: "pedestrian",
    2: "people",
    4: "car",
}

if not ANN_DIR.is_dir() or not SEQ_DIR.is_dir():
    raise RuntimeError("VisDrone dataset not found")

def split_continuous(track):
    runs = []
    current = []

    for frame in sorted(track):
        if current and frame != current[-1] + 1:
            runs.append(current)
            current = []
        current.append(frame)

    if current:
        runs.append(current)

    return runs

def read_tracks(path):
    tracks = defaultdict(dict)

    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 8:
                continue

            frame = int(float(row[0]))
            target = int(float(row[1]))
            x, y, w, h = map(float, row[2:6])
            valid = float(row[6])
            cls = int(float(row[7]))

            if cls not in CLASSES:
                continue
            if valid <= 0 or w <= 0 or h <= 0:
                continue
            if not np.all(np.isfinite([x, y, w, h])):
                continue

            tracks[(target, cls)][frame] = np.array(
                [x, y, w, h], dtype=float
            )

    return tracks

def analyze_run(seq, target, cls, run_id, frames, track):
    boxes = np.array([track[f] for f in frames])

    widths = boxes[:, 2]
    heights = boxes[:, 3]
    areas = widths * heights

    centers = boxes[:, :2] + boxes[:, 2:] / 2

    steps = np.linalg.norm(
        np.diff(centers, axis=0), axis=1
    )

    displacement = float(np.linalg.norm(
        centers[-1] - centers[0]
    ))

    path_length = float(steps.sum())

    area_ratio = float(areas[-1] / areas[0])
    area_range_ratio = float(areas.max() / areas.min())

    return {
        "sequence": seq,
        "target_id": target,
        "class_id": cls,
        "category": CLASSES[cls],
        "run_id": run_id,
        "start_frame": frames[0],
        "end_frame": frames[-1],
        "frames": len(frames),
        "median_width": round(float(np.median(widths)), 2),
        "median_height": round(float(np.median(heights)), 2),
        "median_area": round(float(np.median(areas)), 2),
        "net_displacement_px": round(displacement, 2),
        "path_length_px": round(path_length, 2),
        "mean_motion_px": round(float(steps.mean()), 3),
        "area_end_start_ratio": round(area_ratio, 3),
        "area_max_min_ratio": round(area_range_ratio, 3),
    }

records = []
total_runs = 0
all_sequence_names = []

for seq_dir in sorted(SEQ_DIR.iterdir()):
    if not seq_dir.is_dir():
        continue

    seq = seq_dir.name
    ann = ANN_DIR / f"{seq}.txt"

    if not ann.exists():
        print("Missing annotation:", seq)
        continue

    all_sequence_names.append(seq)
    tracks = read_tracks(ann)

    found = 0
    accepted = 0

    for (target, cls), track in sorted(tracks.items()):
        runs = split_continuous(track)

        for run_id, frames in enumerate(runs, start=1):
            found += 1
            total_runs += 1

            if len(frames) < args.min_frames:
                continue

            record = analyze_run(
                seq, target, cls, run_id, frames, track
            )
            records.append(record)
            accepted += 1

    print(
        f"{seq}: all_runs={found}, "
        f"eligible={accepted}"
    )

if not records:
    raise RuntimeError("No eligible tracks found")

records.sort(
    key=lambda r: (
        r["sequence"],
        r["category"],
        r["target_id"],
        r["start_frame"]
    )
)

fieldnames = list(records[0].keys())

with (OUT / "eligible_tracks.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(records)

summary = []

for seq in all_sequence_names:
    for category in ["car", "pedestrian", "people"]:
        subset = [
            r for r in records
            if r["sequence"] == seq
            and r["category"] == category
        ]

        if not subset:
            continue

        summary.append({
            "sequence": seq,
            "category": category,
            "tracks": len(subset),
            "total_track_frames": sum(
                r["frames"] for r in subset
            ),
            "median_length": round(
                float(np.median([r["frames"] for r in subset])),
                1
            ),
            "median_width": round(
                float(np.median([
                    r["median_width"] for r in subset
                ])), 1
            ),
        })

with (OUT / "dataset_summary.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(summary[0].keys())
    )
    writer.writeheader()
    writer.writerows(summary)

print("\n" + "=" * 75)
print("DATASET SUMMARY")
print("=" * 75)

print("Sequences:", len(all_sequence_names))
print("All continuous runs:", total_runs)
print("Eligible runs:", len(records))
print("Minimum frames:", args.min_frames)

for category in ["car", "pedestrian", "people"]:
    subset = [r for r in records if r["category"] == category]
    print(
        f"{category:12s}: {len(subset):4d} tracks, "
        f"{sum(r['frames'] for r in subset):7d} "
        "track-frame observations"
    )

print("\nBY SEQUENCE")
for row in summary:
    print(
        f"{row['sequence']} | "
        f"{row['category']:10s} | "
        f"tracks={row['tracks']:4d} | "
        f"median_length={row['median_length']}"
    )

print("\nLONGEST ELIGIBLE TRACKS")
for row in sorted(
    records, key=lambda r: r["frames"], reverse=True
)[:15]:
    print(
        f"{row['sequence']} | "
        f"ID={row['target_id']:4d} | "
        f"{row['category']:10s} | "
        f"frames={row['frames']:4d} | "
        f"range={row['start_frame']}-{row['end_frame']} | "
        f"motion={row['mean_motion_px']:.2f} px/frame"
    )

print("\nSaved:", OUT)