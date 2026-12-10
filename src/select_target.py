import csv
import cv2
import math
from pathlib import Path
from collections import defaultdict

root = Path("data/VisDrone2019-MOT-val")
output = Path("results/target_selection")
output.mkdir(parents=True, exist_ok=True)

candidates = []

for ann in sorted((root / "annotations").glob("*.txt")):
    tracks = defaultdict(list)

    with ann.open() as f:
        for row in csv.reader(f):
            if len(row) < 10:
                continue
            fr, tid, x, y, w, h, score, cls = map(int, row[:8])
            if cls == 4 and score > 0 and w > 0 and h > 0:
                tracks[tid].append((fr, x, y, w, h))

    for tid, observations in tracks.items():
        observations.sort()
        runs = []
        current = []

        for obs in observations:
            if current and obs[0] != current[-1][0] + 1:
                runs.append(current)
                current = []
            current.append(obs)
        if current:
            runs.append(current)

        for run in runs:
            if len(run) < 80:
                continue

            first, last = run[0], run[-1]
            x0 = first[1] + first[3] / 2
            y0 = first[2] + first[4] / 2
            x1 = last[1] + last[3] / 2
            y1 = last[2] + last[4] / 2
            displacement = math.hypot(x1 - x0, y1 - y0)

            candidates.append({
                "sequence": ann.stem,
                "id": tid,
                "start": first[0],
                "end": last[0],
                "length": len(run),
                "movement": displacement,
                "first": first
            })

candidates.sort(key=lambda c: (c["length"], c["movement"]), reverse=True)

print("TOP 10 CAR TRACKS")
print("-" * 85)

for i, c in enumerate(candidates[:10], 1):
    print(f"{i:2d}. {c[
        "sequence"
    ]} | ID={c[
        "id"
    ]} | frames={c[
        "start"
    ]}-{c[
        "end"
    ]} | length={c[
        "length"
    ]} | displacement={c[
        "movement"
    ]:.1f}px")

for i, c in enumerate(candidates[:5], 1):
    folder = root / "sequences" / c["sequence"]
    frame_path = folder / f"{c[
        "start"
    ]:07d}.jpg"
    frame = cv2.imread(str(frame_path))
    if frame is None:
        matches = list(folder.glob(f"*{c[
            "start"
        ]}.jpg"))
        if matches:
            frame = cv2.imread(str(matches[0]))
    if frame is None:
        print("Missing preview:", frame_path)
        continue

    _, x, y, w, h = c["first"]
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 4)
    cv2.putText(frame, f"TARGET ID {c[
        "id"
    ]}", (x, max(30, y-10)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
    path = output / f"candidate_{i}.jpg"
    cv2.imwrite(str(path), frame)
    print("Saved preview:", path)

print("Total candidates:", len(candidates))
