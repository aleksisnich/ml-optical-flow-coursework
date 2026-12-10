import csv
import math
import statistics
from pathlib import Path
from collections import defaultdict
import cv2

root = Path("data/VisDrone2019-MOT-val")
out = Path("results/target_selection_v2")
out.mkdir(parents=True, exist_ok=True)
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
            if len(run) < 60:
                continue
            widths = [r[3] for r in run]
            heights = [r[4] for r in run]
            mw = statistics.median(widths)
            mh = statistics.median(heights)
            if mw < 60 or mh < 35:
                continue

            a, b = run[0], run[-1]
            dx = (b[1]+b[3]/2) - (a[1]+a[3]/2)
            dy = (b[2]+b[4]/2) - (a[2]+a[4]/2)
            displacement = math.hypot(dx, dy)
            if displacement < 50:
                continue

            candidates.append((
                ann.stem, tid, run, mw, mh, displacement
            ))

candidates.sort(key=lambda c: c[3]*c[4], reverse=True)

print("Suitable candidates:", len(candidates))
for i, (seq, tid, run, mw, mh, dist) in enumerate(candidates[:10], 1):
    print(f"{i}. {seq} ID={tid} frames={len(run)} size={mw:.0f}x{mh:.0f} movement={dist:.0f}px")

    obs = run[len(run)//2]
    fr, x, y, w, h = obs
    path = root / "sequences" / seq / f"{fr:07d}.jpg"
    frame = cv2.imread(str(path))
    if frame is None:
        print("Missing image:", path)
        continue
    cv2.rectangle(frame, (x,y), (x+w,y+h), (0,0,255), 4)
    cv2.putText(frame, f"TARGET ID {tid}",
                (x,max(25,y-10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
    cv2.imwrite(str(out / f"candidate_{i}.jpg"), frame)
