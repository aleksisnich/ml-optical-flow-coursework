import csv
import numpy as np
from pathlib import Path

path = Path(
    "data/VisDrone2019-MOT-val/"
    "annotations/uav0000137_00458_v.txt"
)

tracks = {13: {}, 19: {}}

with path.open(newline="") as f:
    for row in csv.reader(f):
        frame, tid = int(row[0]), int(row[1])

        if tid not in tracks:
            continue

        x, y, w, h = map(float, row[2:6])
        tracks[tid][frame] = np.array([x, y, w, h])

for tid, last in [(13, 233), (19, 145)]:
    boxes = np.array([
        tracks[tid][fr]
        for fr in range(1, last + 1)
    ])

    centers = boxes[:, :2] + boxes[:, 2:] / 2
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)

    displacement = np.linalg.norm(
        centers[-1] - centers[0]
    )

    path_length = steps.sum()
    scale_area = (
        np.prod(boxes[-1, 2:])
        / np.prod(boxes[0, 2:])
    )

    print(f"\nCAR ID {tid}")
    print("Frames:", len(boxes))
    print("Net displacement:", round(displacement, 2), "px")
    print("Trajectory length:", round(path_length, 2), "px")
    print("Mean movement per frame:", round(steps.mean(), 2), "px")
    print("Bounding box area ratio:", round(scale_area, 3))