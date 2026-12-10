import csv
from pathlib import Path
from collections import defaultdict

root = Path("data/VisDrone2019-MOT-val")

classes = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor"
}

for path in sorted((root / "annotations").glob("*.txt")):
    frames = len(list((root / "sequences" / path.stem).glob("*.jpg")))
    tracks = defaultdict(set)
    boxes = defaultdict(int)

    with path.open() as f:
        for row in csv.reader(f):
            if len(row) < 10:
                continue
            target_id = int(row[1])
            score = int(row[6])
            category = int(row[7])

            if category not in classes or score == 0:
                continue

            tracks[category].add(target_id)
            boxes[category] += 1

    print("=" * 60)
    print("Sequence:", path.stem)
    print("Frames:", frames)
    print("Total boxes:", sum(boxes.values()))
    print("Unique class-ID pairs:", sum(len(v) for v in tracks.values()))
    print("Average objects per frame:", round(sum(boxes.values()) / max(frames, 1), 2))
    print()

    for category in sorted(tracks):
        name = classes[category]
        print(f"  {name:20s} Tracks: {len(tracks[category]):4d}  Boxes: {boxes[category]:6d}")

    print()
