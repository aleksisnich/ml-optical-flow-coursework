import cv2
import csv
from pathlib import Path

root = Path("data/VisDrone2019-MOT-val")
output = Path("results/ground_truth")
output.mkdir(parents=True, exist_ok=True)

classes = {
    1: "pedestrian", 2: "people",
    3: "bicycle", 4: "car",
    5: "van", 6: "truck",
    7: "tricycle", 8: "awning-tricycle",
    9: "bus", 10: "motor"
}

colors = {
    1: (0, 255, 0),
    2: (0, 255, 0),
    4: (255, 100, 0),
    5: (255, 100, 0),
    6: (255, 0, 255),
    9: (0, 165, 255)
}

for seq in sorted((root / "sequences").iterdir()):
    if not seq.is_dir():
        continue
    images = sorted(seq.glob("*.jpg"))
    if not images:
        continue

    index = len(images) // 2
    frame_number = int(images[index].stem)
    frame = cv2.imread(str(images[index]))
    if frame is None:
        continue

    annotation = root / "annotations" / (seq.name + ".txt")
    count = 0

    with annotation.open() as f:
        for row in csv.reader(f):
            if len(row) < 10:
                continue
            values = list(map(int, row[:10]))
            fr, track_id, x, y, w, h, score, cls, trunc, occ = values

            if fr != frame_number or score == 0 or cls not in classes:
                continue

            color = colors.get(cls, (0, 255, 255))
            label = f"{classes[cls]} ID:{track_id}"

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, max(12, y-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            count += 1

    cv2.imwrite(str(output / (seq.name + ".jpg")), frame)
    print(seq.name, "| Frame:", frame_number, "| Objects:", count)

print("Saved to:", output)
