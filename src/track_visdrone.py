import csv
import time
from pathlib import Path
from collections import defaultdict, deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sequence = "uav0000305_00000_v"
root = Path("data/VisDrone2019-MOT-val/sequences")
images = sorted((root / sequence).glob("*.jpg"))
output_dir = Path("results/visdrone")
output_dir.mkdir(parents=True, exist_ok=True)

if not images:
    raise RuntimeError("No images found")

model = YOLO("yolo11n.pt")
device = 0 if torch.cuda.is_available() else "cpu"
print("Device:", device)

first = cv2.imread(str(images[0]))
if first is None:
    raise RuntimeError("Cannot read first frame")

height, width = first.shape[:2]
out_width = 960
out_height = int(height * out_width / width)
out_height += out_height % 2

video_path = output_dir / f"{sequence}_tracked.mp4"
csv_path = output_dir / f"{sequence}_predictions.csv"

writer = cv2.VideoWriter(
    str(video_path),
    cv2.VideoWriter_fourcc(*"mp4v"),
    25, (out_width, out_height)
)
if not writer.isOpened():
    raise RuntimeError("Cannot create output video")

history = defaultdict(lambda: deque(maxlen=30))
unique_ids = set()
start = time.perf_counter()

with csv_path.open("w", newline="") as f:
    csv_writer = csv.writer(f)
    csv_writer.writerow([
        "frame", "track_id", "class_id", "confidence",
        "x1", "y1", "x2", "y2"
    ])

    for index, image_path in enumerate(images):
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"Cannot read {image_path}")

        result = model.track(
            frame, persist=True,
            tracker="bytetrack.yaml",
            device=device, imgsz=960,
            conf=0.15,
            classes=[0, 2, 3, 5, 7],
            verbose=False
        )[0]

        annotated = result.plot()

        if result.boxes.id is not None:
            ids = result.boxes.id.int().cpu().tolist()
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.int().cpu().tolist()
            scores = result.boxes.conf.cpu().numpy()

            for track_id, box, cls, conf in zip(
                ids, boxes, classes, scores
            ):
                x1, y1, x2, y2 = map(float, box)
                unique_ids.add(track_id)
                csv_writer.writerow([
                    int(image_path.stem), track_id, cls,
                    float(conf), x1, y1, x2, y2
                ])

                center = (
                    int((x1 + x2) / 2),
                    int((y1 + y2) / 2)
                )
                history[track_id].append(center)
                points = np.array(
                    history[track_id], dtype=np.int32
                ).reshape(-1, 1, 2)
                if len(points) > 1:
                    cv2.polylines(
                        annotated, [points], False,
                        (0, 255, 255), 2
                    )

        preview = cv2.resize(
            annotated, (out_width, out_height)
        )
        writer.write(preview)

        if (index + 1) % 25 == 0:
            print(f"Processed {index + 1}/{len(images)}")

writer.release()
elapsed = time.perf_counter() - start

print("Frames:", len(images))
print("Unique IDs:", len(unique_ids))
print("Time:", round(elapsed, 2), "seconds")
print("Pipeline FPS:", round(len(images) / elapsed, 2))
print("Video:", video_path)
print("Predictions:", csv_path)
