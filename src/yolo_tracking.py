import cv2
import torch
import time
import numpy as np
from pathlib import Path
from collections import defaultdict, deque
from ultralytics import YOLO

Path("results").mkdir(exist_ok=True)
model = YOLO("yolo11n.pt")
device = 0 if torch.cuda.is_available() else "cpu"

cap = cv2.VideoCapture("data/traffic.mp4")
if not cap.isOpened():
    raise RuntimeError("Cannot open input video")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 25

writer = cv2.VideoWriter(
    "results/yolo_bytetrack.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps, (width, height)
)
if not writer.isOpened():
    raise RuntimeError("Cannot create output video")

history = defaultdict(lambda: deque(maxlen=30))
unique_ids = set()
processed = 0
start = time.perf_counter()

while processed < 500:
    ret, frame = cap.read()
    if not ret:
        break

    result = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        device=device,
        conf=0.1,
        imgsz=640,
        classes=[0, 1, 2, 3, 5, 7],
        verbose=False
    )[0]

    annotated = result.plot()

    if result.boxes.id is not None:
        boxes = result.boxes.xywh.cpu().numpy()
        ids = result.boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, ids):
            x, y, w, h = box
            unique_ids.add(track_id)
            history[track_id].append((int(x), int(y)))
            points = np.array(history[track_id], dtype=np.int32).reshape(-1, 1, 2)
            if len(points) > 1:
                cv2.polylines(annotated, [points], False, (0, 255, 255), 2)

    writer.write(annotated)
    processed += 1

    if processed % 50 == 0:
        print("Processed:", processed)

cap.release()
writer.release()

elapsed = time.perf_counter() - start
print("Processed frames:", processed)
print("Unique track IDs:", len(unique_ids))
print("Total time:", round(elapsed, 2), "s")
print("Pipeline FPS:", round(processed / elapsed, 2))
print("Saved: results/yolo_bytetrack.mp4")

