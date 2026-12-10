import cv2
import numpy as np
from pathlib import Path

Path("results").mkdir(exist_ok=True)
cap = cv2.VideoCapture("data/test_video.avi")
ret, prev = cap.read()
if not ret:
    raise RuntimeError("Cannot open video")

prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
h, w = prev_gray.shape
fps = cap.get(cv2.CAP_PROP_FPS) or 25

writer = cv2.VideoWriter(
    "results/farneback.avi",
    cv2.VideoWriter_fourcc(*"MJPG"),
    fps, (w, h)
)
if not writer.isOpened():
    raise RuntimeError("Cannot create output video")

count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None,
        0.5, 3, 15, 3, 5, 1.2, 0
    )

    magnitude, angle = cv2.cartToPolar(
        flow[..., 0], flow[..., 1]
    )

    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = angle * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = np.uint8(
        np.clip(magnitude * 35, 0, 255)
    )

    visual = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    writer.write(visual)
    prev_gray = gray
    count += 1

cap.release()
writer.release()
print("Processed frames:", count)
print("Saved: results/farneback.avi")
