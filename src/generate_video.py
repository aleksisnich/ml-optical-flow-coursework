import cv2
import numpy as np
from pathlib import Path

Path("data").mkdir(exist_ok=True)

width, height = 640, 360
fps = 25
writer = cv2.VideoWriter("data/test_video.avi", cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
if not writer.isOpened():
    raise RuntimeError("Cannot create video")

for i in range(120):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    x1 = 40 + 2 * i
    x2 = 450 - i
    cv2.rectangle(frame, (x1, 80), (x1 + 100, 150), (255, 150, 30), -1)
    cv2.line(frame, (x1 + 15, 95), (x1 + 85, 135), (255, 255, 255), 3)
    cv2.rectangle(frame, (x2, 230), (x2 + 80, 290), (50, 220, 90), -1)
    cv2.circle(frame, (x2 + 40, 260), 15, (255, 255, 255), 3)
    writer.write(frame)

writer.release()
print("Saved: data/test_video.avi")
