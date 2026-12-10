import cv2
import numpy as np
from pathlib import Path

input_path = "data/test_video.avi"
output_path = "results/lucas_kanade.avi"
Path("results").mkdir(exist_ok=True)

cap = cv2.VideoCapture(input_path)
ret, old_frame = cap.read()
if not ret:
    raise RuntimeError("Cannot read input video")

old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
points = cv2.goodFeaturesToTrack(old_gray, maxCorners=100, qualityLevel=0.1, minDistance=7)
if points is None:
    raise RuntimeError("No feature points found")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 25
writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
if not writer.isOpened():
    raise RuntimeError("Cannot create output video")

trail = np.zeros((height, width, 3), dtype=np.uint8)
processed = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    new_points, status, error = cv2.calcOpticalFlowPyrLK(old_gray, gray, points, None, winSize=(21, 21), maxLevel=3)
    if new_points is None or status is None:
        break
    good_new = new_points[status.ravel() == 1]
    good_old = points[status.ravel() == 1]
    for new, old in zip(good_new, good_old):
        x1, y1 = new.ravel()
        x0, y0 = old.ravel()
        cv2.line(trail, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 255), 2)
        cv2.circle(frame, (int(x1), int(y1)), 4, (0, 0, 255), -1)
    cv2.add(frame, trail, dst=frame)
    writer.write(frame)
    processed += 1
    old_gray = gray
    if len(good_new) < 5:
        points = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.1, minDistance=7)
        if points is None:
            break
    else:
        points = good_new.reshape(-1, 1, 2)

cap.release()
writer.release()
print("Processed frames:", processed)
print("Saved:", output_path)

