import cv2
import time
import numpy as np
from statistics import mean, median

cap = cv2.VideoCapture("data/test_video.avi")
frames = []
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
cap.release()

if len(frames) < 2:
    raise RuntimeError("Not enough frames")

def benchmark(method):
    times = []
    prev = frames[0]
    points = cv2.goodFeaturesToTrack(prev, maxCorners=100, qualityLevel=0.1, minDistance=7)
    for gray in frames[1:]:
        if method == "Lucas-Kanade":
            if points is None or len(points) < 5:
                points = cv2.goodFeaturesToTrack(prev, maxCorners=100, qualityLevel=0.1, minDistance=7)
            if points is None:
                prev = gray
                continue
            start = time.perf_counter()
            new, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, points, None, winSize=(21, 21), maxLevel=3)
            elapsed = time.perf_counter() - start
            if new is None or status is None:
                points = None
            else:
                good = new[status.ravel() == 1]
                points = good.reshape(-1, 1, 2) if len(good) else None
        else:
            start = time.perf_counter()
            flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            elapsed = time.perf_counter() - start
        times.append(elapsed * 1000)
        prev = gray
    arr = np.array(times)
    print(f"{method}:")
    print(f"  Pairs: {len(times)}")
    print(f"  Mean: {mean(times):.3f} ms")
    print(f"  Median: {median(times):.3f} ms")
    print(f"  P95: {np.percentile(arr, 95):.3f} ms")
    print(f"  Algorithm FPS: {1000 / mean(times):.1f}")
    print()

for name in ("Lucas-Kanade", "Farneback"):
    benchmark(name)
