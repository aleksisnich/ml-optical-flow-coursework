import csv
import statistics
from pathlib import Path

root = Path("results/hybrid")

print("\nHYBRID TRACKING COMPARISON")
print("=" * 76)

for interval in [1, 5, 10]:
    path = root / f"interval_{interval}" / "metrics.csv"

    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    times = [float(r["processing_ms"]) for r in rows]
    after_first = times[1:]

    yolo_times = [
        float(r["processing_ms"])
        for r in rows[1:]
        if int(r["frame"]) % interval == 0
    ]

    flow_times = [
        float(r["processing_ms"])
        for r in rows[1:]
        if int(r["frame"]) % interval != 0
    ]

    mean_ms = statistics.mean(after_first)
    effective_fps = 1000 / mean_ms
    lost = sum(int(r["lost"]) for r in rows)

    print(f"\nYOLO interval: {interval}")
    print(f"Frames: {len(rows)}")
    print(f"First frame: {times[0]:.2f} ms")
    print(f"Mean time without first frame: {mean_ms:.2f} ms")
    print(f"Estimated FPS without first frame: {effective_fps:.2f}")
    print(f"YOLO frames mean: {statistics.mean(yolo_times):.2f} ms"
          if yolo_times else "YOLO frames mean: N/A")
    print(f"Flow-only frames mean: {statistics.mean(flow_times):.2f} ms"
          if flow_times else "Flow-only frames mean: N/A")
    print(f"Reported lost frames: {lost}")