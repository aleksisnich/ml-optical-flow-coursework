import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = Path("results/hybrid")

def load(interval):
    with (root / f"interval_{interval}" / "metrics.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    boxes = np.array([
        [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
        for r in rows
    ])
    return (boxes[:, :2] + boxes[:, 2:]) / 2

centers = {i: load(i) for i in (1, 5, 10)}

n = min(len(v) for v in centers.values())
frames = np.arange(n)

plt.figure(figsize=(10, 5))

for interval in (5, 10):
    error = np.linalg.norm(
        centers[interval][:n] - centers[1][:n],
        axis=1
    )
    plt.plot(frames, error, label=f"Interval {interval}", linewidth=2)
    print(
        f"Interval {interval}: "
        f"mean difference = {error.mean():.2f} px, "
        f"max difference = {error.max():.2f} px"
    )

plt.xlabel("Frame")
plt.ylabel("Center difference (px)")
plt.title("Tracking differences relative to interval 1")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

path = root / "interval_comparison.png"
plt.savefig(path, dpi=180)
print("Saved:", path)