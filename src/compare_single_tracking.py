from pathlib import Path
import csv
import matplotlib.pyplot as plt

root = Path("results/single_tracking")

def load(filename):
    with (root / filename).open(newline="") as f:
        return list(csv.DictReader(f))

lk = load("lucas_kanade_continuous_metrics.csv")
fb = load("farneback_continuous_metrics.csv")

assert [r["frame"] for r in lk] == [r["frame"] for r in fb]
frames = [int(r["frame"]) for r in lk]

for field, ylabel, filename in [
    ("iou", "IoU", "comparison_iou.png"),
    ("center_error_px", "Center error (px)", "comparison_error.png")
]:
    plt.figure(figsize=(10, 5))
    for rows, name in [(lk, "Lucas-Kanade"), (fb, "Farneback")]:
        values = [float(r[field]) for r in rows]
        plt.plot(frames, values, label=name, linewidth=2)
    if field == "iou":
        plt.axhline(0.5, linestyle="--", color="gray", label="IoU = 0.5")
        plt.ylim(0, 1.05)
    plt.xlabel("Frame")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel}: Lucas-Kanade vs Farneback")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(root / filename, dpi=180)
    plt.close()
    print("Saved:", root / filename)
