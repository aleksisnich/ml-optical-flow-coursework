import cv2
import sys
from pathlib import Path

root = Path("data/VisDrone2019-MOT-val/sequences")
sequence = sys.argv[1] if len(sys.argv) > 1 else "uav0000305_00000_v"
folder = root / sequence
images = sorted(folder.glob("*.jpg"))

if not images:
    raise RuntimeError(f"No images found: {folder}")

first = cv2.imread(str(images[0]))
if first is None:
    raise RuntimeError("Cannot read first image")

height, width = first.shape[:2]
fps = 25

output = Path("results") / f"{sequence}.mp4"
output.parent.mkdir(exist_ok=True)

writer = cv2.VideoWriter(
    str(output),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps, (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Cannot create video")

for image_path in images:
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"Cannot read: {image_path}")
    writer.write(frame)

writer.release()
print("Sequence:", sequence)
print("Frames:", len(images))
print("Saved:", output)
