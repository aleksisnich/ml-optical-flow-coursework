import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--sequence", default="all")
parser.add_argument("--imgsz", type=int, default=960)
parser.add_argument("--conf", type=float, default=0.25)
parser.add_argument("--model", default="yolo11n.pt")
args = parser.parse_args()

root = Path("data/VisDrone2019-MOT-val/sequences")
out_root = Path("results/batch_benchmark/yolo_cache")
out_root.mkdir(parents=True, exist_ok=True)

if args.sequence == "all":
    sequences = sorted(p for p in root.iterdir() if p.is_dir())
else:
    sequence = root / args.sequence
    if not sequence.is_dir():
        raise RuntimeError(f"Sequence not found: {sequence}")
    sequences = [sequence]

device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO(args.model)
model.to(device)

# COCO: person=0, car=2
classes = [0, 2]

def synchronize():
    if device != "cpu":
        torch.cuda.synchronize()

print("Model:", args.model)
print("Device:", device)
print("Image size:", args.imgsz)
print("Confidence:", args.conf)
print("Sequences:", len(sequences))

for sequence in sequences:
    images = sorted(sequence.glob("*.jpg"))

    if not images:
        print("No frames:", sequence.name)
        continue

    output = out_root / sequence.name
    output.mkdir(parents=True, exist_ok=True)

    csv_path = output / "detections.csv"
    metadata_path = output / "metadata.json"

    rows = []
    total_detections = 0

    print(
        f"\nSequence: {sequence.name}, "
        f"frames: {len(images)}",
        flush=True
    )

    for index, path in enumerate(images):
        frame = cv2.imread(str(path))

        if frame is None:
            raise RuntimeError(f"Cannot read {path}")

        result = model.predict(
            frame,
            imgsz=args.imgsz,
            conf=args.conf,
            classes=classes,
            device=device,
            verbose=False
        )[0]

        synchronize()

        frame_id = int(path.stem)

        for box in result.boxes:
            x1, y1, x2, y2 = (
                box.xyxy[0].cpu().numpy().astype(float)
            )

            rows.append({
                "frame": frame_id,
                "class_id": int(box.cls.item()),
                "confidence": round(float(box.conf.item()), 6),
                "x1": round(float(x1), 3),
                "y1": round(float(y1), 3),
                "x2": round(float(x2), 3),
                "y2": round(float(y2), 3),
            })

            total_detections += 1

        if (index + 1) % 50 == 0:
            print(
                f"  Processed {index+1}/{len(images)}",
                flush=True
            )

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame",
                "class_id",
                "confidence",
                "x1", "y1", "x2", "y2"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "sequence": sequence.name,
        "model": args.model,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "classes": classes,
        "frames_processed": len(images),
        "total_detections": total_detections,
        "first_frame": int(images[0].stem),
        "last_frame": int(images[-1].stem),
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print(
        f"Saved {total_detections} detections",
        flush=True
    )
    print("CSV:", csv_path, flush=True)

print("\nYOLO caching completed.")