from pathlib import Path
import cv2
from ultralytics import YOLO

folder = Path("data/VisDrone2019-MOT-val/sequences/uav0000305_00000_v")
images = sorted(folder.glob("*.jpg"))
frame = cv2.imread(str(images[90]))
if frame is None:
    raise RuntimeError("Cannot read image")

output = Path("results/visdrone")
output.mkdir(parents=True, exist_ok=True)

for model_name, size in [("yolo11n", 960), ("yolo11s", 1280)]:
    model = YOLO(model_name + ".pt")
    result = model.predict(
        frame, device=0, imgsz=size,
        conf=0.10, classes=[0, 2, 3, 5, 7],
        verbose=False
    )[0]
    print(model_name, "detections:", len(result.boxes))
    for cls in result.boxes.cls.int().tolist():
        print(" ", model.names[cls])
    path = output / f"comparison_{model_name}.jpg"
    cv2.imwrite(str(path), result.plot())
    print("Saved:", path)
