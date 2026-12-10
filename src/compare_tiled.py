import cv2
from pathlib import Path
from ultralytics import YOLO

folder = Path("data/VisDrone2019-MOT-val/sequences/uav0000305_00000_v")
images = sorted(folder.glob("*.jpg"))
frame = cv2.imread(str(images[90]))
if frame is None:
    raise RuntimeError("Cannot read frame")

model = YOLO("yolo11s.pt")
h, w = frame.shape[:2]
output = frame.copy()
count = 0

for row in range(2):
    for col in range(2):
        x0, x1 = col*w//2, (col+1)*w//2
        y0, y1 = row*h//2, (row+1)*h//2
        tile = frame[y0:y1, x0:x1]

        result = model.predict(
            tile, device=0, imgsz=960, conf=0.15,
            classes=[0, 2, 3, 5, 7], verbose=False
        )[0]

        count += len(result.boxes)
        for box in result.boxes.xyxy.cpu().numpy():
            a, b, c, d = box.astype(int)
            cv2.rectangle(output, (a+x0, b+y0),
                          (c+x0, d+y0), (0, 255, 0), 2)

path = Path("results/visdrone/comparison_tiled.jpg")
cv2.imwrite(str(path), output)
print("Raw tiled detections:", count)
print("Saved:", path)
