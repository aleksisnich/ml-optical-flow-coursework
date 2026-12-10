import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture("data/traffic.mp4")

if not cap.isOpened():
    raise RuntimeError("Не удалось открыть traffic.mp4")

total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Видео: {total} кадров, {width}x{height}, {fps:.1f} FPS")

indices = sorted(set([0, total // 4, total // 2, 3 * total // 4]))

for frame_id in indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ok, frame = cap.read()

    if not ok:
        continue

    result = model.predict(
        frame,
        device=0,
        conf=0.25,
        verbose=False
    )[0]

    print(f"\nКадр {frame_id}:")
    print("Всего детекций:", len(result.boxes))

    for box in result.boxes:
        cls = int(box.cls.item())
        conf = float(box.conf.item())
        print(f"  {model.names[cls]}: {conf:.3f}")

cap.release()
