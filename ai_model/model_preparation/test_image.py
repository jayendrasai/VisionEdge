from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model("bus.jpg")

print("\nDetected Objects:\n")

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = result.names[class_id]
        confidence = float(box.conf[0])

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        print(f"Object      : {class_name}")
        print(f"Confidence  : {confidence:.2f}")
        print(f"Bounding Box: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
        print("-" * 40)