from ultralytics import YOLO

print("Loading YOLO model...")

model = YOLO("yolov8n.pt")

print("Exporting to ONNX...")

model.export(
    format="onnx",
    opset=12,
    simplify=True
)

print("Export completed successfully!")