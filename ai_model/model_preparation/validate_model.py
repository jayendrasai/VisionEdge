import onnx

print("Loading ONNX model...")

model = onnx.load("yolov8n.onnx")

print("Checking model validity...")

onnx.checker.check_model(model)

print("✅ ONNX model is valid!")