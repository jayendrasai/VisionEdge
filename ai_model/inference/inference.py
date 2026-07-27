import cv2
import os

from detector import Detector

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov8n.pt")
IMAGE_PATH = os.path.join(BASE_DIR, "bus.jpg")

detector = Detector(MODEL_PATH)

frame = cv2.imread(IMAGE_PATH)

if frame is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

# Detect objects
detections, annotated_frame = detector.detect(frame)

# Print detections
print(detections)

# Save output image
output_path = os.path.join(BASE_DIR, "bus_detected.jpg")
cv2.imwrite(output_path, annotated_frame)

print("Detection completed.")
print(f"Output saved as {output_path}")