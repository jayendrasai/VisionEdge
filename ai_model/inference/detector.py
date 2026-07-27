from ultralytics import YOLO
import cv2

class Detector:

    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect(self, frame):

        results = self.model(frame)

        detections = []

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])

                confidence = float(box.conf[0])

                bbox = box.xyxy[0].tolist()

                detections.append({
                    "class": result.names[class_id],
                    "confidence": confidence,
                    "bbox": bbox
                })

                x1, y1, x2, y2 = map(int, bbox)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

                cv2.putText(
                    frame,
                    f"{result.names[class_id]} {confidence:.2f}",
                    (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2
                )

        return detections, frame