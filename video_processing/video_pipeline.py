import av
import cv2
from google.colab.patches import cv2_imshow
import cupy as cp
import numpy as np
import time
from pathlib import Path


import sys
import os
from ai_model.inference.detector import Detector
from video_processing.draw_boxes import GPUAnnotator

ROOT = Path("/content/VisionEdge_backup")
class VideoPipeline:
    def __init__(self, model_path, video_path):
        print("Initializing Pipeline...")
        self.detector = Detector(model_path)
        self.annotator = GPUAnnotator(thickness=3)
        self.video_path = video_path

        #self.class_name_to_id = {"person": 0, "car": 2, "bus": 5}
        self.class_name_to_id = {
            name: idx for idx, name in self.detector.model.names.items()
        }


    def _parse_detections_for_gpu(self, detections):
        """Converts Bhumika's list of dicts into CuPy arrays for your Annotator."""
        if not detections:
            return cp.array([]), cp.array([]), []

        boxes = []
        class_ids = []
        labels = []

        for det in detections:
            boxes.append(det["bbox"])
            # Map the string name back to an integer for your color map
            c_id = self.class_name_to_id.get(det["class"], 80) # Default to 80 (gray) if unknown
            class_ids.append(c_id)
            labels.append(f"{det['class']} {det['confidence']:.2f}")

        return cp.array(boxes, dtype=cp.float32), cp.array(class_ids, dtype=cp.int32), labels

    def process_stream(self):
        print(f"Opening video stream: {self.video_path}")
        container = av.open(self.video_path)
        stream = container.streams.video[0]

        for frame in container.decode(stream):
            start_time = time.time()

            # 1. Decode frame to CPU numpy array (PyAV standard output)
            img_np = frame.to_ndarray(format='bgr24')

            # 2. Run AI Inference
            # We only want the detections, we ignore her CPU-annotated frame
            detections, _ = self.detector.detect(img_np)

            # 3. Format data for the GPU
            boxes_cp, class_ids_cp, labels = self._parse_detections_for_gpu(detections)

            # 4. Transfer the raw frame to GPU VRAM
            gpu_frame = cp.array(img_np)

            print(cp.asnumpy(class_ids_cp))
            print(cp.max(class_ids_cp))
            #print(model.names)
            #print(len(model.names))

            # 5. Apply your Zero-Copy CUDA Annotations
            annotated_gpu_frame = self.annotator.annotate(gpu_frame, boxes_cp, class_ids_cp, labels)

            # 6. Bring back to CPU for display (just for local testing)
            final_frame = cp.asnumpy(annotated_gpu_frame)

            fps = 1.0 / (time.time() - start_time)
            cv2.putText(final_frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            #cv2.imshow("VisionEdge Pipeline", final_frame)
            cv2_imshow(final_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cv2.destroyAllWindows()

if __name__ == "__main__":
    # Ensure you have a sample video in your data/videos/ folder
    MODEL_PATH = ROOT / "models" / "yolov8n.pt"
    #VIDEO_PATH = ROOT / "data" / "videos" / "sample_traffic.mp4"
    VIDEO_PATH = "sample_traffic.mp4"

    pipeline = VideoPipeline(str(MODEL_PATH), str(VIDEO_PATH))
    pipeline.process_stream()