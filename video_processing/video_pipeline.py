import cv2
from google.colab.patches import cv2_imshow
import cupy as cp
import sys
import time
from pathlib import Path
from IPython.display import clear_output

# 1. Define ROOT and inject it into Python's path FIRST
ROOT = Path("/content/VisionEdge_backup")
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# Import your newly modularized components
from ai_model.inference.detector import Detector
from video_processing.draw_boxes import GPUAnnotator
from video_processing.pyav_decoder import PyAVDecoder
from video_processing.frame_processor import FrameProcessor

ROOT = Path("/content/VisionEdge_backup")

class VideoPipeline:
    def __init__(self, model_path, video_path):
        print("Initializing Pipeline...")
        
        # 1. Initialize AI Model
        self.detector = Detector(model_path)
        
        # 2. Build Class Map
        self.class_name_to_id = {
            name: idx for idx, name in self.detector.model.names.items()
        }
        
        # 3. Initialize Modules
        self.decoder = PyAVDecoder(video_path)
        self.processor = FrameProcessor(self.class_name_to_id)
        self.annotator = GPUAnnotator(thickness=3)

    def process_stream(self):
        print("Starting video stream processing...")
        self.decoder.open()

        while True:
            start_time = time.time()

            # 1. Get Frame from Decoder
            img_np = self.decoder.get_next_frame()
            if img_np is None:
                print("End of video stream.")
                break

            # 2. Run AI Inference
            detections, _ = self.detector.detect(img_np)

            # 3. Format Data using Frame Processor
            boxes_cp, class_ids_cp, labels = self.processor.parse_detections_for_gpu(detections)

            # 4. Transfer to GPU VRAM
            gpu_frame = cp.array(img_np)

            # 5. Apply Annotations (Zero-Copy)
            annotated_gpu_frame = self.annotator.annotate(gpu_frame, boxes_cp, class_ids_cp, labels)

            # 6. Bring back to CPU for display
            final_frame = cp.asnumpy(annotated_gpu_frame)

            # Calculate and display FPS
            fps = 1.0 / (time.time() - start_time)
            cv2.putText(final_frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            clear_output(wait=True)
            # Display frame
            cv2_imshow(final_frame)

            # if cv2.waitKey(1) & 0xFF == ord('q'):
            #     break

        self.decoder.release()
        #cv2.destroyAllWindows()

if __name__ == "__main__":
    MODEL_PATH = ROOT / "models" / "yolov8n.pt"
    VIDEO_PATH = "sample_traffic.mp4"

    pipeline = VideoPipeline(str(MODEL_PATH), str(VIDEO_PATH))
    pipeline.process_stream()