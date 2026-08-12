import cupy as cp
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO
from video_processing.annotation import BaseAnnotator

model = YOLO("yolov8n.pt")

num_classes = len(model.names)

cpu_color_map = np.full((num_classes * 3,), 128, dtype=np.uint8)

class GPUAnnotator(BaseAnnotator):
    """
    Stateful GPU Annotation Engine.
    Compiles CUDA kernels and allocates static memory maps on initialization.
    """
    def __init__(self, thickness=5):
        self.thickness = thickness
        self._init_color_map()
        self._compile_kernels()

    def _init_color_map(self):
        # Default gray map for up to 80 COCO classes
        cpu_color_map = np.full((80 * 3,), 128, dtype=np.uint8) 
        # Specific classes: 0=Person (Red), 5=Bus (Green), 2=Car (Blue)
        cpu_color_map[0:3]   = [255, 0, 0]
        cpu_color_map[15:18] = [0, 255, 0]
        cpu_color_map[6:9]   = [0, 0, 255]
        
        # Keep map pinned in VRAM
        self.gpu_color_map = cp.array(cpu_color_map)

    def _compile_kernels(self):
        self.draw_boxes_kernel = cp.RawKernel(r'''
        extern "C" __global__
        void draw_dynamic_boxes(unsigned char* frame, int width, int height, 
                                const float* boxes, const int* class_ids, 
                                int num_boxes, int thickness,
                                const unsigned char* color_map) {
            int x = blockDim.x * blockIdx.x + threadIdx.x;
            int y = blockDim.y * blockIdx.y + threadIdx.y;
            if (x >= width || y >= height) return;

            for (int i = 0; i < num_boxes; i++) {
                int x1 = (int)boxes[i * 4 + 0];
                int y1 = (int)boxes[i * 4 + 1];
                int x2 = (int)boxes[i * 4 + 2];
                int y2 = (int)boxes[i * 4 + 3];

                if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {
                    if ((x - x1 < thickness) || (x2 - x < thickness) || 
                        (y - y1 < thickness) || (y2 - y < thickness)) {
                        
                        int c_id = class_ids[i];

                        if(c_id < 0 || c_id >= 80){
                           c_id = 0;
                        }
                        int idx = (y * width + x) * 3;
                        frame[idx] = color_map[c_id * 3 + 0];     
                        frame[idx + 1] = color_map[c_id * 3 + 1]; 
                        frame[idx + 2] = color_map[c_id * 3 + 2]; 
                    }
                }
            }
        }
        ''', 'draw_dynamic_boxes')

        self.blend_text_kernel = cp.RawKernel(r'''
        extern "C" __global__
        void blend_text(unsigned char* frame, int frame_w, int frame_h,
                        const unsigned char* text_mask, int mask_w, int mask_h,
                        int offset_x, int offset_y,
                        unsigned char r, unsigned char g, unsigned char b) {
            int mx = blockDim.x * blockIdx.x + threadIdx.x;
            int my = blockDim.y * blockIdx.y + threadIdx.y;
            if (mx >= mask_w || my >= mask_h) return;

            int fx = offset_x + mx;
            int fy = offset_y + my;
            if (fx >= 0 && fx < frame_w && fy >= 0 && fy < frame_h) {
                if (text_mask[my * mask_w + mx] > 128) {
                    int f_idx = (fy * frame_w + fx) * 3;
                    frame[f_idx] = r;
                    frame[f_idx + 1] = g;
                    frame[f_idx + 2] = b;
                }
            }
        }
        ''', 'blend_text')

    def _create_text_mask(self, text):
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        mask_h = text_h + baseline + 5
        mask_w = text_w + 5
        cpu_mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
        cv2.putText(cpu_mask, text, (2, text_h + 2), font, font_scale, 255, thickness)
        return cp.array(cpu_mask), mask_w, mask_h

    def annotate(self, gpu_frame, boxes_array, class_ids_array, labels_list):
        """
        Applies bounding boxes and text overlays directly to a CuPy frame.
        """
        height, width, _ = gpu_frame.shape
        num_boxes = boxes_array.shape[0]
        if num_boxes == 0:
            return gpu_frame

        # 1. Draw Boxes
        threads = (16, 16)
        blocks_x = (width + threads[0] - 1) // threads[0]
        blocks_y = (height + threads[1] - 1) // threads[1]
        
        self.draw_boxes_kernel(
            (blocks_x, blocks_y), threads,
            (gpu_frame.ravel(), width, height, boxes_array.ravel(), 
             class_ids_array, num_boxes, self.thickness, self.gpu_color_map)
        )
        
        # 2. Draw Labels
        num_classes = len(self.gpu_color_map) // 3
        for i in range(num_boxes):
            x1, y1 = int(boxes_array[i][0]), int(boxes_array[i][1])
            c_id = int(class_ids_array[i])

            if c_id < 0 or c_id >= num_classes:
              print(f"Warning: Invalid class ID {c_id} detected. Defaulting to 0.")
              c_id = 0
            
            # Fetch RGB from CPU copy to avoid async device-to-host read
            r, g, b = int(self.gpu_color_map[c_id*3]), int(self.gpu_color_map[c_id*3+1]), int(self.gpu_color_map[c_id*3+2])
            
            gpu_mask, mask_w, mask_h = self._create_text_mask(labels_list[i])
            
            t_blocks_x = (mask_w + threads[0] - 1) // threads[0]
            t_blocks_y = (mask_h + threads[1] - 1) // threads[1]
            
            self.blend_text_kernel(
                (t_blocks_x, t_blocks_y), threads,
                (gpu_frame.ravel(), width, height, gpu_mask.ravel(), 
                 mask_w, mask_h, x1, y1 - 10, r, g, b)
            )
            
        return gpu_frame

# --- Testing the Class ---
if __name__ == "__main__":
    from google.colab.patches import cv2_imshow
    print("Initializing GPU Annotator...")
    annotator = GPUAnnotator(thickness=4)
    
    # Mock Data
    h, w = 720, 1280
    frame = cp.zeros((h, w, 3), dtype=cp.uint8)
    boxes = cp.array([[150, 100, 600, 550], [800, 300, 950, 650]], dtype=cp.float32)
    classes = cp.array([5, 0], dtype=cp.int32)
    labels = ["Bus 0.98", "Person 0.85"]
    
    print("Applying annotations...")
    annotated_frame = annotator.annotate(frame, boxes, classes, labels)
    
    cv2_imshow(cp.asnumpy(annotated_frame))