import cupy as cp
import numpy as np
import cv2
from google.colab.patches import cv2_imshow
from PIL import Image # <--- ADDED: Forces Colab to load the Image module

# 1. Upgraded Kernel: Ingests class_ids and applies a color map
draw_dynamic_boxes_kernel = cp.RawKernel(r'''
extern "C" __global__
void draw_dynamic_boxes(unsigned char* frame, int width, int height, 
                        const float* boxes, const int* class_ids, 
                        int num_boxes, int thickness,
                        const unsigned char* color_map) {
              
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;

    // Boundary check
    if (x >= width || y >= height) return;

    for (int i = 0; i < num_boxes; i++) {
        int x1 = (int)boxes[i * 4 + 0];
        int y1 = (int)boxes[i * 4 + 1];
        int x2 = (int)boxes[i * 4 + 2];
        int y2 = (int)boxes[i * 4 + 3];

        if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {
            
            // Border thickness check
            if ((x - x1 < thickness) || (x2 - x < thickness) || 
                (y - y1 < thickness) || (y2 - y < thickness)) {
                
                // Fetch the specific color for this object's class ID
                int c_id = class_ids[i];
                unsigned char r = color_map[c_id * 3 + 0];
                unsigned char g = color_map[c_id * 3 + 1];
                unsigned char b = color_map[c_id * 3 + 2];

                int idx = (y * width + x) * 3;
                frame[idx] = r;     
                frame[idx + 1] = g; 
                frame[idx + 2] = b; 
            }
        }
    }
}
''', 'draw_dynamic_boxes')

def test_dynamic_colors():
    # 2. Mock a 720p frame directly in VRAM
    height, width = 720, 1280
    gpu_frame = cp.zeros((height, width, 3), dtype=cp.uint8)
    
    # 3. Mock YOLO Output: Boxes and their corresponding Class IDs
    mock_boxes = cp.array([
        [150, 100, 600, 550],  # Box 1 (Bus)
        [800, 300, 950, 650]   # Box 2 (Person)
    ], dtype=cp.float32)
    
    mock_class_ids = cp.array([5, 0], dtype=cp.int32) # 5=Bus, 0=Person
    num_boxes = mock_boxes.shape[0]
    
    # 4. Create a Color Map (Flattened array of RGB values for up to 80 COCO classes)
    color_map = np.full((80 * 3,), 128, dtype=np.uint8) # Default to Gray
    
    # Class 0: Person -> Red (255, 0, 0)
    color_map[0:3] = [255, 0, 0]
    # Class 5: Bus -> Blue (0, 0, 255)
    color_map[15:18] = [0, 0, 255] 
    
    gpu_color_map = cp.array(color_map)

    # 5. Configure CUDA Grid
    thickness = 5
    threads_per_block = (16, 16)
    blocks_x = (width + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_y = (height + threads_per_block[1] - 1) // threads_per_block[1]
    
    # 6. Launch Kernel
    draw_dynamic_boxes_kernel(
        (blocks_x, blocks_y), threads_per_block,
        (gpu_frame.ravel(), width, height, 
         mock_boxes.ravel(), mock_class_ids, 
         num_boxes, thickness, gpu_color_map)
    )
    
    # 7. Render Output
    print("Successfully processed dynamic coloring based on Class IDs.")
    cv2_imshow(cp.asnumpy(gpu_frame))

if __name__ == "__main__":
    test_dynamic_colors()