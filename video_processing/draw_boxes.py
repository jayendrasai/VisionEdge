import cupy as cp

# Define the Raw CUDA Kernel using C++ syntax
# This operates directly on VRAM to avoid slow CPU round-trips
draw_kernel = cp.RawKernel(r'''
extern "C" __global__
void draw_box(unsigned char* frame, int width, int height, 
              int x1, int y1, int x2, int y2, 
              unsigned char r, unsigned char g, unsigned char b) {
              
    // Calculate global thread coordinates
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;

    // Boundary check to prevent VRAM overflow
    if (x >= width || y >= height) return;

    // Draw a solid rectangle for this Day 1 prototype
    if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {
        int idx = (y * width + x) * 3;
        frame[idx] = r;     // Red channel
        frame[idx + 1] = g; // Green channel
        frame[idx + 2] = b; // Blue channel
    }
}
''', 'draw_box')

def apply_mock_annotation():
    """
    Day 1 Prototype: Mocks a GPU frame and applies the CUDA kernel.
    """
    # Mock a 720p frame directly in VRAM
    height, width = 720, 1280
    gpu_frame = cp.zeros((height, width, 3), dtype=cp.uint8)
    
    # Bounding box coordinates and color (Red)
    x1, y1, x2, y2 = 200, 150, 600, 500
    r, g, b = 255, 0, 0
    
    # Configure CUDA Blocks and Grids (16x16 threads per block)
    threads_per_block = (16, 16)
    blocks_x = (width + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_y = (height + threads_per_block[1] - 1) // threads_per_block[1]
    
    # Flatten array for the kernel pointer
    flat_frame = gpu_frame.ravel()
    
    # Launch the kernel
    draw_kernel(
        (blocks_x, blocks_y), threads_per_block,
        (flat_frame, width, height, x1, y1, x2, y2, r, g, b)
    )
    
    print("Day 1: CUDA kernel successfully executed on mock VRAM frame.")
    return flat_frame.reshape((height, width, 3))

if __name__ == "__main__":
    apply_mock_annotation()