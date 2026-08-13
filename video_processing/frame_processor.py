import cupy as cp

class FrameProcessor:
    """Handles data transformation between CPU formats, Model formats, and GPU formats."""
    
    def __init__(self, class_name_to_id):
        self.class_name_to_id = class_name_to_id

    def parse_detections_for_gpu(self, detections):
        """Converts detection dictionaries into CuPy arrays for the GPUAnnotator."""
        if not detections:
            return cp.array([]), cp.array([]), []

        boxes = []
        class_ids = []
        labels = []

        for det in detections:
            boxes.append(det["bbox"])
            c_id = self.class_name_to_id.get(det["class"], 80) # 80 is default gray
            class_ids.append(c_id)
            labels.append(f"{det['class']} {det['confidence']:.2f}")

        return (
            cp.array(boxes, dtype=cp.float32), 
            cp.array(class_ids, dtype=cp.int32), 
            labels
        )