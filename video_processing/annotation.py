from abc import ABC, abstractmethod

class BaseAnnotator(ABC):
    """Abstract base class for all annotation engines in the pipeline."""
    
    @abstractmethod
    def annotate(self, frame, boxes, class_ids, labels):
        """
        Applies bounding boxes and text overlays to a frame.
        
        Parameters:
        - frame: The image frame (NumPy array for CPU, CuPy array for GPU)
        - boxes: 2D array of bounding boxes [x1, y1, x2, y2]
        - class_ids: 1D array of class identifiers
        - labels: List of string labels mapping to the boxes
        
        Returns:
        - The annotated frame.
        """
        pass