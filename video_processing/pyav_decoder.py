import av

class PyAVDecoder:
    """Handles decoding of local video files using PyAV."""
    
    def __init__(self, video_path):
        self.video_path = video_path
        self.container = None
        self.stream = None
        self.decoder_iterator = None

    def open(self):
        print(f"Opening video container: {self.video_path}")
        self.container = av.open(self.video_path)
        self.stream = self.container.streams.video[0]
        self.decoder_iterator = self.container.decode(self.stream)

    def get_next_frame(self):
        """Yields the next frame as a BGR numpy array."""
        if not self.container:
            self.open()
            
        try:
            frame = next(self.decoder_iterator)
            return frame.to_ndarray(format='bgr24')
        except StopIteration:
            return None # End of video stream

    def release(self):
        if self.container:
            self.container.close()