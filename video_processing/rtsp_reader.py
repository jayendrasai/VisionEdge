import av
import threading
import queue

class RTSPReader:
    """Threaded RTSP reader designed to drop old frames and maintain zero-latency."""
    
    def __init__(self, rtsp_url, max_q_size=2):
        self.rtsp_url = rtsp_url
        self.q = queue.Queue(maxsize=max_q_size)
        self.stopped = False
        self.thread = threading.Thread(target=self._update, args=())
        self.thread.daemon = True

    def start(self):
        self.stopped = False
        self.thread.start()
        return self

    def _update(self):
        # fflags: nobuffer helps reduce latency for live streams
        options = {'rtsp_transport': 'tcp', 'fflags': 'nobuffer'}
        container = av.open(self.rtsp_url, options=options)
        stream = container.streams.video[0]
        
        for frame in container.decode(stream):
            if self.stopped:
                break
                
            img_np = frame.to_ndarray(format='bgr24')
            
            if not self.q.full():
                self.q.put(img_np)
            else:
                # Clear the queue to drop stale frames and put the newest one
                with self.q.mutex:
                    self.q.queue.clear()
                self.q.put(img_np)
                
        container.close()

    def get_next_frame(self):
        return self.q.get() if not self.q.empty() else None

    def release(self):
        self.stopped = True
        self.thread.join()