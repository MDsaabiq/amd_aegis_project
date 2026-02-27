import cv2

class CameraStream:
    def __init__(self):
        self.cap = None
        self.privacy_mode = False

    def start(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)

    def stop(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def get_frame(self):
        if self.cap is None:
            return None
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        if self.privacy_mode:
            # Simple Gaussian Blur for Privacy mode
            frame = cv2.GaussianBlur(frame, (99, 99), 0)
        
        return frame

    def release(self):
        self.cap.release()
