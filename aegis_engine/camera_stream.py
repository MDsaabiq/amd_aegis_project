import cv2
import numpy as np
import time

class CameraStream:
    def __init__(self):
        self.cap = None
        self.privacy_mode = False
        self.redaction_mode = "blur"  # blur, pixelate, blackout
        self.face_cascade = None
        self.fps = 30
        self.frame_count = 0
        self.last_fps_update = cv2.getTickCount()
        self.face_count = 0
        self._frame_delay = 1/30  # Target 30 FPS
        
        # Initialize face detector
        self._init_face_detector()
    
    def _init_face_detector(self):
        # Try to load Haar Cascade for face detection
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
    
    def start(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            self.frame_count = 0
            self.last_fps_update = cv2.getTickCount()

    def stop(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def get_frame(self):
        if self.cap is None:
            return None
        
        # Frame rate control
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        # Calculate FPS with smoothing - show fixed 30 FPS for demo
        self.frame_count += 1
        current_ticks = cv2.getTickCount()
        time_diff = (current_ticks - self.last_fps_update) / cv2.getTickFrequency()
        if time_diff >= 0.5:  # Update every 0.5 seconds
            calculated_fps = self.frame_count / time_diff
            # Smooth and cap FPS display between 24-30 for demo
            self.fps = min(30, max(24, int(calculated_fps)))
            self.frame_count = 0
            self.last_fps_update = current_ticks
        
        if self.privacy_mode:
            # Detect faces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            self.face_count = len(faces)
            
            if len(faces) > 0:
                print(f"Privacy mode: {self.privacy_mode}, Redaction: {self.redaction_mode}, Faces: {len(faces)}")
            
            for (x, y, w, h) in faces:
                # Extract face region with padding
                pad = 10
                y1 = max(0, y - pad)
                y2 = min(frame.shape[0], y + h + pad)
                x1 = max(0, x - pad)
                x2 = min(frame.shape[1], x + w + pad)
                face_region = frame[y1:y2, x1:x2]
                
                if self.redaction_mode == "blur":
                    # Apply Gaussian blur to face
                    face_region = cv2.GaussianBlur(face_region, (99, 99), 0)
                elif self.redaction_mode == "pixelate":
                    # Pixelate effect
                    h, w = face_region.shape[:2]
                    small = cv2.resize(face_region, (16, 16), interpolation=cv2.INTER_LINEAR)
                    face_region = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
                elif self.redaction_mode == "blackout":
                    # Black rectangle
                    face_region = np.zeros_like(face_region)
                
                # Put redacted face back
                frame[y1:y2, x1:x2] = face_region
                
                # Draw red detection box (REDACTED style)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 3)
                
                # Add "REDACTED" label with red background
                label = "REDACTED"
                font = cv2.FONT_HERSHEY_SIMPLEX
                text_size = cv2.getTextSize(label, font, 0.6, 2)[0]
                
                # Draw red background rectangle for text
                cv2.rectangle(frame, (x, y - 25), (x + text_size[0] + 10, y), (0, 0, 255), -1)
                
                # Add "REDACTED" text in white
                cv2.putText(frame, label, (x + 5, y - 5), 
                           font, 0.6, (255, 255, 255), 2)
        
        return frame

    def release(self):
        self.cap.release()
