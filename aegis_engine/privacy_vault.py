from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover - optional at runtime
    ort = None


BBox = Tuple[int, int, int, int]


@dataclass
class PrivacyConfig:
    model_path: Optional[str] = None
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    blur_kernel: int = 41


class PrivacyVault:
    def __init__(self, config: PrivacyConfig) -> None:
        self.config = config
        self.session = None
        self.input_name = None
        self.input_size = (640, 640)

        if config.model_path and ort is not None and Path(config.model_path).exists():
            providers = [
                "VitisAIExecutionProvider",
                "DmlExecutionProvider",
                "CPUExecutionProvider",
            ]
            available = [p for p in providers if p in ort.get_available_providers()]
            if not available:
                available = ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(config.model_path, providers=available)
            self.input_name = self.session.get_inputs()[0].name
            shape = self.session.get_inputs()[0].shape
            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                self.input_size = (shape[3], shape[2])

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.haar = cv2.CascadeClassifier(cascade_path)

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        w, h = self.input_size
        resized = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, :, :, :]
        return tensor

    def _decode_yolo(self, outputs: List[np.ndarray], frame_shape: Tuple[int, int, int]) -> List[BBox]:
        raw = outputs[0]
        h, w = frame_shape[:2]

        if raw.ndim == 3 and raw.shape[1] < raw.shape[2]:
            raw = np.transpose(raw, (0, 2, 1))

        if raw.ndim != 3:
            return []

        preds = raw[0]
        boxes: List[BBox] = []
        scores: List[float] = []

        for row in preds:
            if row.shape[0] < 5:
                continue
            cx, cy, bw, bh = row[:4]
            obj = row[4]
            cls = float(np.max(row[5:])) if row.shape[0] > 5 else 1.0
            conf = float(obj * cls)
            if conf < self.config.conf_threshold:
                continue

            x1 = int((cx - bw / 2) * w / self.input_size[0])
            y1 = int((cy - bh / 2) * h / self.input_size[1])
            x2 = int((cx + bw / 2) * w / self.input_size[0])
            y2 = int((cy + bh / 2) * h / self.input_size[1])
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(0, min(w - 1, x2))
            y2 = max(0, min(h - 1, y2))

            boxes.append((x1, y1, x2 - x1, y2 - y1))
            scores.append(conf)

        if not boxes:
            return []

        idxs = cv2.dnn.NMSBoxes(boxes, scores, self.config.conf_threshold, self.config.iou_threshold)
        if len(idxs) == 0:
            return []

        final_boxes: List[BBox] = []
        for idx in np.array(idxs).flatten():
            x, y, bw, bh = boxes[idx]
            final_boxes.append((x, y, x + bw, y + bh))
        return final_boxes

    def detect_faces(self, frame: np.ndarray) -> List[BBox]:
        if self.session is not None and self.input_name is not None:
            try:
                tensor = self._preprocess(frame)
                outputs = self.session.run(None, {self.input_name: tensor})
                boxes = self._decode_yolo(outputs, frame.shape)
                if boxes:
                    return boxes
            except Exception:
                pass

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        return [(x, y, x + w, y + h) for (x, y, w, h) in faces]

    def blur_faces(self, frame: np.ndarray) -> np.ndarray:
        result = frame.copy()
        kernel = self.config.blur_kernel if self.config.blur_kernel % 2 == 1 else self.config.blur_kernel + 1

        for x1, y1, x2, y2 in self.detect_faces(frame):
            face_roi = result[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue
            blurred = cv2.GaussianBlur(face_roi, (kernel, kernel), 0)
            result[y1:y2, x1:x2] = blurred

        return result
