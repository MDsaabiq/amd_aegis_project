from __future__ import annotations
import importlib
import importlib.util
import re
import threading
import warnings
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
    enable_face_blur: bool = True
    use_onnx_face_detector: bool = False
    enable_text_redaction: bool = False
    redact_all_text: bool = True
    show_redaction_boxes: bool = False
    ocr_interval: int = 5
    ocr_min_confidence: float = 0.35
    ocr_scale: float = 0.5
    ocr_prefer_gpu: bool = False
    text_box_persist_frames: int = 10
    ocr_min_size: int = 20
    ocr_mag_ratio: float = 1.0
    ocr_text_threshold: float = 0.6
    ocr_low_text: float = 0.4
    ocr_link_threshold: float = 0.4
    face_detect_interval: int = 1
    face_box_persist_frames: int = 4


class PrivacyVault:
    def __init__(self, config: PrivacyConfig) -> None:
        self.config = config
        self.session = None
        self.input_name = None
        self.input_size = (640, 640)
        self._frame_count = 0
        self._face_frame_count = 0
        self._cached_text_boxes: List[BBox] = []
        self._text_box_ttl = 0
        self._cached_face_boxes: List[BBox] = []
        self._face_box_ttl = 0
        self.execution_provider = "CPUExecutionProvider"
        self.last_face_count = 0
        self.last_text_count = 0
        self._ocr_loading = False
        self._ocr_load_failed = False

        self.use_onnx = False
        if config.model_path and ort is not None and Path(config.model_path).exists() and config.use_onnx_face_detector:
            has_openvino_pkg = importlib.util.find_spec("openvino") is not None
            available = ort.get_available_providers()
            
            provider_options: List[object] = []
            if has_openvino_pkg and "OpenVINOExecutionProvider" in available:
                provider_options.append(("OpenVINOExecutionProvider", {"device_type": "NPU_FP16"}))
            if "CUDAExecutionProvider" in available:
                provider_options.append("CUDAExecutionProvider")
            if "DmlExecutionProvider" in available:
                provider_options.append("DmlExecutionProvider")
            
            provider_options.append("CPUExecutionProvider")
            
            try:
                self.session = ort.InferenceSession(config.model_path, providers=provider_options)
            except Exception:
                try:
                    self.session = ort.InferenceSession(config.model_path, providers=["CPUExecutionProvider"])
                except Exception:
                    self.session = None
            
            if self.session:
                active = self.session.get_providers()
                if active:
                    self.execution_provider = active[0]
                self.input_name = self.session.get_inputs()[0].name
                shape = self.session.get_inputs()[0].shape
                if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                    self.input_size = (shape[3], shape[2])
                self.use_onnx = True

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.haar = cv2.CascadeClassifier(cascade_path)

        self.ocr_reader = None
        if self.config.enable_text_redaction:
            self._start_ocr_loader()

        self.pii_patterns = [
            re.compile(r"\b\d{10}\b"),
            re.compile(r"\b\d{12}\b"),
            re.compile(r"\b\d{4}[-\s]\d{4}[-\s]\d{4}\b"),
            re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
            re.compile(r"\b\+?\d{1,3}[-\s]?\d{6,12}\b"),
            re.compile(r"\b[A-Z]{2,5}\d{3,8}\b"),
        ]

    def _start_ocr_loader(self) -> None:
        if self._ocr_loading or self.ocr_reader is not None or self._ocr_load_failed:
            return

        def _load() -> None:
            self._ocr_loading = True
            try:
                easyocr = importlib.import_module("easyocr")
                warnings.filterwarnings(
                    "ignore",
                    message=".*pin_memory.*no accelerator is found.*",
                    category=UserWarning,
                )
                try:
                    self.ocr_reader = easyocr.Reader(["en"], gpu=self.config.ocr_prefer_gpu)
                except Exception:
                    self.ocr_reader = easyocr.Reader(["en"], gpu=False)
            except Exception:
                self._ocr_load_failed = True
                self.ocr_reader = None
            finally:
                self._ocr_loading = False

        threading.Thread(target=_load, daemon=True).start()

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
        self._face_frame_count += 1
        interval = max(1, int(self.config.face_detect_interval))
        if self._face_frame_count % interval != 0:
            if self._cached_face_boxes and self._face_box_ttl > 0:
                self._face_box_ttl -= 1
                self.last_face_count = len(self._cached_face_boxes)
                return self._cached_face_boxes
            if self._cached_face_boxes:
                self.last_face_count = len(self._cached_face_boxes)
                return self._cached_face_boxes

        all_boxes: List[BBox] = []
        h, w = frame.shape[:2]

        # Use ONNX if enabled/available, otherwise Haar
        if self.use_onnx and self.session is not None and self.input_name is not None:
            try:
                tensor = self._preprocess(frame)
                outputs = self.session.run(None, {self.input_name: tensor})
                all_boxes = self._decode_yolo(outputs, frame.shape)
            except Exception:
                pass

        if not all_boxes and not self.haar.empty():
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                detect_scale = 1.0
                if h < 540:
                    detect_scale = min(2.0, 540.0 / float(max(1, h)))
                    gray = cv2.resize(gray, (0, 0), fx=detect_scale, fy=detect_scale, interpolation=cv2.INTER_LINEAR)

                faces = self.haar.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(30, 30))
                if detect_scale > 1.0:
                    inv = 1.0 / detect_scale
                    all_boxes.extend(
                        [
                            (int(x * inv), int(y * inv), int((x + fw) * inv), int((y + fh) * inv))
                            for (x, y, fw, fh) in faces
                        ]
                    )
                else:
                    all_boxes.extend([(x, y, x + fw, y + fh) for (x, y, fw, fh) in faces])
            except cv2.error:
                pass

        filtered: List[BBox] = []
        for x1, y1, x2, y2 in all_boxes:
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            area = bw * bh
            if area < 0.003 * (w * h):
                continue
            ratio = bw / float(max(1, bh))
            if ratio < 0.55 or ratio > 1.8:
                continue
            filtered.append((x1, y1, x2, y2))

        all_boxes = filtered
        if all_boxes:
            self._cached_face_boxes = all_boxes
            self._face_box_ttl = max(0, int(self.config.face_box_persist_frames))
        elif self._cached_face_boxes and self._face_box_ttl > 0:
            self._face_box_ttl -= 1
            all_boxes = self._cached_face_boxes
        else:
            self._cached_face_boxes = []
            self._face_box_ttl = 0

        self.last_face_count = len(all_boxes)
        return all_boxes

    def _contains_pii(self, text: str) -> bool:
        normalized = text.strip()
        if not normalized:
            return False
        # If 'redact_all_text' is on, redact almost everything (length >= 1)
        if self.config.redact_all_text and len(normalized) >= 1:
            return True
        # Standard PII filters
        if re.search(r"\d{4,}", normalized):
            return True
        return any(pattern.search(normalized) is not None for pattern in self.pii_patterns)

    def detect_sensitive_text(self, frame: np.ndarray) -> List[BBox]:
        self._frame_count += 1
        if self.ocr_reader is None:
            if self.config.enable_text_redaction and not self._ocr_loading and not self._ocr_load_failed:
                self._start_ocr_loader()
            return []

        interval = max(1, self.config.ocr_interval)
        if self._frame_count % interval != 0 and self._cached_text_boxes:
            if self._text_box_ttl > 0:
                self._text_box_ttl -= 1
                self.last_text_count = len(self._cached_text_boxes)
                return self._cached_text_boxes
            self._cached_text_boxes = []
            self.last_text_count = 0
            return []
        if self._frame_count % interval != 0 and not self._cached_text_boxes:
            self.last_text_count = 0
            return []

        scale = min(2.0, max(0.2, float(self.config.ocr_scale)))
        if abs(scale - 1.0) > 0.01:
            interpolation = cv2.INTER_LINEAR if scale > 1.0 else cv2.INTER_AREA
            small = cv2.resize(frame, (0, 0), fx=scale, fy=scale, interpolation=interpolation)
        else:
            small = frame

        try:
            results = self.ocr_reader.readtext(
                small,
                min_size=max(4, int(self.config.ocr_min_size)),
                mag_ratio=max(1.0, float(self.config.ocr_mag_ratio)),
                text_threshold=float(self.config.ocr_text_threshold),
                low_text=float(self.config.ocr_low_text),
                link_threshold=float(self.config.ocr_link_threshold),
            )
        except Exception:
            if self._cached_text_boxes and self._text_box_ttl > 0:
                self._text_box_ttl -= 1
                self.last_text_count = len(self._cached_text_boxes)
                return self._cached_text_boxes
            self.last_text_count = 0
            return []

        boxes: List[BBox] = []
        for result in results:
            if len(result) != 3:
                continue
            polygon, text, confidence = result
            if float(confidence) < self.config.ocr_min_confidence:
                continue
            if not self._contains_pii(str(text)):
                continue

            inv = 1.0 / scale
            xs = [int(point[0] * inv) for point in polygon]
            ys = [int(point[1] * inv) for point in polygon]
            x1, x2 = max(0, min(xs)), max(xs)
            y1, y2 = max(0, min(ys)), max(ys)
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))

        if boxes:
            self._cached_text_boxes = boxes
            self._text_box_ttl = max(0, self.config.text_box_persist_frames)
            self.last_text_count = len(boxes)
            return boxes

        if self._cached_text_boxes and self._text_box_ttl > 0:
            self._text_box_ttl -= 1
            self.last_text_count = len(self._cached_text_boxes)
            return self._cached_text_boxes

        self._cached_text_boxes = []
        self.last_text_count = 0
        return []

    def blur_faces(self, frame: np.ndarray) -> np.ndarray:
        result = frame.copy()
        if not self.config.enable_face_blur:
            return result
        kernel = self.config.blur_kernel if self.config.blur_kernel % 2 == 1 else self.config.blur_kernel + 1

        for x1, y1, x2, y2 in self.detect_faces(frame):
            margin_x = int((x2 - x1) * 0.15)
            margin_y = int((y2 - y1) * 0.15)
            x1 = max(0, x1 - margin_x)
            y1 = max(0, y1 - margin_y)
            x2 = min(result.shape[1] - 1, x2 + margin_x)
            y2 = min(result.shape[0] - 1, y2 + margin_y)
            face_roi = result[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue
            blurred = cv2.GaussianBlur(face_roi, (kernel, kernel), 0)
            result[y1:y2, x1:x2] = blurred
            if self.config.show_redaction_boxes:
                cv2.rectangle(result, (x1, y1), (x2, y2), (0, 220, 255), 2)

        return result

    def redact_frame(self, frame: np.ndarray) -> np.ndarray:
        result = self.blur_faces(frame)
        if not self.config.enable_text_redaction:
            return result

        kernel = self.config.blur_kernel if self.config.blur_kernel % 2 == 1 else self.config.blur_kernel + 1
        for x1, y1, x2, y2 in self.detect_sensitive_text(result):
            roi = result[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            result[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (kernel, kernel), 0)
            if self.config.show_redaction_boxes:
                cv2.rectangle(result, (x1, y1), (x2, y2), (255, 120, 80), 2)
        return result
