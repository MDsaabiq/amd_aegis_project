from __future__ import annotations

import time
import threading
import queue
import importlib
from dataclasses import dataclass
from typing import Callable, Optional, List

import cv2

from .privacy_vault import PrivacyVault
from .upscaler import Upscaler

try:
    pyvirtualcam = importlib.import_module("pyvirtualcam")
except Exception:  # pragma: no cover - optional runtime dependency
    pyvirtualcam = None


@dataclass
class StreamConfig:
    camera_index: int = 0
    show_preview: bool = True
    output_virtual_camera: bool = False
    allow_keyboard_quit: bool = True
    input_width: int = 0
    input_height: int = 0
    virtual_cam_backend: str = "auto"
    virtual_cam_required: bool = False
    process_every_n_frames: int = 1
    auto_camera_fallback: bool = True
    flip_horizontal: bool = False


class _VirtualCamWriter:
    def __init__(self, backend: str) -> None:
        self.backend = backend
        self.active_backend = backend
        self._queue = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cam = None
        self._active = False
        self._failed = False
        self._next_retry_ts = 0.0

    @property
    def active(self) -> bool:
        return self._active

    @property
    def failed(self) -> bool:
        return self._failed

    def start(self) -> None:
        if pyvirtualcam is None:
            self._failed = True
            return
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def send_latest(self, frame_bgr: object) -> None:
        if self._stop.is_set():
            return
        try:
            # Non-blocking put, if full drop the oldest
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            self._queue.put_nowait(frame_bgr)
        except Exception:
            pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None

    def _open(self, width: int, height: int) -> None:
        backends = [self.backend]
        if self.backend != "auto":
            backends.append("auto")

        last_error = None
        for selected in backends:
            try:
                backend = None if selected == "auto" else selected
                # Use a slightly lower FPS for the virtual cam if we are struggling
                if backend is None:
                    self._cam = pyvirtualcam.Camera(width=width, height=height, fps=24)
                else:
                    self._cam = pyvirtualcam.Camera(width=width, height=height, fps=24, backend=backend)
                self.active_backend = selected
                self._active = True
                self._failed = False
                return
            except Exception as exc:
                last_error = exc
                self._cam = None

        if last_error is not None:
            raise last_error

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if self._stop.is_set():
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]

            if self._cam is None and time.time() < self._next_retry_ts:
                continue

            try:
                if self._cam is None:
                    self._open(w, h)
                
                if self._cam is not None:
                    self._cam.send(rgb)
                    # Don't sleep if we have more frames waiting to be processed
                    if self._queue.empty():
                        self._cam.sleep_until_next_frame()
            except Exception:
                self._failed = True
                self._active = False
                self._next_retry_ts = time.time() + 3.0
                if self._cam is not None:
                    try:
                        self._cam.close()
                    except Exception:
                        pass
                    self._cam = None


class AegisStreamEngine:
    def __init__(self, privacy_vault: PrivacyVault, upscaler: Upscaler, config: StreamConfig) -> None:
        self.privacy_vault = privacy_vault
        self.upscaler = upscaler
        self.config = config

    @staticmethod
    def _looks_like_valid_frame(frame: object) -> bool:
        try:
            if frame is None or getattr(frame, "size", 0) == 0:
                return False
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean = float(gray.mean())
            std = float(gray.std())
            return mean > 3.0 or std > 1.2
        except Exception:
            return False

    def _open_capture(self) -> object:
        indices: List[int] = [int(self.config.camera_index)]
        if self.config.auto_camera_fallback:
            indices.extend([idx for idx in range(0, 5) if idx != self.config.camera_index])

        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)
        for camera_index in indices:
            for backend in backends:
                trial = cv2.VideoCapture(camera_index, backend)
                if not trial.isOpened():
                    trial.release()
                    continue

                if self.config.input_width > 0:
                    trial.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.input_width))
                if self.config.input_height > 0:
                    trial.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.input_height))
                try:
                    trial.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass

                valid = False
                for _ in range(40):
                    ok, frame = trial.read()
                    if ok and self._looks_like_valid_frame(frame):
                        valid = True
                        break
                    time.sleep(0.03)

                if valid:
                    self.config.camera_index = camera_index
                    return trial

                trial.release()

        raise RuntimeError(
            "Camera opened but frames are black/invalid. Try another camera index (0/1), disable OBS Virtual Camera as input, or close other camera apps."
        )

    def run(
        self,
        stop_event: Optional[threading.Event] = None,
        frame_callback: Optional[Callable[[object, float], None]] = None,
    ) -> None:
        cap = self._open_capture()

        stop_release_done = threading.Event()
        stop_watcher: Optional[threading.Thread] = None
        if stop_event is not None:
            def _release_on_stop() -> None:
                stop_event.wait()
                if stop_release_done.is_set():
                    return
                try:
                    cap.release()
                except Exception:
                    pass

            stop_watcher = threading.Thread(target=_release_on_stop, daemon=True)
            stop_watcher.start()

        fps_counter = 0
        start = time.time()
        fps = 0.0

        preview_available = self.config.show_preview
        virtual_cam_writer: Optional[_VirtualCamWriter] = None
        if self.config.output_virtual_camera:
            virtual_cam_writer = _VirtualCamWriter(self.config.virtual_cam_backend)
            virtual_cam_writer.start()
        read_failures = 0
        invalid_frame_failures = 0
        frame_index = 0
        last_processed: Optional[object] = None

        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    break

                try:
                    ok, frame = cap.read()
                except Exception:
                    ok, frame = False, None
                if not ok:
                    read_failures += 1
                    if read_failures > 20:
                        raise RuntimeError("Camera stream interrupted (no frames). Try a different camera index or backend.")
                    time.sleep(0.03)
                    continue
                read_failures = 0

                if not self._looks_like_valid_frame(frame):
                    invalid_frame_failures += 1
                    if invalid_frame_failures > 20:
                        raise RuntimeError("Camera stream is black/invalid. Another app or virtual camera helper may be blocking the webcam.")
                    time.sleep(0.02)
                    continue
                invalid_frame_failures = 0

                if self.config.flip_horizontal:
                    frame = cv2.flip(frame, 1)

                src_h, src_w = frame.shape[:2]
                frame_index += 1
                stride = max(1, int(self.config.process_every_n_frames))
                should_process = (frame_index % stride == 0) or (last_processed is None)

                if should_process:
                    masked = self.privacy_vault.redact_frame(frame)
                    hd = self.upscaler.upscale_frame(masked)
                    last_processed = hd
                else:
                    hd = last_processed.copy() if last_processed is not None else frame.copy()

                fps_counter += 1
                elapsed = time.time() - start
                if elapsed >= 1.0:
                    fps = fps_counter / elapsed
                    fps_counter = 0
                    start = time.time()

                if hd.shape[0] <= 720:
                    margin_x = 14
                    y = 24
                    title_font = 0.62
                    body_font = 0.46
                    thickness = 2
                    line_step = 21
                else:
                    scale = max(0.55, min(1.0, hd.shape[0] / 720.0))
                    margin_x = int(12 * scale) + 8
                    y = int(26 * scale) + 10
                    title_font = max(0.75, 1.0 * scale)
                    body_font = max(0.52, 0.65 * scale)
                    thickness = 1 if scale < 0.7 else 2
                    line_step = max(24, int(28 * scale) + 8)

                lines = [
                    (f"AMD Aegis FPS: {fps:.1f}", (50, 220, 50), title_font),
                    (f"FaceBlur: {'ON' if self.privacy_vault.config.enable_face_blur else 'OFF'} | TextRedact: {'ON' if self.privacy_vault.config.enable_text_redaction else 'OFF'} | Upscale: {'ON' if self.upscaler.config.enabled else 'OFF'}", (220, 220, 50), body_font),
                    (f"Faces: {self.privacy_vault.last_face_count} | Text boxes: {self.privacy_vault.last_text_count}", (90, 220, 220), body_font),
                    (f"Output: {hd.shape[1]}x{hd.shape[0]}", (180, 180, 255), body_font),
                    (f"Input: {src_w}x{src_h}", (180, 255, 180), body_font),
                    (f"PrivacyEP: {self.privacy_vault.execution_provider} | UpscaleBackend: {self.upscaler.backend}", (255, 190, 140), body_font),
                    (f"VirtualCam: {'ACTIVE' if (virtual_cam_writer is not None and virtual_cam_writer.active) else ('FAILED' if (virtual_cam_writer is not None and virtual_cam_writer.failed) else ('ENABLED' if self.config.output_virtual_camera else 'OFF'))} ({(virtual_cam_writer.active_backend if virtual_cam_writer is not None else self.config.virtual_cam_backend)})", (255, 220, 160), body_font),
                ]

                for text, color, font_scale in lines:
                    cv2.putText(hd, text, (margin_x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
                    y += line_step

                if frame_callback is not None:
                    try:
                        frame_callback(hd, fps)
                    except Exception:
                        pass

                if virtual_cam_writer is not None:
                    virtual_cam_writer.send_latest(hd)

                if preview_available:
                    try:
                        cv2.imshow("AMD Aegis - Secure Lens", hd)
                        key = cv2.waitKey(1) & 0xFF
                        if self.config.allow_keyboard_quit and key == ord("q"):
                            break
                    except cv2.error:
                        preview_available = False
        finally:
            stop_release_done.set()
            if virtual_cam_writer is not None:
                virtual_cam_writer.stop()
            try:
                cap.release()
            except Exception:
                pass
            if stop_watcher is not None and stop_watcher.is_alive():
                stop_watcher.join(timeout=0.2)
            if preview_available:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass
