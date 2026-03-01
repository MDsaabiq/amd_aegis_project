from __future__ import annotations

import threading
import importlib
from pathlib import Path
from typing import Optional

ctk = importlib.import_module("customtkinter")
Image = importlib.import_module("PIL.Image")
cv2 = importlib.import_module("cv2")

from aegis_engine.camera_stream import AegisStreamEngine, StreamConfig
from aegis_engine.privacy_vault import PrivacyConfig, PrivacyVault
from aegis_engine.upscaler import UpscaleConfig, Upscaler


class AegisDashboard(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("AMD Aegis - Privacy-Preserving HD Learning Hub")
        self.geometry("1320x860")
        self.minsize(1180, 760)

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.stream_thread: Optional[threading.Thread] = None
        self.stop_event: Optional[threading.Event] = None
        self.engine_running = False
        self.latest_preview_frame = None
        self.latest_fps = 0.0
        self.preview_ctk_image = None
        self.latest_preview_seq = 0
        self.last_rendered_preview_seq = -1
        self.closing_requested = False
        self.stop_wait_cycles = 0

        self._build_layout()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(70, self._refresh_preview)

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, corner_radius=12)
        header.grid(row=0, column=0, sticky="ew", padx=14, pady=(14, 8))
        header.grid_columnconfigure(0, weight=1)

        title = ctk.CTkLabel(
            header,
            text="AMD Aegis",
            font=ctk.CTkFont(size=28, weight="bold"),
        )
        title.grid(row=0, column=0, sticky="w", padx=14, pady=(12, 2))

        subtitle = ctk.CTkLabel(
            header,
            text="Secure Lens: Real-time HD Upscaling + Privacy Redaction",
            font=ctk.CTkFont(size=14),
        )
        subtitle.grid(row=1, column=0, sticky="w", padx=14, pady=(0, 12))

        body = ctk.CTkScrollableFrame(self, corner_radius=12)
        body.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 8))
        body.grid_columnconfigure((0, 1), weight=1, uniform="cols")
        body.grid_rowconfigure(1, weight=1)
        self.body_scroll = body

        self._build_inputs(body)
        self._build_actions(body)

        self.preview_panel = ctk.CTkFrame(body, corner_radius=12)
        self.preview_panel.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=12, pady=(0, 12))
        self.preview_panel.grid_columnconfigure(0, weight=1)
        self.preview_panel.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(self.preview_panel, text="Live Preview", font=ctk.CTkFont(size=16, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=12, pady=(10, 6)
        )
        self.preview_label = ctk.CTkLabel(self.preview_panel, text="Stream not started", anchor="center")
        self.preview_label.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))

        footer = ctk.CTkFrame(self, corner_radius=12)
        footer.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 14))
        footer.grid_columnconfigure(0, weight=1)

        self.status_label = ctk.CTkLabel(
            footer,
            text="Status: Ready",
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
        )
        self.status_label.grid(row=0, column=0, sticky="ew", padx=12, pady=10)

    def _build_inputs(self, parent: object) -> None:
        left = ctk.CTkFrame(parent, corner_radius=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(12, 8), pady=12)
        left.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(left, text="Model Path", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, sticky="w", padx=12, pady=(14, 6)
        )
        self.face_model_var = ctk.StringVar(value="models/yolov8n-face.onnx")
        ctk.CTkEntry(left, textvariable=self.face_model_var).grid(
            row=0, column=1, sticky="ew", padx=12, pady=(14, 6)
        )

        ctk.CTkLabel(left, text="Upscaler EXE", font=ctk.CTkFont(weight="bold")).grid(
            row=1, column=0, sticky="w", padx=12, pady=6
        )
        self.upscale_exe_var = ctk.StringVar(value="models/realsr-ncnn-vulkan.exe")
        ctk.CTkEntry(left, textvariable=self.upscale_exe_var).grid(
            row=1, column=1, sticky="ew", padx=12, pady=6
        )

        ctk.CTkLabel(left, text="Camera Index", font=ctk.CTkFont(weight="bold")).grid(
            row=2, column=0, sticky="w", padx=12, pady=6
        )
        self.camera_index_var = ctk.StringVar(value="0")
        ctk.CTkEntry(left, textvariable=self.camera_index_var).grid(
            row=2, column=1, sticky="ew", padx=12, pady=6
        )

        ctk.CTkLabel(left, text="Target Height", font=ctk.CTkFont(weight="bold")).grid(
            row=3, column=0, sticky="w", padx=12, pady=6
        )
        self.target_height_var = ctk.StringVar(value="720")
        ctk.CTkOptionMenu(left, values=["720", "900", "1080", "1440"], variable=self.target_height_var).grid(
            row=3, column=1, sticky="ew", padx=12, pady=6
        )

        ctk.CTkLabel(left, text="OCR Interval", font=ctk.CTkFont(weight="bold")).grid(
            row=4, column=0, sticky="w", padx=12, pady=6
        )
        self.ocr_interval_var = ctk.StringVar(value="10")
        ctk.CTkOptionMenu(left, values=["5", "8", "10", "12", "15"], variable=self.ocr_interval_var).grid(
            row=4, column=1, sticky="ew", padx=12, pady=6
        )

        ctk.CTkLabel(left, text="Blur Kernel", font=ctk.CTkFont(weight="bold")).grid(
            row=5, column=0, sticky="w", padx=12, pady=(6, 4)
        )
        self.blur_kernel_var = ctk.IntVar(value=61)
        self.blur_value_label = ctk.CTkLabel(left, text="41")
        self.blur_value_label.grid(row=5, column=1, sticky="e", padx=12, pady=(6, 0))
        ctk.CTkSlider(
            left,
            from_=11,
            to=81,
            number_of_steps=35,
            command=self._on_blur_slider,
        ).grid(row=6, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 14))

    def _build_actions(self, parent: object) -> None:
        right = ctk.CTkFrame(parent, corner_radius=12)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 12), pady=12)
        right.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(right, text="Stream Controls", font=ctk.CTkFont(size=18, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=12, pady=(14, 10)
        )

        self.virtual_cam_var = ctk.BooleanVar(value=True)
        self.text_redaction_var = ctk.BooleanVar(value=False)
        self.face_blur_var = ctk.BooleanVar(value=True)
        self.upscale_var = ctk.BooleanVar(value=False)
        self.redact_all_text_var = ctk.BooleanVar(value=True)
        self.low_res_input_var = ctk.BooleanVar(value=True)
        self.onnx_face_var = ctk.BooleanVar(value=False)
        self.virtual_cam_backend_var = ctk.StringVar(value="auto")
        self.turbo_fps_var = ctk.BooleanVar(value=True)
        self.flip_horizontal_var = ctk.BooleanVar(value=True)

        ctk.CTkCheckBox(right, text="Output to Virtual Camera", variable=self.virtual_cam_var).grid(
            row=1, column=0, sticky="w", padx=12, pady=6
        )
        ctk.CTkLabel(right, text="Virtual Cam Backend", font=ctk.CTkFont(weight="bold")).grid(
            row=2, column=0, sticky="w", padx=12, pady=(8, 2)
        )
        ctk.CTkOptionMenu(right, values=["obs", "auto", "unitycapture"], variable=self.virtual_cam_backend_var).grid(
            row=3, column=0, sticky="ew", padx=12, pady=(0, 6)
        )
        ctk.CTkCheckBox(right, text="Enable Face Blur", variable=self.face_blur_var).grid(
            row=4, column=0, sticky="w", padx=12, pady=6
        )
        ctk.CTkCheckBox(right, text="Use ONNX Face Detector", variable=self.onnx_face_var).grid(
            row=5, column=0, sticky="w", padx=12, pady=6
        )
        ctk.CTkCheckBox(right, text="Enable Text Redaction (OCR)", variable=self.text_redaction_var).grid(
            row=6, column=0, sticky="w", padx=12, pady=6
        )
        ctk.CTkCheckBox(right, text="Blur All Visible Text", variable=self.redact_all_text_var).grid(
            row=7, column=0, sticky="w", padx=12, pady=6
        )
        ctk.CTkCheckBox(right, text="Simulate Low-Res Input (360p)", variable=self.low_res_input_var).grid(
            row=8, column=0, sticky="w", padx=12, pady=6
        )
        ctk.CTkCheckBox(right, text="Enable HD Upscaling", variable=self.upscale_var).grid(
            row=9, column=0, sticky="w", padx=12, pady=6
        )
        ctk.CTkCheckBox(right, text="Turbo FPS Mode", variable=self.turbo_fps_var).grid(
            row=10, column=0, sticky="w", padx=12, pady=6
        )
        ctk.CTkCheckBox(right, text="Flip Horizontal Output", variable=self.flip_horizontal_var).grid(
            row=11, column=0, sticky="w", padx=12, pady=6
        )

        self.start_button = ctk.CTkButton(right, text="Start Secure Lens", height=42, command=self._start_engine)
        self.start_button.grid(row=12, column=0, sticky="ew", padx=12, pady=(16, 8))

        self.stop_button = ctk.CTkButton(right, text="Stop Stream", height=42, command=self._stop_engine, state="disabled")
        self.stop_button.grid(row=13, column=0, sticky="ew", padx=12, pady=(0, 12))

        info = (
            "Usage:\n"
            "1) Start stream\n"
            "2) Preview appears in this dashboard\n"
            "3) Stop stream before closing"
        )
        ctk.CTkLabel(right, text=info, justify="left").grid(row=14, column=0, sticky="w", padx=12, pady=(8, 14))

    def _on_blur_slider(self, value: float) -> None:
        raw = int(round(value))
        kernel = raw if raw % 2 == 1 else raw + 1
        self.blur_kernel_var.set(kernel)
        self.blur_value_label.configure(text=str(kernel))

    def _set_status(self, text: str) -> None:
        self.status_label.configure(text=f"Status: {text}")

    def _on_frame(self, frame: object, fps: float) -> None:
        self.latest_preview_frame = frame
        self.latest_fps = fps
        self.latest_preview_seq += 1

    def _refresh_preview(self) -> None:
        frame = self.latest_preview_frame
        if frame is not None and self.latest_preview_seq != self.last_rendered_preview_seq:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            max_w, max_h = 1220, 520
            fit_scale = min(max_w / max(1, w), max_h / max(1, h))
            upscale_cap = 1.6
            scale = min(fit_scale, upscale_cap)
            if scale > 0 and abs(scale - 1.0) > 0.01:
                interpolation = cv2.INTER_LINEAR if scale > 1.0 else cv2.INTER_AREA
                rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=interpolation)
            image = Image.fromarray(rgb)
            self.preview_ctk_image = ctk.CTkImage(light_image=image, dark_image=image, size=image.size)
            self.preview_label.configure(image=self.preview_ctk_image, text="")
            self._set_status(f"Running | FPS: {self.latest_fps:.1f}")
            self.last_rendered_preview_seq = self.latest_preview_seq
        self.after(70, self._refresh_preview)

    def _build_engine(self) -> AegisStreamEngine:
        try:
            camera_index = int(self.camera_index_var.get().strip())
        except Exception:
            camera_index = 0

        model_path = self.face_model_var.get().strip()
        model_path = model_path if Path(model_path).exists() else None

        exe_candidate = self.upscale_exe_var.get().strip()
        candidate_paths = [
            Path(exe_candidate),
            Path("models/realsr-ncnn-vulkan.exe"),
            Path("models/realesrgan-ncnn-vulkan.exe"),
        ]
        exe_path = next((str(path) for path in candidate_paths if path.exists()), None)
        turbo_mode = self.turbo_fps_var.get()
        low_res_mode = self.low_res_input_var.get()
        virtual_cam_mode = self.virtual_cam_var.get()
        text_mode = self.text_redaction_var.get()

        ocr_interval = max(1, int(self.ocr_interval_var.get()))
        if turbo_mode and virtual_cam_mode:
            ocr_interval = max(10, ocr_interval)
        if low_res_mode and text_mode:
            ocr_interval = min(ocr_interval, 8)

        ocr_scale = 0.5 if turbo_mode else 0.75
        if low_res_mode and text_mode:
            # Scale up more to detect small text on 360p input
            ocr_scale = 1.4 if turbo_mode else 1.8

        ocr_min_confidence = 0.20 if turbo_mode else 0.25
        if low_res_mode and text_mode:
            ocr_min_confidence = 0.15

        ocr_min_size = 8
        ocr_mag_ratio = 1.8
        ocr_text_threshold = 0.45
        ocr_low_text = 0.25
        ocr_link_threshold = 0.25
        if low_res_mode and text_mode:
            ocr_min_size = 4
            ocr_mag_ratio = 2.0
            ocr_text_threshold = 0.40
            ocr_low_text = 0.20
            ocr_link_threshold = 0.20

        face_detect_interval = 4 if (turbo_mode and virtual_cam_mode) else (3 if turbo_mode else 1)
        if low_res_mode:
            face_detect_interval = min(face_detect_interval, 2)

        process_every_n_frames = 4 if (turbo_mode and virtual_cam_mode) else (2 if turbo_mode else 1)
        if low_res_mode and (self.face_blur_var.get() or text_mode):
            process_every_n_frames = min(process_every_n_frames, 2)

        ocr_prefer_gpu = False
        try:
            if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                ocr_prefer_gpu = True
        except Exception:
            pass

        privacy = PrivacyVault(
            PrivacyConfig(
                model_path=model_path,
                conf_threshold=0.35,
                iou_threshold=0.45,
                blur_kernel=self.blur_kernel_var.get(),
                enable_face_blur=self.face_blur_var.get(),
                use_onnx_face_detector=self.onnx_face_var.get(),
                enable_text_redaction=self.text_redaction_var.get(),
                redact_all_text=self.redact_all_text_var.get(),
                show_redaction_boxes=False,
                ocr_interval=ocr_interval,
                ocr_min_confidence=ocr_min_confidence,
                ocr_scale=ocr_scale,
                ocr_prefer_gpu=ocr_prefer_gpu,
                ocr_min_size=ocr_min_size,
                ocr_mag_ratio=ocr_mag_ratio,
                ocr_text_threshold=ocr_text_threshold,
                ocr_low_text=ocr_low_text,
                ocr_link_threshold=ocr_link_threshold,
                text_box_persist_frames=20 if turbo_mode else 10,
                face_detect_interval=face_detect_interval,
                face_box_persist_frames=6 if turbo_mode else 3,
            )
        )

        upscaler = Upscaler(
            UpscaleConfig(
                target_height=int(self.target_height_var.get()),
                realesrgan_exe=exe_path,
                enabled=self.upscale_var.get(),
            )
        )

        stream_config = StreamConfig(
            camera_index=camera_index,
            show_preview=False,
            output_virtual_camera=self.virtual_cam_var.get(),
            virtual_cam_backend=self.virtual_cam_backend_var.get(),
            virtual_cam_required=False,
            allow_keyboard_quit=True,
            input_width=640 if self.low_res_input_var.get() else 1280,
            input_height=360 if self.low_res_input_var.get() else 720,
            process_every_n_frames=process_every_n_frames,
            flip_horizontal=self.flip_horizontal_var.get(),
        )
        return AegisStreamEngine(privacy, upscaler, stream_config)

    def _start_engine(self) -> None:
        if self.engine_running:
            return

        self.stop_event = threading.Event()
        engine = self._build_engine()

        def runner() -> None:
            try:
                self.after(0, lambda: self._set_status("Running"))
                engine.run(stop_event=self.stop_event, frame_callback=self._on_frame)
            except Exception as exc:
                error_text = f"Error: {exc}"
                self.after(0, lambda: self._set_status(error_text))
            finally:
                self.after(0, self._on_stream_finished)

        self.stream_thread = threading.Thread(target=runner, daemon=True)
        self.stream_thread.start()

        try:
            self.body_scroll._parent_canvas.yview_moveto(1.0)
        except Exception:
            pass

        self.engine_running = True
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self._set_status("Running")

    def _stop_engine(self) -> None:
        if not self.engine_running:
            self._set_status("Ready")
            return
        if self.stop_event is not None:
            self.stop_event.set()
        self.stop_button.configure(state="disabled")
        self._set_status("Stopping")
        self._wait_for_stream_stop()

    def _wait_for_stream_stop(self) -> None:
        if self.stream_thread is None or not self.stream_thread.is_alive():
            if self.closing_requested:
                self.destroy()
            return

        self.stop_wait_cycles += 1
        if self.stop_wait_cycles >= 40:
            self._set_status("Stopping timeout: forcing UI close")
            if self.closing_requested:
                self.destroy()
            return

        self.after(100, self._wait_for_stream_stop)

    def _on_stream_finished(self) -> None:
        self.stop_wait_cycles = 0
        self.engine_running = False
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        if self.status_label.cget("text").startswith("Status: Error"):
            if self.closing_requested:
                self.destroy()
            return
        self._set_status("Ready")
        if self.closing_requested:
            self.destroy()

    def _on_close(self) -> None:
        self.closing_requested = True
        self._stop_engine()


def launch_dashboard() -> None:
    app = AegisDashboard()
    app.mainloop()
