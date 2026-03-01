# AMD Aegis (Prototype)

AMD Aegis is a real-time privacy camera prototype built with Python + OpenCV + CustomTkinter.
It captures webcam frames, redacts privacy-sensitive regions (faces + optional OCR text), optionally upscales output, previews in-dashboard, and can publish to a virtual camera (OBS/UnityCapture via `pyvirtualcam`).

This README documents **current implemented behavior and runtime values** from the codebase.

---

## Real-Time Implementation Highlights

- **Non-blocking virtual camera output** via a dedicated writer thread with bounded queue and drop-oldest behavior.
- **Camera/backend fallback** with black-frame validation before stream start.
- **Adaptive performance controls** for frame stride, OCR frequency, OCR scaling, and low-res simulation.
- **Overlay telemetry** rendered in-frame for FPS, privacy mode state, provider/backend state, and input/output resolution.
- **Graceful stop/close paths** using stop event signaling + capture release watcher.

---

---

## 1) What the prototype does

### Core pipeline

1. Open camera with backend fallback.
2. Validate non-black frames.
3. Optional horizontal flip.
4. Privacy redaction:
   - Face blur (Haar + optional ONNX detector)
   - Optional OCR text redaction with caching
5. Optional upscaling.
6. Render overlay diagnostics on each output frame.
7. Send frame to dashboard preview callback.
8. Optional non-blocking send to virtual camera.

### High-level architecture

- `main.py`: CLI entrypoint + non-UI runtime wiring.
- `aegis_ui/dashboard.py`: CustomTkinter UI and adaptive runtime tuning.
- `aegis_engine/camera_stream.py`: stream loop, camera fallback, virtual cam writer, overlays.
- `aegis_engine/privacy_vault.py`: face/text detection and blur logic.
- `aegis_engine/upscaler.py`: live upscaling backend (CUDA/OpenCL/CPU) + offline Real-ESRGAN helper.
- `setup_models.py`: model export/warmup helper.

---

## 2) Repository structure

```text
amd_aegis_project/
├─ main.py
├─ requirements.txt
├─ setup_models.py
├─ SETUP.md
├─ README.md
├─ yolov8n.pt
├─ aegis_engine/
│  ├─ __init__.py
│  ├─ camera_stream.py
│  ├─ privacy_vault.py
│  └─ upscaler.py
├─ aegis_ui/
│  ├─ __init__.py
│  └─ dashboard.py
└─ models/
   ├─ yolov8n-face.onnx
   ├─ models-DF2K/
   └─ models-DF2K_JPEG/
```

---

## 3) Dependencies

From `requirements.txt`:

- `opencv-python`
- `numpy`
- `onnx`
- `onnxruntime-openvino`
- `openvino`
- `ultralytics`
- `easyocr`
- `pyvirtualcam`
- `streamlit`
- `customtkinter`
- `Pillow`

> Notes:
> - Virtual camera support requires `pyvirtualcam` and a working backend (`obs` or `unitycapture`).
> - OpenVINO provider is used only when available and importable.

---

## 4) Setup

### Environment

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Model setup helper

```bash
python setup_models.py
```

What `setup_models.py` does:
- Exports YOLO weights to ONNX and stores as `models/yolov8n-face.onnx`.
- If `yolov8n-face.pt` is missing, falls back to `yolov8n.pt`.
- Warms up EasyOCR (downloads model cache in CPU mode).

### Real-ESRGAN binaries

For offline helper function, place executable under `models/`:
- `realsr-ncnn-vulkan.exe` or
- `realesrgan-ncnn-vulkan.exe`

---

## 5) How to run

### Dashboard mode (recommended)

```bash
python main.py --ui
```

### CLI mode

```bash
python main.py --preview
```

Optional CLI examples:

```bash
# Virtual cam + text redaction
python main.py --virtual-cam --text-redaction --ocr-interval 10

# Low-res input + turbo
python main.py --low-res-input --turbo-fps --preview

# Flip output horizontally
python main.py --flip-horizontal --preview
```

---

## 6) CLI arguments (current)

| Argument | Type | Default | Meaning |
|---|---:|---:|---|
| `--camera` | int | `0` | Camera index |
| `--face-model` | str | `models/yolov8n-face.onnx` | ONNX model path |
| `--realesrgan-exe` | str | `models/realsr-ncnn-vulkan.exe` | Real-ESRGAN/RealSR executable |
| `--preview` | flag | off | Show OpenCV preview window |
| `--virtual-cam` | flag | off | Enable virtual camera output |
| `--virtual-cam-backend` | choice | `auto` | `auto`, `obs`, `unitycapture` |
| `--ui` | flag | off | Launch dashboard |
| `--no-face-blur` | flag | off | Disable face blur |
| `--no-upscale` | flag | off | Disable upscaling |
| `--use-onnx-face` | flag | off | Enable ONNX face detector |
| `--low-res-input` | flag | off | Capture at 640x360 |
| `--turbo-fps` | flag | off | Process every 2nd frame |
| `--text-redaction` | flag | off | Enable OCR text redaction |
| `--ocr-interval` | int | `15` | OCR every N frames |
| `--flip-horizontal` | flag | off | Flip output horizontally |

KeyboardInterrupt is handled gracefully in both parser/run paths.

---

## 7) Dashboard controls and defaults (current)

### Input defaults

- Model path: `models/yolov8n-face.onnx`
- Upscaler EXE: `models/realsr-ncnn-vulkan.exe`
- Camera index: `0`
- Target Height: `720` (options: `720`, `900`, `1080`, `1440`)
- OCR Interval UI value: `10` (options: `5`, `8`, `10`, `12`, `15`)
- Blur kernel slider range: `11..81`, odd kernel enforced

### Toggle defaults

- Output to Virtual Camera: **ON**
- Virtual Cam Backend: `auto`
- Enable Face Blur: **ON**
- Use ONNX Face Detector: **OFF**
- Enable Text Redaction (OCR): **OFF**
- Blur All Visible Text: **ON**
- Simulate Low-Res Input (360p): **ON**
- Enable HD Upscaling: **OFF**
- Turbo FPS Mode: **ON**
- Flip Horizontal Output: **ON**

### UI preview behavior

- Refresh loop: every `70ms`
- Fit bounds: `1220x520`
- Upscale cap in dashboard preview: `1.6x`
- Uses `INTER_LINEAR` for upscaling, `INTER_AREA` for downscaling

---

## 8) Detailed runtime values and scaling logic

## 8.1 Camera capture + fallback

Implemented in `AegisStreamEngine._open_capture`:

- Backend order: `CAP_DSHOW`, `CAP_MSMF`, `CAP_ANY`
- If `auto_camera_fallback=True`, camera index probes: requested index + others in `[0..4]`
- Requested input size comes from `StreamConfig` (`640x360` low-res mode, else `1280x720` in UI)
- Tries to set `CAP_PROP_BUFFERSIZE=1`
- Warmup validity loop: `40` reads with `30ms` sleeps
- Frame considered valid if grayscale:
  - mean `> 3.0` OR
  - std-dev `> 1.2`

Runtime failure thresholds:
- read failures: `>20` consecutive => stream interruption error
- invalid/black frames: `>20` consecutive => black/blocked stream error

## 8.2 Frame processing stride

Stream-level processing:
- `process_every_n_frames` decides whether to re-run full processing or reuse last processed frame copy.

Dashboard computes this adaptively:
- Base:
  - `4` if turbo + virtual cam
  - `2` if turbo only
  - `1` otherwise
- If low-res and (face blur OR text redaction) enabled:
  - capped to `2`

## 8.3 Face detection and blur

`PrivacyConfig` defaults:
- `conf_threshold=0.35`
- `iou_threshold=0.45`
- `blur_kernel=41`
- `face_detect_interval=1`
- `face_box_persist_frames=4`

Dashboard adaptive face settings:
- `face_detect_interval`:
  - `4` if turbo + virtual cam
  - `3` if turbo
  - `1` otherwise
  - then capped to `2` in low-res mode
- `face_box_persist_frames`:
  - `6` in turbo
  - `3` otherwise

Face detection runtime behavior:
- ONNX path used first when enabled and session is available.
- Haar fallback used when ONNX has no boxes or unavailable.
- Haar low-res assist:
  - if frame height `<540`, grayscale is upscaled up to `2.0x` for detection and boxes mapped back.
- Haar parameters: `scaleFactor=1.05`, `minNeighbors=3`, `minSize=(30,30)`
- Box filtering:
  - area must be `>= 0.003 * frame_area`
  - aspect ratio between `0.55` and `1.8`
- Blur region margins: `15%` on x and y
- Gaussian blur uses odd kernel enforced from slider/config

## 8.4 OCR text redaction

`PrivacyConfig` default OCR values:
- `ocr_interval=5`
- `ocr_min_confidence=0.35`
- `ocr_scale=0.5`
- `text_box_persist_frames=10`
- `ocr_min_size=20`
- `ocr_mag_ratio=1.0`
- `ocr_text_threshold=0.6`
- `ocr_low_text=0.4`
- `ocr_link_threshold=0.4`

Dashboard adaptive OCR tuning:

1. `ocr_interval`
- start from UI option (`5/8/10/12/15`)
- if turbo + virtual cam: `max(10, value)`
- if low-res + text mode: `min(value, 8)`

2. `ocr_scale`
- `0.5` in turbo, else `0.75`
- low-res + text mode:
  - `1.4` (turbo)
  - `1.8` (non-turbo)

3. `ocr_min_confidence`
- `0.20` in turbo, else `0.25`
- low-res + text mode: `0.15`

4. OCR detector params
- default (dashboard path):
  - `ocr_min_size=8`
  - `ocr_mag_ratio=1.8`
  - `ocr_text_threshold=0.45`
  - `ocr_low_text=0.25`
  - `ocr_link_threshold=0.25`
- low-res + text mode:
  - `ocr_min_size=4`
  - `ocr_mag_ratio=2.0`
  - `ocr_text_threshold=0.40`
  - `ocr_low_text=0.20`
  - `ocr_link_threshold=0.20`

5. OCR pre-scaling implementation
- `detect_sensitive_text` allows scaling range `0.2..2.0`
- uses `INTER_LINEAR` for scale > 1, `INTER_AREA` for scale < 1

6. OCR cache persistence
- `text_box_persist_frames`:
  - `20` in turbo
  - `10` otherwise

PII redaction logic:
- If `redact_all_text=True`, any recognized non-empty text (`len >= 1`) is redacted.
- Otherwise, regex checks include long digit strings, card-like groups, emails, phone-like patterns, and alphanumeric IDs.

## 8.5 Upscaling (live)

`Upscaler` backend selection:
- CUDA first if `cv2.cuda.getCudaEnabledDeviceCount() > 0`
- else OpenCL if available
- else CPU

Runtime upscaling:
- if disabled, returns frame unchanged
- if input height already >= target height, returns unchanged
- else resize to target height preserving aspect ratio

Runtime fallback:
- if CUDA resize fails once, CUDA path disabled and backend falls back to OpenCL/CPU

Offline helper:
- `upscale_image_with_realesrgan(input_image, output_dir, scale=4)` executes configured EXE if present

## 8.6 Virtual camera writer

Non-blocking design in `_VirtualCamWriter`:
- queue size: `2`
- if full, oldest frame dropped
- writer thread handles conversion/send independently from main stream loop
- virtual camera creation fps: `24`
- if preferred backend fails (`obs`/`unitycapture`), fallback attempt to `auto`
- on failure, retry after `3.0s`
- sleeps to next frame only when queue is empty

This keeps core processing alive even when virtual cam backend is unstable.

## 8.7 Overlay rendering values

For output height `<= 720`:
- `margin_x=14`
- start `y=24`
- `title_font=0.62`
- `body_font=0.46`
- `thickness=2`
- `line_step=21`

For output height `> 720`:
- `scale = clamp(h/720, 0.55, 1.0)`
- `title_font=max(0.75, 1.0*scale)`
- `body_font=max(0.52, 0.65*scale)`
- `thickness = 1 if scale < 0.7 else 2`
- `line_step=max(24, int(28*scale)+8)`

Overlay lines include:
- FPS
- face/text/upscale toggles
- face/text counts
- output/input resolution
- execution provider + upscaler backend
- virtual cam state/backend

---

## 9) Provider/backend behavior

### ONNX Runtime providers

When ONNX face detector is enabled and model exists:
- Provider preference order:
  1. OpenVINO (`NPU_FP16`) if OpenVINO package exists and provider available
  2. CUDA
  3. DirectML
  4. CPU
- If session creation with preferred providers fails, fallback to CPU-only session attempt

`PrivacyEP` shown in overlay reports active provider.

### Upscaler backend

`UpscaleBackend` in overlay shows `CUDA`, `OpenCL`, or `CPU`.

### Virtual camera state

Overlay `VirtualCam` values:
- `ACTIVE`
- `FAILED`
- `ENABLED` (configured but not active yet)
- `OFF`

---

## 10) Error handling and shutdown behavior

- Dashboard stream runs on a daemon thread.
- `Stop Stream` sets `stop_event` and waits for thread completion.
- A stop watcher releases camera when stop event is set to help break blocked capture reads.
- Window close calls the same stop path and destroys UI once stream has ended (or timeout path).
- `KeyboardInterrupt` is handled in CLI and UI launch wrappers in `main.py`.

---

## 11) Known prototype limitations

1. OCR quality vs FPS tradeoff is significant, especially on CPU fallback.
2. Tiny text can still be missed in motion blur/low contrast even with aggressive OCR settings.
3. CUDA path depends on OpenCV build capabilities, not just GPU presence.
4. OpenVINO/NPU path depends on environment/provider install correctness.
5. OBS backend can fail if OBS virtual camera is already locked/running externally.
6. `redact_all_text=True` can over-redact non-sensitive text by design.

---

## 12) Practical tuning presets

### A) Max FPS (meeting stability)

- Face blur: ON
- Text redaction: OFF
- Upscale: OFF
- Low-res input: ON
- Turbo: ON
- ONNX face: OFF
- Target height: 720

### B) Better text privacy (small text focus)

- Text redaction: ON
- Low-res input: ON
- Turbo: OFF if possible
- OCR interval: 5 or 8
- Keep virtual cam enabled only if needed

### C) Better visual quality

- Low-res input: OFF (1280x720)
- Upscale: ON (target 1080+)
- Turbo: OFF/ON depending on hardware

---

## 13) Verification checklist

While running, confirm overlay shows expected values:

- **`PrivacyEP`**: expected provider (OpenVINO/CUDA/CPU)
- **`UpscaleBackend`**: expected backend
- **`VirtualCam`**: `ACTIVE` for output mode
- **`Input` and `Output`**: match selected runtime mode
- **FPS**: stable for chosen feature set

### Benchmark log template

Use this table to record measured values from your own machine/demo run:

| Scenario | Input -> Output | Features | Avg FPS | Notes |
|---|---|---|---:|---|
| Turbo privacy stream | 640x360 -> 640x360 | Face ON, OCR OFF, VCAM ON |  |  |
| OCR stress mode | 640x360 -> 640x360 | Face ON, OCR ON, Turbo OFF |  |  |
| Quality mode | 1280x720 -> 1080p | Face ON, OCR ON, Upscale ON |  |  |

---

## 14) Development notes

- This is a prototype optimized for iterative tuning and practical demos.
- Most critical runtime logic is in:
  - `aegis_engine/camera_stream.py`
  - `aegis_engine/privacy_vault.py`
  - `aegis_ui/dashboard.py`

For setup and model preparation:
- `SETUP.md`
- `setup_models.py`

---

## 15) License / usage

No explicit license file is currently included in the repository.
Add a project license before public distribution.
