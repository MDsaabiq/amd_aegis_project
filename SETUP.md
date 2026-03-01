# AMD Aegis Model Setup

This matches the 3-model setup flow for your project.

## 1) YOLOv8-Nano-Face (Privacy Vault)

Install dependencies:

```bash
pip install ultralytics onnx onnxruntime
```

Then run:

```bash
python setup_models.py
```

This exports `yolov8n-face.onnx` and moves it into `models/`.
If `yolov8n-face.pt` is not available locally, the script automatically falls back to `yolov8n.pt` so setup still completes.

## 2) Real-ESRGAN-ncnn-vulkan (HD Upscaling)

1. Open the `xinntao/Real-ESRGAN` GitHub releases page.
2. Download the latest Windows zip named like `realesrgan-ncnn-vulkan-...-windows.zip`.
3. Extract and copy these into your project `models/`:
   - `realesrgan-ncnn-vulkan.exe`
   - the bundled `models` subfolder from that zip (keep its files together)

## 3) EasyOCR (Text Redactor)

Install:

```bash
pip install easyocr
```

`setup_models.py` also runs an EasyOCR warmup so first-use model downloads happen immediately.

## Quick run

```bash
python main.py --preview
```

Use `q` in the preview window to quit.

Enable OCR text redaction in CLI mode:

```bash
python main.py --preview --text-redaction --ocr-interval 10
```

## Dashboard run (recommended)

```bash
python main.py --ui
```

Use Start/Stop buttons in the desktop app to control the secure stream.
